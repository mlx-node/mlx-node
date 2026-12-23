use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_core::array::{DType, MxArray};
use mlx_core::transformer::paged_kv_cache_adapter::test_hooks::*;
use mlx_core::transformer::paged_kv_cache_adapter::*;
use mlx_paged_attn::{
    BlockAllocator, LayerKVPool, PagedAttentionConfig, PhysicalBlock, PrefixKeys,
    SequenceBlockTable,
};

mod tests {
    use super::*;
    use half::f16;

    #[test]
    fn test_paged_attention_v2_aux_limit_matches_gemma4_overflow_shape() {
        assert!(paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            8192,
            16,
            8,
            8208,
            512
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            8192,
            16,
            8,
            16400,
            512
        ));
        assert!(paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            8176,
            16,
            8,
            16384,
            512
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::SingleRowBatch,
            1,
            24,
            4,
            i32::MAX as u32 + 1,
            256,
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::SingleRowBatch,
            i32::MAX as u32 + 1,
            24,
            4,
            i32::MAX as u32 + 1,
            256,
        ));
    }

    #[test]
    fn qwen35_dense_and_moe_aux_upper_bound_tracks_dispatch_layout() {
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                1,
                24,
                4,
                16_384,
                256,
            ),
            256
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                2,
                24,
                4,
                114_688,
                256,
            ),
            224,
            "two fixed rows are two sequences and cannot use grouped Qwen paging"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                1,
                24,
                4,
                114_688,
                256,
            ),
            224,
            "one varlen query cannot use the two-row grouped verifier"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                24,
                4,
                8_192,
                256,
            ),
            64
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                24,
                4,
                16_384,
                256,
            ),
            256
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                24,
                4,
                65_537,
                256,
            ),
            1_024
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                1,
                16,
                2,
                65_537,
                256,
            ),
            1_024,
            "Qwen3.5 MoE decode must reserve the grouped-stripe upper bound"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                1,
                16,
                2,
                32_767,
                256,
            ),
            64,
            "Qwen3.5 MoE decode must retain the generic bound below its measured cutoff"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                1,
                16,
                2,
                32_768,
                256,
            ),
            256,
            "Qwen3.5 MoE decode must switch bounds at its measured cutoff"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                16,
                2,
                16_383,
                256,
            ),
            32,
            "Qwen3.5 MoE verifier must retain the generic bound below its measured cutoff"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                16,
                2,
                16_384,
                256,
            ),
            256,
            "Qwen3.5 MoE verifier must switch bounds at its measured cutoff"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                16,
                2,
                65_537,
                256,
            ),
            1_024,
            "Qwen3.5 MoE verifier must reserve the grouped-stripe upper bound"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::SingleRowBatch,
                1,
                16,
                4,
                65_537,
                256,
            ),
            129,
            "nearby unsupported head shapes must retain the generic bound"
        );
        assert_eq!(
            paged_attention_v2_partition_upper_bound(
                PagedAttentionV2Layout::Varlen,
                2,
                24,
                4,
                524_289,
                256,
            ),
            1_025,
            "generic fallback must win once it exceeds the fixed stripe count"
        );
        assert!(paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            2,
            24,
            4,
            114_688,
            256
        ));
    }

    #[test]
    fn gemma4_grouped_aux_upper_bound_tracks_diagnostic_stripes() {
        let bound = |layout, rows, q_heads, kv_heads, context, head_size| {
            paged_attention_v2_partition_upper_bound(
                layout, rows, q_heads, kv_heads, context, head_size,
            )
        };
        assert_eq!(
            bound(PagedAttentionV2Layout::SingleRowBatch, 1, 16, 1, 512, 512),
            1,
            "V1 contexts cannot select the grouped V2 kernel"
        );
        for (context, expected) in [
            (513, 256),
            (4_096, 256),
            (4_097, 256),
            (8_192, 256),
            (8_193, 256),
            (16_384, 256),
            (65_537, 256),
            (131_073, 257),
        ] {
            assert_eq!(
                bound(
                    PagedAttentionV2Layout::SingleRowBatch,
                    1,
                    16,
                    1,
                    context,
                    512
                ),
                expected,
                "wrong Gemma grouped/generic upper bound at context {context}"
            );
        }
        assert_eq!(
            bound(PagedAttentionV2Layout::Varlen, 1, 16, 1, 3_458, 512),
            7,
            "Gemma grouped decode is single-row only"
        );
        assert_eq!(
            bound(PagedAttentionV2Layout::SingleRowBatch, 1, 8, 2, 3_458, 512),
            7,
            "nearby head shapes retain the generic bound"
        );
    }

    #[test]
    fn qwen27b_varlen_aux_limit_matches_dispatch_boundaries() {
        // With q=2,048, 24 heads and D=256, context 87,040 is the last
        // generic 512-token partition count whose partial output fits i32.
        assert!(paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            2_048,
            24,
            4,
            87_040,
            256
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            2_048,
            24,
            4,
            87_041,
            256
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            2_048,
            24,
            4,
            114_688,
            256
        ));

        // At context 114,688 (224 partitions), q=1,560 is the exact
        // maximum; one more query row crosses the same element limit.
        assert!(paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            1_560,
            24,
            4,
            114_688,
            256
        ));
        assert!(!paged_attention_v2_aux_fits(
            PagedAttentionV2Layout::Varlen,
            1_561,
            24,
            4,
            114_688,
            256
        ));
    }

    fn new_allocator(num_blocks: u32, block_size: u32) -> Arc<Mutex<BlockAllocator>> {
        Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )))
    }

    fn open_test_cold_cache(
        root: std::path::PathBuf,
    ) -> Result<mlx_paged_attn::ColdCacheManager, String> {
        // Persistence fixtures must not depend on the host disk's free-space reserve.
        mlx_paged_attn::ColdCacheManager::open_at(root, 16 * 1024 * 1024, 0, 8)
    }

    /// Build a placeholder `LayerKVPool` matching the allocator's capacity.
    /// Uses `LayerKVPool::new_for_test` so the lifecycle-only tests below
    /// don't pay GPU-allocation costs and aren't constrained to the
    /// production-validated `block_size` set (8/16/32).
    ///
    /// On macOS sandboxes / CI VMs without a Metal device, `new_for_test`
    /// returns `Err("No Metal device found")`. We surface that as `None`
    /// so each lifecycle test can `let Some(pool) = ... else { return; }`
    /// and skip cleanly. Any other error (zero blocks/layers, etc.) is a
    /// real bug and panics. Spec: "Graceful degrade when GPU absent is
    /// OK" — apply that uniformly to all adapter tests that need a pool,
    /// not just the Metal-write happy-path.
    fn maybe_test_pool(
        num_blocks: u32,
        block_size: u32,
    ) -> Option<Arc<mlx_paged_attn::LayerKVPool>> {
        // Default to Float16 cache — lifecycle tests don't dispatch kernels
        // so the dtype only affects the `cache_dtype` field. The BF16
        // numerical-correctness test below builds its own pool with
        // `MetalDtype::BFloat16` directly.
        maybe_test_pool_with_dtype(
            num_blocks,
            block_size,
            mlx_paged_attn::metal::MetalDtype::Float16,
        )
    }

    fn maybe_test_pool_with_dtype(
        num_blocks: u32,
        block_size: u32,
        cache_dtype: mlx_paged_attn::metal::MetalDtype,
    ) -> Option<Arc<mlx_paged_attn::LayerKVPool>> {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            num_kv_heads: 1,
            head_size: 32,
            num_layers: 2,
            // gpu_memory_mb is unused by new_for_test (it skips validate).
            ..mlx_paged_attn::PagedAttentionConfig::default()
        };
        match mlx_paged_attn::LayerKVPool::new_for_test(cfg, num_blocks, 2, cache_dtype) {
            Ok(p) => Some(Arc::new(p)),
            Err(e) if e.contains("No Metal device found") => None,
            Err(e) => panic!("unexpected new_for_test failure: {e}"),
        }
    }

    /// Test shim mimicking the legacy two-arg `PagedKVCacheAdapter::new`
    /// signature. Internally pairs the supplied allocator with a
    /// placeholder `LayerKVPool` of matching capacity. Returns `None` if
    /// Metal is unavailable so the caller can bail-with-skip; returns
    /// `Some(Err(...))` when the adapter constructor itself rejects (used
    /// by the validation tests that probe pool/adapter mismatch errors).
    fn maybe_make_adapter(
        allocator: Arc<Mutex<BlockAllocator>>,
        block_size: u32,
    ) -> Option<Result<PagedKVCacheAdapter, String>> {
        let num_blocks = allocator.lock().unwrap().num_blocks();
        let pool = maybe_test_pool(num_blocks, block_size)?;
        Some(PagedKVCacheAdapter::new(allocator, pool, block_size))
    }

    /// Convenience for tests that just want a constructed adapter and
    /// expect success. Returns `None` if Metal is unavailable (skip);
    /// panics if `PagedKVCacheAdapter::new` itself returns `Err` (real
    /// bug). The validation tests that need to inspect the adapter
    /// constructor's `Err` go through `maybe_make_adapter` instead.
    fn maybe_adapter(
        allocator: Arc<Mutex<BlockAllocator>>,
        block_size: u32,
    ) -> Option<PagedKVCacheAdapter> {
        Some(maybe_make_adapter(allocator, block_size)?.expect("adapter ctor must succeed"))
    }

    fn maybe_sliding_adapter(
        num_blocks: u32,
        block_size: u32,
        sliding_window: u32,
        logical_max_tokens: u32,
    ) -> Option<PagedKVCacheAdapter> {
        let allocator = new_allocator(num_blocks, block_size);
        let pool = maybe_test_pool(num_blocks, block_size)?;
        Some(
            PagedKVCacheAdapter::new_sliding(
                allocator,
                pool,
                block_size,
                sliding_window,
                logical_max_tokens,
            )
            .expect("sliding adapter ctor must succeed"),
        )
    }

    /// Submit-ahead decode primitives: `record_placeholder_token` grows
    /// the cursor/block table exactly like a real record (the write slot
    /// is count-derived, the sentinel value is never consulted),
    /// `patch_last_recorded_token` commits the real id in place, and a
    /// terminal `rollback_last_tokens(1)` removes the placeholder
    /// wholesale — net zero logical state.
    #[test]
    fn placeholder_token_record_patch_and_rollback() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 8), 8) else {
            return;
        };
        adapter.reset_for_new_request(1).unwrap();
        adapter.record_tokens(&[10, 11, 12]).unwrap();
        let block_ids_before = adapter.block_table().unwrap().block_ids();

        // Placeholder advances the cursor + table like a real record.
        adapter.record_placeholder_token().unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.request_tokens(), &[10, 11, 12, u32::MAX]);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);

        // Commit patches the sentinel in place; the cursor does not move.
        adapter.patch_last_recorded_token(42).unwrap();
        assert_eq!(adapter.request_tokens(), &[10, 11, 12, 42]);
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);

        // A terminal-step rollback drops a fresh placeholder wholesale —
        // the loop's ordering is commit-then-rollback: net zero.
        adapter.record_placeholder_token().unwrap();
        assert_eq!(adapter.current_token_count(), 5);
        adapter.patch_last_recorded_token(99).unwrap();
        adapter.rollback_last_tokens(1).unwrap();
        assert_eq!(adapter.request_tokens(), &[10, 11, 12, 42]);
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);
        assert_eq!(adapter.block_table().unwrap().block_ids(), block_ids_before);

        // Patching with nothing recorded is an error, not a panic.
        adapter.reset_for_new_request(2).unwrap();
        assert!(adapter.patch_last_recorded_token(7).is_err());

        // A mispaired commit — patching on top of a REAL record — must
        // also error rather than clobber an id that feeds
        // `continue_turn`'s `starts_with` and prefix hashing.
        adapter.record_tokens(&[5, 6]).unwrap();
        assert!(adapter.patch_last_recorded_token(7).is_err());
        assert_eq!(adapter.request_tokens(), &[5, 6]);
    }

    #[test]
    fn sliding_adapter_reclaims_expired_blocks_but_keeps_absolute_positions() {
        let Some(mut adapter) = maybe_sliding_adapter(6, 4, 8, 64) else {
            return;
        };
        adapter.reset_for_new_request(7).unwrap();
        for chunk in 0..6u32 {
            let tokens = (chunk * 4..chunk * 4 + 4).collect::<Vec<_>>();
            adapter.record_tokens(&tokens).unwrap();
            adapter.prune_sliding_window_for(7).unwrap();
            assert!(
                adapter.num_allocated_blocks() <= 3,
                "two live window blocks plus at most one boundary block"
            );
        }
        let table = adapter.block_table_for(7).expect("request table");
        assert_eq!(table.num_tokens(), 24);
        assert_eq!(table.num_blocks(), 6, "logical block indices stay absolute");
        let null_id = adapter.null_block_for_test().unwrap().block_id;
        assert!(
            table.blocks()[..4]
                .iter()
                .all(|block| block.block_id == null_id),
            "every block wholly left of the live window is a null placeholder"
        );
        assert!(
            table.blocks()[4..]
                .iter()
                .all(|block| block.block_id != null_id),
            "the live window must remain physically backed"
        );
    }

    #[test]
    fn sliding_adapter_isolates_rows_and_continues_one_live_owner() {
        let Some(mut adapter) = maybe_sliding_adapter(8, 4, 8, 64) else {
            return;
        };
        for seq_id in [11, 12] {
            adapter.reset_for_new_request(seq_id).unwrap();
            adapter
                .record_tokens_for(seq_id, &(0..12).collect::<Vec<_>>())
                .unwrap();
            adapter.prune_sliding_window_for(seq_id).unwrap();
            adapter.activate_request(seq_id).unwrap();
            adapter.finalize_turn_keep_live_no_prefix().unwrap();
        }
        adapter.release_request_for(11).unwrap();
        assert!(adapter.block_table_for(11).is_none());
        assert!(adapter.is_live_for_continue_for(12));
        let prompt = (0..14).collect::<Vec<_>>();
        adapter.activate_request(12).unwrap();
        let (boundary, allocated) = adapter.continue_turn(&prompt, 14).unwrap();
        assert_eq!(boundary, 12);
        assert_eq!(allocated, 0, "sliding continuation allocates lazily");
        adapter.record_tokens(&prompt[12..]).unwrap();
        adapter.prune_sliding_window_for(12).unwrap();
        assert_eq!(adapter.request_tokens(), prompt);
        assert!(adapter.num_allocated_blocks() <= 3);
    }

    /// A prune anchored at the committed frontier must never retire a block
    /// the pending speculative rows' rollback can return the window into.
    ///
    /// Geometry: window 8, block size 4, committed frontier 16. The verify
    /// pass records anchor + 4 drafts (cursor 21), the prune runs at
    /// committed 16 (cutoff 8 → blocks 0-1 retired), then 4 rejected drafts
    /// roll back (cursor 17). The live window [9, 17) covers table blocks
    /// 2-4; block 2 is the one a cursor-basis cutoff (21 − 8 = 13 → block 3
    /// floor) would have nulled while the rows were still uncommitted.
    ///
    /// `read_kv_range`'s liveness floor is cursor-derived and cannot see a
    /// null placeholder behind an in-window position, so the Ok alone does
    /// not prove physical backing — the block-id assertions do.
    #[cfg(target_os = "macos")]
    #[test]
    fn prune_committed_cutoff_never_nulls_rollback_range() {
        let Some(mut adapter) = maybe_sliding_adapter(8, 4, 8, 64) else {
            return;
        };
        adapter.reset_for_new_request(7).unwrap();
        adapter.record_tokens(&(0..16).collect::<Vec<_>>()).unwrap();

        adapter.reserve_rows_for(7, 5).unwrap();
        adapter
            .record_tokens_for(7, &(16..21).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(adapter.block_table_for(7).unwrap().num_tokens(), 21);

        let released = adapter.prune_sliding_window_for_committed(7, 16).unwrap();
        assert_eq!(
            released, 2,
            "blocks wholly out of the committed window must still be retired"
        );

        adapter.rollback_last_tokens_for(7, 4).unwrap();
        assert_eq!(adapter.block_table_for(7).unwrap().num_tokens(), 17);

        adapter
            .read_kv_range(0, 9, 8)
            .expect("post-rollback live window must be readable");

        let null_id = adapter
            .null_block_for_test()
            .expect("sliding adapter reserves a null block")
            .block_id;
        let table = adapter.block_table_for(7).expect("request table");
        assert!(
            table.blocks()[..2].iter().all(|b| b.block_id == null_id),
            "positions wholly out of the committed window must be retired"
        );
        assert!(
            table.blocks()[2..5].iter().all(|b| b.block_id != null_id),
            "the post-rollback live window must remain physically backed"
        );
    }

    /// With `committed_len` equal to the write cursor the committed-basis
    /// prune must be indistinguishable from the cursor-basis prune — the
    /// autoregressive shape, where every recorded token is committed. Chunks
    /// of 3 keep the cutoff off block-alignment so any ±1 drift in the
    /// committed basis moves the retirement boundary.
    #[test]
    fn prune_committed_equals_cursor_prune_when_equal() {
        let Some(mut cursor_adapter) = maybe_sliding_adapter(8, 4, 8, 64) else {
            return;
        };
        let Some(mut committed_adapter) = maybe_sliding_adapter(8, 4, 8, 64) else {
            return;
        };
        cursor_adapter.reset_for_new_request(7).unwrap();
        committed_adapter.reset_for_new_request(7).unwrap();

        let null_pattern = |adapter: &PagedKVCacheAdapter| -> Vec<bool> {
            let null_id = adapter.null_block_for_test().unwrap().block_id;
            adapter
                .block_table_for(7)
                .expect("request table")
                .blocks()
                .iter()
                .map(|b| b.block_id == null_id)
                .collect()
        };

        for chunk in 0..8u32 {
            let tokens = (chunk * 3..chunk * 3 + 3).collect::<Vec<_>>();
            cursor_adapter.record_tokens(&tokens).unwrap();
            committed_adapter.record_tokens(&tokens).unwrap();
            let cursor = committed_adapter.block_table_for(7).unwrap().num_tokens();

            let released_cursor = cursor_adapter.prune_sliding_window_for(7).unwrap();
            let released_committed = committed_adapter
                .prune_sliding_window_for_committed(7, cursor)
                .unwrap();

            assert_eq!(
                released_cursor, released_committed,
                "released counts diverged at cursor {cursor}"
            );
            assert_eq!(
                null_pattern(&cursor_adapter),
                null_pattern(&committed_adapter),
                "nulled-block sets diverged at cursor {cursor}"
            );
            assert_eq!(
                cursor_adapter.num_allocated_blocks(),
                committed_adapter.num_allocated_blocks(),
                "allocated block counts diverged at cursor {cursor}"
            );
        }

        let cursor = committed_adapter.block_table_for(7).unwrap().num_tokens();
        let err = committed_adapter
            .prune_sliding_window_for_committed(7, cursor + 1)
            .unwrap_err();
        assert!(
            err.contains("exceeds recorded token count"),
            "a committed frontier past the cursor must be rejected, got: {err}"
        );
    }

    #[test]
    fn cold_tier_defaults_none_and_holds_context_across_resets() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            return;
        };
        assert!(
            adapter.cold_tier().is_none(),
            "cold tier must be off unless explicitly wired"
        );

        let root =
            std::env::temp_dir().join(format!("mlx-adapter-cold-tier-{}", std::process::id()));
        let manager = open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open");
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"qwen3-test".as_slice()]);
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::new(manager),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        let ctx = adapter.cold_tier().expect("context must be stored");
        assert_eq!(ctx.fingerprint, fingerprint);

        // Cross-request prefix reuse spans requests, so the context must
        // survive the per-request reset.
        adapter.reset_for_new_request(1).unwrap();
        assert!(adapter.cold_tier().is_some());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A command reset (`release_request_and_purge_prefix_cache`) must arm a
    /// ONE-SHOT cold-restore suppressor so the immediate reset-then-rerun
    /// re-prefills the whole prompt cold instead of restoring the just-purged
    /// prefix from the SSD tier. The per-turn `release_request` must NOT arm
    /// it, and exactly the next lookup consumes it.
    #[test]
    fn cold_tier_command_reset_suppresses_next_restore_once() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            return;
        };

        let root =
            std::env::temp_dir().join(format!("mlx-adapter-cold-suppress-{}", std::process::id()));
        let manager = open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open");
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"qwen3-suppress".as_slice()]);
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::new(manager),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        // Per-turn release must NOT arm the suppressor.
        adapter.reset_for_new_request(1).unwrap();
        adapter.release_request().unwrap();
        assert!(
            !adapter.suppress_cold_restore_once_for_test(),
            "per-turn release must not arm cold-restore suppression"
        );

        // A command reset arms it.
        adapter.release_request_and_purge_prefix_cache().unwrap();
        assert!(
            adapter.suppress_cold_restore_once_for_test(),
            "command reset must arm the one-shot cold-restore suppressor"
        );

        // Starting the next request must NOT consume the arming — it has to
        // survive into that request's prefix lookup.
        adapter.reset_for_new_request(2).unwrap();
        assert!(
            adapter.suppress_cold_restore_once_for_test(),
            "reset_for_new_request must preserve the armed suppressor until the lookup"
        );

        // The lookup consumes the flag and skips the cold-restore branch.
        adapter
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .unwrap();
        assert!(
            !adapter.suppress_cold_restore_once_for_test(),
            "the immediately-following lookup must consume the one-shot suppressor"
        );

        // A subsequent same-prompt turn restores normally: the flag stays clear.
        adapter.reset_for_new_request(3).unwrap();
        adapter
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .unwrap();
        assert!(
            !adapter.suppress_cold_restore_once_for_test(),
            "later turns must not re-arm suppression"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Publishing full blocks for cross-request reuse must also capture
    /// them into the SSD cold tier when one is wired, under the chained
    /// key contract shared with the hot cache (parent-linked, salt mixed
    /// into block 0 only). Re-registering the same chain must dedup via
    /// the manager's index probe instead of re-enqueueing identical bytes.
    #[test]
    fn register_full_blocks_captures_to_cold_tier_once() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping register_full_blocks_captures_to_cold_tier_once: Metal unavailable"
            );
            return;
        };

        let root =
            std::env::temp_dir().join(format!("mlx-adapter-cold-capture-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"qwen3-test".as_slice()]);
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        let tokens: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2, "two full blocks of size 4 = 8 tokens");

        let key0 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            None,
            &tokens[..4],
            &[],
            0,
            0,
        );
        let key1 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            Some(key0),
            &tokens[4..],
            &[],
            0,
            1,
        );
        let paths = [
            root.join(format!("{}.safetensors", key0.to_hex())),
            root.join(format!("{}.safetensors", key1.to_hex())),
        ];

        // The manager's writer thread persists asynchronously; poll for
        // both committed files instead of asserting immediately.
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while paths.iter().any(|p| !p.exists()) {
            assert!(
                Instant::now() < deadline,
                "cold-tier files not committed within 2s: {paths:?}; stats: {:?}",
                manager.stats()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key0), "index must publish block 0");
        assert!(manager.contains(&key1), "index must publish block 1");
        assert_eq!(manager.stats().enqueued, 2);

        // A follow-up request re-registering the identical chain must not
        // re-capture: the pre-enqueue `contains` probe sees both keys.
        adapter.release_request().unwrap();
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(
            manager.stats().enqueued,
            2,
            "identical chain must dedup via contains, not re-enqueue"
        );
        let persisted = std::fs::read_dir(&root)
            .expect("cold root must be listable")
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
            .count();
        assert_eq!(persisted, 2, "exactly one file per full block");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The PER-BLOCK registration entry point must capture to the SSD cold
    /// tier exactly like the uniform one — the multimodal families
    /// (qwen3_5 / qwen3_5_moe / gemma4) only ever call this variant, so a
    /// missing hook here silently disables persistence for them.
    ///
    /// Also pins the BIT-EQUALITY contract: per-block capture with all-empty
    /// per-block keys produces byte-identical cold keys to uniform capture with
    /// an empty slice. The dedup assertion is the strong form of that — a
    /// re-register through the OTHER entry point, against the SAME manager,
    /// must find both keys already present and enqueue nothing.
    #[test]
    fn register_full_blocks_per_block_captures_to_cold_tier_once() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping register_full_blocks_per_block_captures_to_cold_tier_once: Metal unavailable"
            );
            return;
        };

        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-capture-per-block-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"qwen3-per-block".as_slice()]);
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        let tokens: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let per_block: Vec<Vec<u64>> = vec![Vec::new(), Vec::new()];
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        let registered = adapter
            .register_full_blocks_for_reuse_per_block(&per_block, 0)
            .unwrap();
        assert_eq!(registered, 2, "two full blocks of size 4 = 8 tokens");

        // Keys computed with the UNIFORM empty-slice contract: the per-block
        // path must land on exactly these.
        let key0 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            None,
            &tokens[..4],
            &[],
            0,
            0,
        );
        let key1 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            Some(key0),
            &tokens[4..],
            &[],
            0,
            1,
        );
        let paths = [
            root.join(format!("{}.safetensors", key0.to_hex())),
            root.join(format!("{}.safetensors", key1.to_hex())),
        ];
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while paths.iter().any(|p| !p.exists()) {
            assert!(
                Instant::now() < deadline,
                "per-block cold-tier files not committed within 2s: {paths:?}; stats: {:?}",
                manager.stats()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key0), "index must publish block 0");
        assert!(manager.contains(&key1), "index must publish block 1");
        assert_eq!(manager.stats().enqueued, 2);

        // Re-register the identical chain through the per-block path: dedup.
        adapter.release_request().unwrap();
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        adapter
            .register_full_blocks_for_reuse_per_block(&per_block, 0)
            .unwrap();
        assert_eq!(
            manager.stats().enqueued,
            2,
            "identical per-block chain must dedup via contains, not re-enqueue"
        );

        // Cross-path bit-equality: the UNIFORM entry point, same manager, same
        // tokens, empty uniform keys. If the two key derivations diverged at
        // all this would enqueue two more objects.
        adapter.release_request().unwrap();
        adapter.reset_for_new_request(2).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(
            manager.stats().enqueued,
            2,
            "uniform capture with an empty slice must produce byte-identical keys \
             to per-block capture with all-empty per-block keys"
        );
        let persisted = std::fs::read_dir(&root)
            .expect("cold root must be listable")
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
            .count();
        assert_eq!(
            persisted, 2,
            "exactly one file per full block across both entry points"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Wire a fresh adapter to a cold tier whose writer queue is DELIBERATELY
    /// far shallower than the capture budget under test, so the only way to
    /// spend the budget is to wait for slots.
    ///
    /// Returns `None` when Metal is unavailable (the caller skips).
    fn cold_capture_fixture(
        tag: &str,
        blocks: u32,
        block_size: u32,
        queue_depth: usize,
    ) -> Option<(
        PagedKVCacheAdapter,
        Arc<mlx_paged_attn::ColdCacheManager>,
        std::path::PathBuf,
    )> {
        let allocator = new_allocator(blocks, block_size);
        let mut adapter = maybe_adapter(Arc::clone(&allocator), block_size)?;
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let manager = Arc::new(
            mlx_paged_attn::ColdCacheManager::open_at(root.clone(), 8 << 30, 0, queue_depth)
                .expect("temp-dir cold cache must open"),
        );
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint: mlx_paged_attn::ColdCacheFingerprint::from_components([
                tag.as_bytes(),
                b"capture-budget".as_slice(),
            ]),
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });
        Some((adapter, manager, root))
    }

    #[test]
    fn recompute_preemption_publishes_hot_prefix_without_ssd_capture() {
        let Some((mut adapter, manager, root)) = cold_capture_fixture("preempt-hot-only", 8, 4, 4)
        else {
            eprintln!(
                "skipping recompute_preemption_publishes_hot_prefix_without_ssd_capture: Metal unavailable"
            );
            return;
        };
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        adapter.reset_for_new_request(17).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        assert_eq!(
            adapter
                .register_full_blocks_for_reuse_for(17, &[], 0, false)
                .unwrap(),
            2
        );
        let capture = adapter.cold_capture();
        assert_eq!(capture.blocks, 0);
        assert_eq!(capture.enqueued, 0);
        assert_eq!(
            manager.stats().enqueued,
            0,
            "recompute must not enqueue SSD writes"
        );

        adapter.release_request_for(17).unwrap();
        adapter.reset_for_new_request(18).unwrap();
        let hit = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(hit.cached_token_count, tokens.len() as u32);
        assert_eq!(
            hit.blocks.len(),
            2,
            "released victim leaves a verified hot prefix"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    /// Fill the writer queue and PROVE it is full, by offering ballast blocks
    /// until one is refused.
    ///
    /// The ballast is deliberately huge (`mib` megabytes per object) so the
    /// commit the writer is parked in outlasts, by orders of magnitude, the one
    /// host blit between this function returning and the capture walk's first
    /// admission attempt. Without that margin the writer frees a slot in the
    /// gap and a non-waiting walk sails through, which is exactly how the first
    /// version of this fixture passed under the mutation it exists to catch.
    ///
    /// Returns how long the last, refused offer took — a non-blocking `enqueue`
    /// must not have waited, and the caller asserts that as a second check that
    /// the saturation is real rather than a fast writer being missed.
    fn saturate_cold_queue(
        manager: &mlx_paged_attn::ColdCacheManager,
        fingerprint: mlx_paged_attn::ColdCacheFingerprint,
        mib: usize,
    ) -> std::time::Duration {
        let bytes = mib * 1024 * 1024;
        for i in 0..64u32 {
            let tokens = vec![i; 4];
            let ballast = mlx_paged_attn::ColdCacheBlock {
                key: mlx_paged_attn::ColdCacheKey::chain(
                    mlx_paged_attn::ColdGroup::Kv,
                    fingerprint,
                    None,
                    &tokens,
                    &[],
                    u64::from(i) + 1,
                    0,
                ),
                fingerprint,
                tokens,
                layout: mlx_paged_attn::ColdCacheLayout {
                    block_size: 4,
                    num_layers: 1,
                    num_kv_heads: 1,
                    head_size: 1,
                    cache_dtype: "BFloat16".to_string(),
                    key_bytes_per_layer: bytes,
                    value_bytes_per_layer: bytes,
                },
                layers: vec![mlx_paged_attn::ColdLayerBlock {
                    keys: vec![0u8; bytes],
                    values: vec![0u8; bytes],
                }],
            };
            let started = Instant::now();
            if !manager.enqueue(ballast).expect("writer must be alive") {
                return started.elapsed();
            }
        }
        panic!("the bounded writer queue never refused a ballast block");
    }

    /// The per-turn capture depth must be the BUDGET, not the writer queue's
    /// depth.
    ///
    /// This is the whole bug. The walk used to stop at the first block the
    /// bounded queue refused, so a turn persisted `(Q + 1) / (1 - Tc/Tw)`
    /// blocks — an emergent number, ~12 in the field — and an 8 K-token prompt
    /// needed ~40 turns before a restore covered anything. Waiting a bounded
    /// time for a slot decouples the two.
    ///
    /// Vacuity is the real hazard here and the ballast is the answer to it. A
    /// shallow queue alone does NOT saturate: on this machine the tiny test
    /// blocks commit faster than they blit, so the queue stays empty, both
    /// admission policies behave identically, and the test passes under its own
    /// mutation. The walk therefore starts against a queue that has been
    /// PROVEN full, so its very first block can only land by waiting.
    #[test]
    fn capture_walk_persists_the_whole_budget_not_just_the_queue_depth() {
        const BLOCKS: u32 = 64;
        const BS: u32 = 4;
        let Some((mut adapter, manager, root)) =
            cold_capture_fixture("cold-budget-depth", BLOCKS, BS, 1)
        else {
            eprintln!(
                "skipping capture_walk_persists_the_whole_budget_not_just_the_queue_depth: Metal unavailable"
            );
            return;
        };
        adapter.set_cold_capture_budget(ColdCaptureBudget {
            max_blocks: BLOCKS as usize,
            max_walk: std::time::Duration::from_secs(60),
        });
        let fingerprint = adapter
            .cold_tier()
            .expect("fixture wires a cold tier")
            .fingerprint;
        let refusal = saturate_cold_queue(&manager, fingerprint, 96);
        assert!(
            refusal < std::time::Duration::from_millis(50),
            "the refused ballast proves saturation only if `enqueue` did not wait for it \
             ({refusal:?})"
        );
        let drops_before = manager.stats().queue_drops;

        let tokens: Vec<u32> = (0..BLOCKS * BS).collect();
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();

        let outcome = adapter.cold_capture();
        assert_eq!(
            outcome.blocks, BLOCKS as usize,
            "the chain must reach the whole budget, not the queue depth ({outcome:?})"
        );
        assert_eq!(
            outcome.enqueued, BLOCKS as usize,
            "every block of the budget must have been handed to the writer ({outcome:?})"
        );
        assert_eq!(
            outcome.stop,
            ColdCaptureStop::End,
            "the walk ran out of prompt before it ran out of budget ({outcome:?})"
        );
        assert_eq!(
            manager.stats().queue_drops - drops_before,
            0,
            "waiting for a slot must replace dropping, not supplement it"
        );

        assert!(
            manager.drain(std::time::Duration::from_secs(60)),
            "every accepted block must commit"
        );
        let persisted = std::fs::read_dir(&root)
            .expect("cold root must be listable")
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .ends_with(".safetensors")
            })
            .count();
        assert!(
            persisted >= BLOCKS as usize,
            "one committed object per budgeted block, plus the ballast (got {persisted})"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The budget must also STOP the walk, and must count only blocks this
    /// turn actually wrote — so a turn resumes the ratchet where the last one
    /// left off instead of re-spending its depth on the chain already on disk.
    ///
    /// Turn 1 covers exactly the budget; turn 2 walks the same 16 blocks for
    /// free through the `contains` probe and then spends its own 16 on the
    /// next stretch, reaching 32.
    #[test]
    fn capture_walk_stops_at_the_block_budget_and_resumes_next_turn() {
        const BLOCKS: u32 = 64;
        const BS: u32 = 4;
        const BUDGET: usize = 16;
        let Some((mut adapter, manager, root)) =
            cold_capture_fixture("cold-budget-stop", BLOCKS, BS, 1)
        else {
            eprintln!(
                "skipping capture_walk_stops_at_the_block_budget_and_resumes_next_turn: Metal unavailable"
            );
            return;
        };
        adapter.set_cold_capture_budget(ColdCaptureBudget {
            max_blocks: BUDGET,
            max_walk: std::time::Duration::from_secs(60),
        });

        let tokens: Vec<u32> = (0..BLOCKS * BS).collect();
        let turn = |adapter: &mut PagedKVCacheAdapter, id: u32| -> ColdCaptureOutcome {
            adapter.reset_for_new_request(id).unwrap();
            adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
            adapter.record_tokens(&tokens).unwrap();
            adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
            let outcome = adapter.cold_capture();
            adapter.release_request().unwrap();
            outcome
        };

        let first = turn(&mut adapter, 0);
        assert_eq!(
            (first.blocks, first.enqueued, first.stop),
            (BUDGET, BUDGET, ColdCaptureStop::Budget),
            "turn 1 must spend exactly its budget and stop there ({first:?})"
        );

        // The writer must have committed turn 1's chain, or turn 2's `contains`
        // probes miss and it re-captures the same blocks instead of advancing.
        assert!(
            manager.drain(std::time::Duration::from_secs(30)),
            "turn 1's chain must commit before turn 2 probes for it"
        );

        let second = turn(&mut adapter, 1);
        assert_eq!(
            (second.blocks, second.enqueued, second.stop),
            (BUDGET * 2, BUDGET, ColdCaptureStop::Budget),
            "turn 2 must skip turn 1's chain for free and spend its own budget on \
             the next stretch ({second:?})"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A per-block lookup must consume the one-shot cold-restore suppressor
    /// armed by `release_request_and_purge_prefix_cache`, exactly as the
    /// uniform lookup does. Without this, a suppression armed by a command
    /// reset survives the per-block lookup it was meant for and later lands on
    /// an unrelated uniform lookup, silently disabling that lookup's restore.
    #[test]
    fn cold_tier_per_block_lookup_consumes_suppression_once() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            return;
        };

        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-suppress-per-block-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let manager = open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open");
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::new(manager),
            fingerprint: mlx_paged_attn::ColdCacheFingerprint::from_components([
                b"qwen3-suppress-per-block".as_slice(),
            ]),
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        let per_block: Vec<Vec<u64>> = vec![Vec::new(), Vec::new()];

        adapter.reset_for_new_request(1).unwrap();
        adapter.release_request_and_purge_prefix_cache().unwrap();
        assert!(
            adapter.suppress_cold_restore_once_for_test(),
            "command reset must arm the one-shot cold-restore suppressor"
        );

        adapter.reset_for_new_request(2).unwrap();
        assert!(
            adapter.suppress_cold_restore_once_for_test(),
            "reset_for_new_request must preserve the armed suppressor until the lookup"
        );
        adapter
            .find_cached_prefix_per_block(&[1, 2, 3, 4, 5, 6, 7, 8], &per_block, 0, false)
            .unwrap();
        assert!(
            !adapter.suppress_cold_restore_once_for_test(),
            "the per-block lookup must consume the one-shot suppressor instead of \
             leaking it onto a later uniform lookup"
        );

        // The forced-miss `skip_lookup` path consumes it too — same contract
        // as the uniform entry point.
        adapter.release_request().unwrap();
        adapter.release_request_and_purge_prefix_cache().unwrap();
        assert!(adapter.suppress_cold_restore_once_for_test());
        adapter.reset_for_new_request(3).unwrap();
        adapter
            .find_cached_prefix_per_block(&[1, 2, 3, 4, 5, 6, 7, 8], &per_block, 0, true)
            .unwrap();
        assert!(
            !adapter.suppress_cold_restore_once_for_test(),
            "skip_lookup must still consume the one-shot suppressor"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Full restart round-trip through the public adapter API: an adapter
    /// captures a two-block prefix to the SSD cold tier, then a FRESH
    /// allocator + pool + adapter (a new process, same fingerprint) resolves
    /// the identical prompt through `find_cached_prefix` alone. The restore
    /// hook must rebuild the whole prefix — `cached_token_count` covers every
    /// full block — and each restored physical block must be byte-identical
    /// to what the first adapter captured, on every layer. This exercises the
    /// A3 capture hook and the A4 restore loop end-to-end with real KV bytes.
    #[cfg(target_os = "macos")]
    #[test]
    fn find_cached_prefix_restores_persisted_prefix_on_fresh_adapter() {
        use mlx_paged_attn::metal::MetalDtype;

        let make_config = || PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 2,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        // Real pools (not `new_for_test`) so KV bytes actually round-trip.
        let pool_src = match LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16) {
            Ok(pool) => Arc::new(pool),
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping find_cached_prefix_restores_persisted_prefix_on_fresh_adapter: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let num_layers = pool_src.num_layers();
        let bytes_per_side = 64 * 8 * 2usize;
        // Distinct per (layer, block position, side) so a mixed-up block or
        // layer cannot pass by coincidence.
        let pattern = |layer: usize, pos: usize| -> (Vec<u8>, Vec<u8>) {
            let keys = (0..bytes_per_side)
                .map(|i| ((i + layer * 31 + pos * 97) % 251) as u8)
                .collect();
            let values = (0..bytes_per_side)
                .map(|i| ((i * 2 + layer * 17 + pos * 53) % 251) as u8)
                .collect();
            (keys, values)
        };

        let tokens: [u32; 16] = [
            11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28,
        ];
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"qwen3-restore".as_slice()]);
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-restore-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);

        // --- Capture side: adapter1 persists the prefix. ---
        let alloc_src = new_allocator(8, 8);
        let mut adapter_src = PagedKVCacheAdapter::new(alloc_src, Arc::clone(&pool_src), 8)
            .expect("capture adapter ctor");
        let manager_src =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        adapter_src.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager_src),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        adapter_src.reset_for_new_request(0).unwrap();
        adapter_src.allocate_suffix_blocks(16).unwrap();
        adapter_src.record_tokens(&tokens).unwrap();
        let source_ids: Vec<u32> = adapter_src
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(source_ids.len(), 2, "two full blocks of size 8 = 16 tokens");
        for (pos, &block_id) in source_ids.iter().enumerate() {
            for layer in 0..num_layers {
                let (keys, values) = pattern(layer, pos);
                pool_src
                    .write_blocks_from_host(layer as u32, &[block_id], &keys, &values)
                    .unwrap();
            }
        }
        let registered = adapter_src.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2);

        let key0 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            None,
            &tokens[..8],
            &[],
            0,
            0,
        );
        let key1 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            Some(key0),
            &tokens[8..],
            &[],
            0,
            1,
        );
        let paths = [
            root.join(format!("{}.safetensors", key0.to_hex())),
            root.join(format!("{}.safetensors", key1.to_hex())),
        ];
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while paths.iter().any(|p| !p.exists()) {
            assert!(
                Instant::now() < deadline,
                "cold-tier files not committed within 5s: {paths:?}; stats: {:?}",
                manager_src.stats()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        // --- Restart: fresh allocator + pool + adapter, same fingerprint. ---
        drop(adapter_src);
        drop(manager_src);
        let pool_dst =
            Arc::new(LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16).unwrap());
        let alloc_dst = new_allocator(8, 8);
        let mut adapter_dst = PagedKVCacheAdapter::new(alloc_dst, Arc::clone(&pool_dst), 8)
            .expect("restore adapter ctor");
        let manager_dst = Arc::new(open_test_cold_cache(root.clone()).expect("reopen cold cache"));
        adapter_dst.set_cold_tier(ColdTierContext {
            manager: manager_dst,
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        adapter_dst.reset_for_new_request(0).unwrap();
        let prefix = adapter_dst
            .find_cached_prefix(&tokens, &[], 0, false)
            .unwrap();
        assert_eq!(
            prefix.cached_token_count, 16,
            "the whole two-block prefix must be restored from the cold tier"
        );
        assert_eq!(prefix.blocks.len(), 2);

        for (pos, block) in prefix.blocks.iter().enumerate() {
            for layer in 0..num_layers {
                let (rk, rv) = pool_dst
                    .read_blocks_to_host(layer as u32, &[block.block_id])
                    .unwrap();
                let (ek, ev) = pattern(layer, pos);
                assert_eq!(
                    rk, ek,
                    "restored keys mismatch (block {pos}, layer {layer})"
                );
                assert_eq!(
                    rv, ev,
                    "restored values mismatch (block {pos}, layer {layer})"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The PER-BLOCK restart round-trip. Same shape as
    /// `find_cached_prefix_restores_persisted_prefix_on_fresh_adapter` but
    /// driven entirely through the per-block entry points — the only ones
    /// qwen3_5 / qwen3_5_moe / gemma4 ever call — and with NON-EMPTY per-block
    /// keys so the test actually proves the keys are threaded into the cold
    /// chain rather than silently dropped.
    ///
    /// Three fresh "restarts" against the same on-disk chain assert:
    ///   1. matching per-block keys → the whole prefix restores, byte-identical;
    ///   2. different per-block keys → total miss (no cross-image reuse);
    ///   3. a per-block vec shorter than the full-block count → the walk caps
    ///      at the covered blocks, exactly like the hot allocator.
    #[cfg(target_os = "macos")]
    #[test]
    fn find_cached_prefix_per_block_restores_persisted_prefix_on_fresh_adapter() {
        use mlx_paged_attn::metal::MetalDtype;

        let make_config = || PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 2,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let pool_src = match LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16) {
            Ok(pool) => Arc::new(pool),
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping find_cached_prefix_per_block_restores_persisted_prefix_on_fresh_adapter: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let num_layers = pool_src.num_layers();
        let bytes_per_side = 64 * 8 * 2usize;
        let pattern = |layer: usize, pos: usize| -> (Vec<u8>, Vec<u8>) {
            let keys = (0..bytes_per_side)
                .map(|i| ((i + layer * 41 + pos * 89) % 251) as u8)
                .collect();
            let values = (0..bytes_per_side)
                .map(|i| ((i * 3 + layer * 23 + pos * 61) % 251) as u8)
                .collect();
            (keys, values)
        };

        let tokens: [u32; 16] = [
            31, 32, 33, 34, 35, 36, 37, 38, 41, 42, 43, 44, 45, 46, 47, 48,
        ];
        // Distinct per-block keys: this is the multimodal case the per-block
        // API exists for.
        let per_block: Vec<Vec<u64>> = vec![vec![0xA1A1_A1A1], vec![0xB2B2_B2B2]];
        let fingerprint = mlx_paged_attn::ColdCacheFingerprint::from_components([
            b"qwen3-restore-per-block".as_slice(),
        ]);
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-restore-per-block-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);

        // --- Capture side. ---
        let alloc_src = new_allocator(8, 8);
        let mut adapter_src = PagedKVCacheAdapter::new(alloc_src, Arc::clone(&pool_src), 8)
            .expect("capture adapter ctor");
        let manager_src =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        adapter_src.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager_src),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });

        adapter_src.reset_for_new_request(0).unwrap();
        adapter_src.allocate_suffix_blocks(16).unwrap();
        adapter_src.record_tokens(&tokens).unwrap();
        let source_ids: Vec<u32> = adapter_src
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(source_ids.len(), 2, "two full blocks of size 8 = 16 tokens");
        for (pos, &block_id) in source_ids.iter().enumerate() {
            for layer in 0..num_layers {
                let (keys, values) = pattern(layer, pos);
                pool_src
                    .write_blocks_from_host(layer as u32, &[block_id], &keys, &values)
                    .unwrap();
            }
        }
        let registered = adapter_src
            .register_full_blocks_for_reuse_per_block(&per_block, 0)
            .unwrap();
        assert_eq!(registered, 2);

        let key0 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            None,
            &tokens[..8],
            &per_block[0],
            0,
            0,
        );
        let key1 = mlx_paged_attn::ColdCacheKey::chain(
            mlx_paged_attn::ColdGroup::Kv,
            fingerprint,
            Some(key0),
            &tokens[8..],
            &per_block[1],
            0,
            1,
        );
        let paths = [
            root.join(format!("{}.safetensors", key0.to_hex())),
            root.join(format!("{}.safetensors", key1.to_hex())),
        ];
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while paths.iter().any(|p| !p.exists()) {
            assert!(
                Instant::now() < deadline,
                "per-block cold-tier files not committed within 5s: {paths:?}; stats: {:?}",
                manager_src.stats()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        drop(adapter_src);
        drop(manager_src);

        // Builds a fresh allocator + pool + adapter over the same cold root —
        // one simulated process restart.
        let fresh = |keys: &[Vec<u64>]| -> (Arc<LayerKVPool>, CachedPrefix) {
            let pool =
                Arc::new(LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16).unwrap());
            let mut adapter = PagedKVCacheAdapter::new(new_allocator(8, 8), Arc::clone(&pool), 8)
                .expect("restore adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager: Arc::new(open_test_cold_cache(root.clone()).expect("reopen cold cache")),
                fingerprint,
                backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
            });
            adapter.reset_for_new_request(0).unwrap();
            let prefix = adapter
                .find_cached_prefix_per_block(&tokens, keys, 0, false)
                .unwrap();
            (pool, prefix)
        };

        // 1. Matching keys → full restore, byte-identical on every layer.
        let (pool_dst, prefix) = fresh(&per_block);
        assert_eq!(
            prefix.cached_token_count, 16,
            "the whole two-block prefix must be restored through the per-block path"
        );
        assert_eq!(prefix.blocks.len(), 2);
        for (pos, block) in prefix.blocks.iter().enumerate() {
            for layer in 0..num_layers {
                let (rk, rv) = pool_dst
                    .read_blocks_to_host(layer as u32, &[block.block_id])
                    .unwrap();
                let (ek, ev) = pattern(layer, pos);
                assert_eq!(
                    rk, ek,
                    "restored keys mismatch (block {pos}, layer {layer})"
                );
                assert_eq!(
                    rv, ev,
                    "restored values mismatch (block {pos}, layer {layer})"
                );
            }
        }

        // 2. Different per-block keys must NOT reuse the persisted chain.
        let other: Vec<Vec<u64>> = vec![vec![0xDEAD_DEAD], vec![0xBEEF_BEEF]];
        let (_pool, miss) = fresh(&other);
        assert_eq!(
            miss.cached_token_count, 0,
            "per-block keys must be part of the cold key: different keys must miss"
        );

        // 3. A short per-block vec caps the walk at the covered blocks —
        //    the same break-at-first-missing-keys rule the hot allocator uses.
        let short: Vec<Vec<u64>> = vec![per_block[0].clone()];
        let (_pool, capped) = fresh(&short);
        assert_eq!(
            capped.cached_token_count, 8,
            "a per-block vec shorter than the full-block count must cap the restore \
             at the blocks it covers, never guess an identity for the rest"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Splash `QwenPrefixCache`: a qwen3_5 prefix the SSD tier backs needs its
    /// state object, so a KV chain on disk alone restores nothing — neither
    /// through the synchronous walk nor the async dense restore — and a
    /// cold-restored block with no state install leaves the prefix unprimed.
    /// The `KvOnly` control over the same chain restores all of it.
    /// Mutation SO1: `StateOnly` treated as `KvOnly` → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn qwen35_cold_walk_needs_a_state() {
        use mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking;
        use mlx_paged_attn::metal::MetalDtype;

        let make_config = || PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 2,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let pool_src = match LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16) {
            Ok(pool) => Arc::new(pool),
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping qwen35_cold_walk_needs_a_state: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let tokens: Vec<u32> = (0..64u32).map(|i| 900 + i * 7).collect();
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components(
                [b"qwen35-state-only".as_slice()],
            );
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-state-only-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);

        let mut capture = PagedKVCacheAdapter::new(new_allocator(8, 8), Arc::clone(&pool_src), 8)
            .expect("capture adapter ctor");
        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        capture.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: ColdContextBacking::KvOnly,
        });
        capture.reset_for_new_request(0).unwrap();
        capture.allocate_suffix_blocks(64).unwrap();
        capture.record_tokens(&tokens).unwrap();
        assert_eq!(capture.register_full_blocks_for_reuse(&[], 0).unwrap(), 8);
        assert!(manager.drain(std::time::Duration::from_secs(10)));
        drop(capture);
        drop(manager);

        let fresh = |backing: ColdContextBacking| {
            let pool =
                Arc::new(LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16).unwrap());
            let manager = Arc::new(open_test_cold_cache(root.clone()).expect("reopen cold cache"));
            let mut adapter = PagedKVCacheAdapter::new(new_allocator(8, 8), pool, 8)
                .expect("restore adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager,
                fingerprint,
                backing,
            });
            adapter
        };

        let mut control = fresh(ColdContextBacking::KvOnly);
        control.reset_for_new_request(0).unwrap();
        let prefix = control.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(
            prefix.cached_token_count, 64,
            "the KV-only control restores the chain"
        );
        drop(control);

        let mut state_only = fresh(ColdContextBacking::StateOnly);
        state_only.reset_for_new_request(0).unwrap();
        let prefix = state_only
            .find_cached_prefix(&tokens, &[], 0, false)
            .unwrap();
        assert_eq!(
            prefix.cached_token_count, 0,
            "a KV chain alone backs no qwen3_5 prefix"
        );
        assert!(prefix.blocks.is_empty());
        drop(state_only);

        let mut state_only = fresh(ColdContextBacking::StateOnly);
        match state_only
            .prepare_turn_with_async_restore(0, &tokens, 64, true, &[], 0, false, 63)
            .unwrap()
        {
            PagedTurnAdmission::Ready(plan) => assert_eq!(plan.cached_prefix_len, 0),
            PagedTurnAdmission::Waiting { .. } => {
                panic!("a state-backed tier starts no async dense restore")
            }
        }
        let context = state_only.cold_tier().expect("cold tier");
        assert!(
            mlx_core::transformer::cold_tier::aux_prefix_state_missing(Some(context), 8, 1, None),
            "a cold-restored block with no state install leaves the prefix unprimed"
        );
        assert!(!mlx_core::transformer::cold_tier::aux_prefix_state_missing(
            Some(context),
            0,
            0,
            None
        ));
        drop(state_only);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Eight 8-token blocks of a 64-token prompt on a cold tier, written by
    /// a `KvOnly` capture, and a builder of fresh `StateOnly` adapters over
    /// it (one process restart each).
    #[cfg(target_os = "macos")]
    struct StateChainFixture {
        root: std::path::PathBuf,
        tokens: Vec<u32>,
        fingerprint: mlx_paged_attn::ColdCacheFingerprint,
    }

    #[cfg(target_os = "macos")]
    impl StateChainFixture {
        fn make_config() -> PagedAttentionConfig {
            PagedAttentionConfig {
                block_size: 8,
                gpu_memory_mb: 256,
                head_size: 64,
                num_kv_heads: 1,
                num_layers: 2,
                max_seq_len: Some(64),
                max_batch_size: Some(1),
            }
        }

        fn new(name: &str) -> Option<Self> {
            use mlx_paged_attn::metal::MetalDtype;

            let pool = match LayerKVPool::new(Self::make_config(), 8, 8, MetalDtype::BFloat16) {
                Ok(pool) => Arc::new(pool),
                Err(e) if e.contains("No Metal device found") => return None,
                Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
            };
            let tokens: Vec<u32> = (0..64u32).map(|i| 300 + i * 11).collect();
            let fingerprint = mlx_paged_attn::ColdCacheFingerprint::from_components([
                b"qwen35-chain-prefetch".as_slice(),
            ]);
            let root = std::env::temp_dir().join(format!(
                "mlx-adapter-{name}-{}-{}",
                std::process::id(),
                Instant::now().elapsed().as_nanos()
            ));
            let _ = std::fs::remove_dir_all(&root);
            let mut capture = PagedKVCacheAdapter::new(new_allocator(8, 8), pool, 8)
                .expect("capture adapter ctor");
            let manager =
                Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache opens"));
            capture.set_cold_tier(ColdTierContext {
                manager: Arc::clone(&manager),
                fingerprint,
                backing: ColdContextBacking::KvOnly,
            });
            capture.reset_for_new_request(0).unwrap();
            capture.allocate_suffix_blocks(64).unwrap();
            capture.record_tokens(&tokens).unwrap();
            assert_eq!(capture.register_full_blocks_for_reuse(&[], 0).unwrap(), 8);
            assert!(manager.drain(std::time::Duration::from_secs(10)));
            Some(Self {
                root,
                tokens,
                fingerprint,
            })
        }

        fn key(&self, index: usize) -> mlx_paged_attn::ColdCacheKey {
            let mut parent = None;
            let mut key = None;
            for block in 0..=index {
                let next = mlx_paged_attn::ColdCacheKey::chain(
                    mlx_paged_attn::ColdGroup::Kv,
                    self.fingerprint,
                    parent,
                    &self.tokens[block * 8..(block + 1) * 8],
                    &[],
                    0,
                    block,
                );
                parent = Some(next);
                key = Some(next);
            }
            key.expect("index 0 or more")
        }

        /// A `StateOnly` adapter on a fresh pool whose first `hot_blocks`
        /// blocks are hot (cache-only), as a warm-up would leave them.
        fn adapter(&self) -> (PagedKVCacheAdapter, Arc<mlx_paged_attn::ColdCacheManager>) {
            use mlx_paged_attn::metal::MetalDtype;

            let pool = Arc::new(
                LayerKVPool::new(Self::make_config(), 8, 8, MetalDtype::BFloat16).unwrap(),
            );
            let manager =
                Arc::new(open_test_cold_cache(self.root.clone()).expect("reopen cold cache"));
            let mut adapter = PagedKVCacheAdapter::new(new_allocator(8, 8), pool, 8)
                .expect("restore adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager: Arc::clone(&manager),
                fingerprint: self.fingerprint,
                backing: ColdContextBacking::StateOnly,
            });
            adapter.reset_for_new_request(9).unwrap();
            adapter.allocate_suffix_blocks(16).unwrap();
            adapter.record_tokens(&self.tokens[..16]).unwrap();
            assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 2);
            adapter.release_request().unwrap();
            (adapter, manager)
        }

        fn hot_tokens(&self, adapter: &PagedKVCacheAdapter) -> usize {
            let mut allocator = adapter.allocator_guard();
            let (blocks, cached) = allocator.find_longest_cache_hit(&self.tokens[..63], 8, &[], 0);
            for block in blocks {
                allocator.free(block);
            }
            cached
        }
    }

    #[cfg(target_os = "macos")]
    impl Drop for StateChainFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    /// A state chain read beside other turns publishes nothing while it
    /// is open: a lookup of the same tokens hits only the hot base, however
    /// many chunks are uploaded. After the commit the whole chain is hot, and
    /// the landing's armed lookup takes it with no walk and reports it as a
    /// disk state's restore.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_state_chain_prefetch_publishes_nothing_until_it_lands() {
        let Some(fixture) = StateChainFixture::new("prefetch-publish") else {
            return;
        };
        let (mut adapter, manager) = fixture.adapter();
        assert_eq!(
            fixture.hot_tokens(&adapter),
            16,
            "the hot base is two blocks"
        );
        mlx_paged_attn::set_restore_chunk_bytes_for_test(Some(1));
        let prefetch = adapter.begin_chain_prefetch(
            &fixture.tokens,
            63,
            56,
            PrefixKeys::Uniform(&[]),
            0,
            None,
        );
        mlx_paged_attn::set_restore_chunk_bytes_for_test(None);
        let mut prefetch = prefetch
            .started()
            .expect("the state's chain is on the tier");
        assert_eq!(prefetch.reserved_blocks(), 5, "blocks 2..7 are reserved");
        assert_eq!(adapter.allocator_guard().num_free_blocks(), 1);
        let hits_before = manager.stats().hits;
        let mut pending_polls = 0;
        let landed = loop {
            match adapter.poll_chain_prefetch(&mut prefetch, &mut RestoreUploadBudget::chunks(1)) {
                ChainPrefetchPoll::Pending => {
                    if prefetch.stats().uploaded_blocks > 0 {
                        pending_polls += 1;
                    }
                    assert_eq!(
                        fixture.hot_tokens(&adapter),
                        16,
                        "an open prefetch publishes no block ({} uploaded)",
                        prefetch.stats().uploaded_blocks
                    );
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                other => break other,
            }
        };
        assert!(
            pending_polls >= 4,
            "a cap of one chunk landed five chunks in steps"
        );
        assert!(
            matches!(landed, ChainPrefetchPoll::Landed { blocks: 5, .. }),
            "{landed:?}"
        );
        assert_eq!(manager.stats().hits - hits_before, 5);
        assert_eq!(prefetch.restored_blocks(), 5);
        assert_eq!(
            fixture.hot_tokens(&adapter),
            56,
            "the commit publishes the chain"
        );

        adapter.reset_for_new_request(0).unwrap();
        adapter.arm_state_restore(56);
        adapter.arm_landed_chain(&prefetch);
        let hits_landed = manager.stats().hits;
        let prefix = adapter
            .find_cached_prefix(&fixture.tokens, &[], 0, false)
            .unwrap();
        assert_eq!(prefix.cached_token_count, 56);
        assert!(
            adapter.state_restored(),
            "the landed chain is a disk state's restore"
        );
        assert!(
            adapter.aux_prefix_unbacked(),
            "its GDN half is owed, as after the walk"
        );
        assert_eq!(
            manager.stats().hits,
            hits_landed,
            "the landing walks nothing"
        );
        drop(prefetch);
        adapter.release_request().unwrap();
        assert_eq!(fixture.hot_tokens(&adapter), 56);
    }

    /// Bug #2 regression: when `try_grow_pool(shortfall)` is declined under
    /// `self.admission.is_some()` for a `StateOnly` restore whose chain fits
    /// within `max_num_blocks`, `find_cached_prefix_with_keys_inner` must:
    /// 1. refuse with `BlockRefusal` (including any released hot leading
    ///    blocks) and return `Err("paged cache could not reserve ...")`,
    /// 2. perform ZERO SSD block reads (`walk.restore_extend` is skipped),
    /// 3. leak ZERO refcounts on hot leading blocks, and
    /// 4. preserve fail-open behavior when `self.admission` is `None` or
    ///    `state_blocks > max_num_blocks`.
    #[cfg(target_os = "macos")]
    #[test]
    fn state_restore_refuses_without_ssd_reads_when_grow_denied() {
        use mlx_paged_attn::metal::MetalDtype;

        struct DenyAdmission;
        impl PoolAdmission for DenyAdmission {
            fn admit_grow(
                &self,
                _bytes: u64,
                _grow: &mut dyn FnMut() -> Result<bool, String>,
            ) -> bool {
                false
            }
            fn held_blocks(&self) -> u32 {
                0
            }
        }

        let Some(fixture) = StateChainFixture::new("state-restore-refuse") else {
            return;
        };
        let keys: Vec<Vec<u64>> = vec![Vec::new(); 8];

        // Runway = 4 blocks, max = 8 blocks, armed state depth = 56 (7 blocks).
        // Seed 2 hot leading blocks so `restorable = 5`, `back = 2`,
        // `additional = 7`, `available = 4` (2 free + 2 released hot).
        let make_adapter = |initial: u32, max: u32, with_admission: bool| {
            let pool = Arc::new(
                LayerKVPool::new(
                    StateChainFixture::make_config(),
                    initial,
                    max,
                    MetalDtype::BFloat16,
                )
                .unwrap(),
            );
            let manager =
                Arc::new(open_test_cold_cache(fixture.root.clone()).expect("reopen cold cache"));
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(initial, max, 8)));
            let mut adapter =
                PagedKVCacheAdapter::new(allocator, pool, 8).expect("restore adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager: Arc::clone(&manager),
                fingerprint: fixture.fingerprint,
                backing: ColdContextBacking::StateOnly,
            });
            if with_admission {
                adapter.set_admission(Arc::new(DenyAdmission));
            }
            adapter.reset_for_new_request(9).unwrap();
            adapter.allocate_suffix_blocks(16).unwrap();
            adapter.record_tokens(&fixture.tokens[..16]).unwrap();
            assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 2);
            adapter.release_request().unwrap();
            (adapter, manager)
        };

        // 1. With admission denying growth and `state_blocks (7) <= max (8)`:
        //    must return `Err("paged cache could not reserve ...")`, record
        //    `BlockRefusal`, skip SSD reads, and leak no hot pins.
        let (mut adapter, manager) = make_adapter(4, 8, true);
        let hits_before = manager.stats().hits;
        adapter.arm_state_restore(56);
        let err = adapter
            .prepare_turn_per_block_booking_hit_only(1, &fixture.tokens, 64, &keys, 0, false, 56)
            .expect_err("declined pool growth for state restore must return Err");
        assert!(
            mlx_core::engine::scheduler::test_hooks::is_paged_allocation_blocked(&err),
            "error must match is_paged_allocation_blocked: {err}"
        );
        assert_eq!(
            manager.stats().hits,
            hits_before,
            "must skip walk.restore_extend and avoid wasted SSD reads"
        );
        let refusal = adapter
            .take_block_refusal()
            .expect("must record BlockRefusal for governor retry");
        assert_eq!(
            refusal.additional, 7,
            "5 restorable + 2 released hot blocks"
        );
        assert_eq!(
            refusal.available, 4,
            "2 free + 2 released cache-only blocks"
        );
        assert_eq!(
            adapter.allocator_guard().num_free_blocks(),
            2,
            "hot blocks stay cache-only with zero leaked pins"
        );
        {
            let mut alloc = adapter.allocator_guard();
            let (hot, cached) = alloc.find_longest_cache_hit(&fixture.tokens[..63], 8, &[], 0);
            assert_eq!(cached, 16);
            assert!(
                hot.iter().all(|b| b.get_ref_count() == 2),
                "no leaked pin on hot leading blocks"
            );
            for b in hot {
                alloc.free(b);
            }
        }

        // 2. Without admission (`self.admission == None`): keep existing
        //    fail-open behavior (returns Ok with hot prefix, no refusal).
        let (mut no_adm, _manager) = make_adapter(4, 8, false);
        no_adm.arm_state_restore(56);
        let plan = no_adm
            .prepare_turn_per_block_booking_hit_only(1, &fixture.tokens, 64, &keys, 0, false, 56)
            .expect("without admission must stay fail-open");
        assert_eq!(plan.cached_prefix_len, 16);
        assert!(no_adm.take_block_refusal().is_none());

        // 3. When `state_blocks (7) > max_num_blocks (4)`: keep existing
        //    fail-open behavior (cannot ever fit even at max).
        let (mut too_small_max, _manager) = make_adapter(4, 4, true);
        too_small_max.arm_state_restore(56);
        let plan = too_small_max
            .prepare_turn_per_block_booking_hit_only(1, &fixture.tokens, 64, &keys, 0, false, 56)
            .expect("state_blocks > max_num_blocks must stay fail-open");
        assert_eq!(plan.cached_prefix_len, 16);
        assert!(too_small_max.take_block_refusal().is_none());
    }

    /// `prepare_turn_with_async_restore` on a dynamic-pool `KvOnly` adapter
    /// with `self.admission.is_some()` grows the pool past its runway before
    /// `walk.begin_restore_extend` so SSD chains longer than the runway still
    /// start an asynchronous restore instead of silently falling back to cold
    /// prefill.
    #[cfg(target_os = "macos")]
    #[test]
    fn prepare_turn_with_async_restore_grows_past_runway_under_admission() {
        use mlx_paged_attn::metal::MetalDtype;

        struct AdmitAll;
        impl PoolAdmission for AdmitAll {
            fn admit_grow(
                &self,
                _bytes: u64,
                grow: &mut dyn FnMut() -> Result<bool, String>,
            ) -> bool {
                grow().unwrap_or(false)
            }
            fn held_blocks(&self) -> u32 {
                0
            }
        }

        let Some(fixture) = StateChainFixture::new("async-restore-grow") else {
            return;
        };
        let pool = Arc::new(
            LayerKVPool::new(
                StateChainFixture::make_config(),
                2,
                16,
                MetalDtype::BFloat16,
            )
            .unwrap(),
        );
        let manager =
            Arc::new(open_test_cold_cache(fixture.root.clone()).expect("reopen cold cache"));
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(2, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter ctor");
        adapter.set_cold_tier(ColdTierContext {
            manager,
            fingerprint: fixture.fingerprint,
            backing: ColdContextBacking::KvOnly,
        });
        adapter.set_admission(Arc::new(AdmitAll));

        let mut prompt = fixture.tokens.clone();
        prompt.push(999);
        let admission = adapter
            .prepare_turn_with_async_restore(
                1,
                &prompt,
                prompt.len() as u32,
                true,
                &[],
                0,
                false,
                64,
            )
            .expect("async restore prepare must succeed");
        let PagedTurnAdmission::Waiting { mut restore, .. } = admission else {
            panic!("expected Waiting admission after growing past runway");
        };
        assert!(
            adapter.allocator_guard().num_blocks() >= 8,
            "pool must grow past its 2-block runway to hold the 8-block chain"
        );
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        let plan = loop {
            match adapter
                .poll_restore(&mut restore, &mut RestoreUploadBudget::per_pass())
                .expect("poll_restore")
            {
                PagedRestorePoll::Pending => {
                    assert!(Instant::now() < deadline, "async restore timed out");
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                PagedRestorePoll::Ready { plan, .. } => break plan,
            }
        };
        assert_eq!(plan.cached_prefix_len, 64);
    }

    /// Codex Round 7 Finding 3 regression:
    /// `prepare_turn_with_async_restore` must size pool growth from the
    /// index-probed contiguous SSD hit (`ColdTierWalk::probe_extend_blocks`),
    /// NOT the full prompt length:
    /// - A long prompt (20 blocks) whose SSD hit is short (2 blocks, fitting
    ///   inside the existing 4-block runway) restores the 2 SSD blocks with
    ///   ZERO pool growth (`admit_grow` never called, `num_blocks() == 4`).
    /// - A long prompt (20 blocks) whose SSD hit exceeds the 4-block runway
    ///   (6 blocks) grows the pool only for the 6-block SSD hit (`>= 6`,
    ///   strictly `< 20`) and restores all 6 SSD blocks.
    #[cfg(target_os = "macos")]
    #[test]
    fn prepare_turn_with_async_restore_sizes_growth_to_probed_ssd_hit() {
        use mlx_paged_attn::metal::MetalDtype;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingAdmitAll(Arc<AtomicUsize>);
        impl PoolAdmission for CountingAdmitAll {
            fn admit_grow(
                &self,
                _bytes: u64,
                grow: &mut dyn FnMut() -> Result<bool, String>,
            ) -> bool {
                self.0.fetch_add(1, Ordering::AcqRel);
                grow().unwrap_or(false)
            }
            fn held_blocks(&self) -> u32 {
                0
            }
        }

        let Some(fixture) = StateChainFixture::new("async-restore-probed-grow") else {
            return;
        };

        // 1. Long 20-block prompt (160 tokens) with a short 2-block (16-token) SSD hit
        //    fitting inside the initial 4-block runway -> ZERO pool growth.
        {
            let pool = Arc::new(
                LayerKVPool::new(
                    StateChainFixture::make_config(),
                    4,
                    32,
                    MetalDtype::BFloat16,
                )
                .unwrap(),
            );
            let manager =
                Arc::new(open_test_cold_cache(fixture.root.clone()).expect("reopen cold cache"));
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 32, 8)));
            let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager,
                fingerprint: fixture.fingerprint,
                backing: ColdContextBacking::KvOnly,
            });
            let grow_calls = Arc::new(AtomicUsize::new(0));
            adapter.set_admission(Arc::new(CountingAdmitAll(Arc::clone(&grow_calls))));

            let mut prompt_short = fixture.tokens[..16].to_vec();
            prompt_short.extend((0..144u32).map(|i| 50_000 + i));
            assert_eq!(prompt_short.len(), 160);

            let admission = adapter
                .prepare_turn_with_async_restore(
                    1,
                    &prompt_short,
                    32, // 4-block budget fits within the 4-block runway
                    true,
                    &[],
                    0,
                    false,
                    160, // full 20-block lookup window
                )
                .expect("short-hit async restore prepare must succeed");
            let PagedTurnAdmission::Waiting { mut restore, .. } = admission else {
                panic!("expected Waiting admission for 2-block SSD hit");
            };
            assert_eq!(
                grow_calls.load(Ordering::Acquire),
                0,
                "short 2-block SSD hit inside 4-block runway must NOT call admit_grow"
            );
            assert_eq!(
                adapter.allocator_guard().num_blocks(),
                4,
                "pool num_blocks() must remain completely unchanged (4)"
            );

            let deadline = Instant::now() + std::time::Duration::from_secs(10);
            let plan = loop {
                match adapter
                    .poll_restore(&mut restore, &mut RestoreUploadBudget::per_pass())
                    .expect("poll_restore")
                {
                    PagedRestorePoll::Pending => {
                        assert!(Instant::now() < deadline, "async restore timed out");
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    PagedRestorePoll::Ready { plan, .. } => break plan,
                }
            };
            assert_eq!(plan.cached_prefix_len, 16);
            assert_eq!(adapter.allocator_guard().num_blocks(), 4);
            assert_eq!(grow_calls.load(Ordering::Acquire), 0);
        }

        // 2. Long 20-block prompt (160 tokens) with a 6-block (48-token) SSD hit exceeding
        //    the initial 4-block runway -> grows for the 6-block hit (not 20 blocks) and
        //    restores all 6 SSD blocks.
        {
            let pool = Arc::new(
                LayerKVPool::new(
                    StateChainFixture::make_config(),
                    4,
                    32,
                    MetalDtype::BFloat16,
                )
                .unwrap(),
            );
            let manager =
                Arc::new(open_test_cold_cache(fixture.root.clone()).expect("reopen cold cache"));
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 32, 8)));
            let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager,
                fingerprint: fixture.fingerprint,
                backing: ColdContextBacking::KvOnly,
            });
            let grow_calls = Arc::new(AtomicUsize::new(0));
            adapter.set_admission(Arc::new(CountingAdmitAll(Arc::clone(&grow_calls))));

            let mut prompt_long = fixture.tokens[..48].to_vec();
            prompt_long.extend((0..112u32).map(|i| 60_000 + i));
            assert_eq!(prompt_long.len(), 160);

            let admission = adapter
                .prepare_turn_with_async_restore(
                    2,
                    &prompt_long,
                    48,
                    true,
                    &[],
                    0,
                    false,
                    160, // full 20-block lookup window
                )
                .expect("6-block SSD hit async restore prepare must succeed");
            let PagedTurnAdmission::Waiting { mut restore, .. } = admission else {
                panic!("expected Waiting admission after growing for 6-block SSD hit");
            };
            assert!(
                grow_calls.load(Ordering::Acquire) >= 1,
                "6-block SSD hit exceeding 4-block runway must grow the pool"
            );
            let grown_blocks = adapter.allocator_guard().num_blocks();
            assert!(
                (6..20).contains(&grown_blocks),
                "pool must grow for the 6-block SSD hit (not the 20-block prompt), got {grown_blocks}"
            );

            let deadline = Instant::now() + std::time::Duration::from_secs(10);
            let plan = loop {
                match adapter
                    .poll_restore(&mut restore, &mut RestoreUploadBudget::per_pass())
                    .expect("poll_restore")
                {
                    PagedRestorePoll::Pending => {
                        assert!(Instant::now() < deadline, "async restore timed out");
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    PagedRestorePoll::Ready { plan, .. } => break plan,
                }
            };
            assert_eq!(plan.cached_prefix_len, 48);
        }
    }

    /// A prefetch holds its state's object on the tier while it lives and
    /// lets go of it when it drops.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_state_chain_prefetch_holds_its_state_object() {
        let Some(fixture) = StateChainFixture::new("prefetch-state-hold") else {
            return;
        };
        let (mut adapter, manager) = fixture.adapter();
        let state = fixture.key(7);
        let prefetch = adapter
            .begin_chain_prefetch(
                &fixture.tokens,
                63,
                56,
                PrefixKeys::Uniform(&[]),
                0,
                Some(state),
            )
            .started()
            .expect("the chain is on the tier");
        assert!(
            manager.is_held_for_test(&state),
            "the state's object is held while the prefetch lives"
        );
        drop(prefetch);
        assert!(!manager.is_held_for_test(&state), "and let go with it");
    }

    /// A state shallower than the tier's chain brings back only the blocks
    /// below it: blocks 5 and 6 stay on the tier, unreserved and
    /// unpublished.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_state_chain_prefetch_stops_at_the_state_depth() {
        let Some(fixture) = StateChainFixture::new("prefetch-depth") else {
            return;
        };
        let (mut adapter, _manager) = fixture.adapter();
        let mut prefetch = adapter
            .begin_chain_prefetch(&fixture.tokens, 63, 40, PrefixKeys::Uniform(&[]), 0, None)
            .started()
            .expect("the chain is on the tier");
        assert_eq!(prefetch.reserved_blocks(), 3, "blocks 2..4 are reserved");
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        while !matches!(
            adapter.poll_chain_prefetch(&mut prefetch, &mut RestoreUploadBudget::per_pass()),
            ChainPrefetchPoll::Landed { .. }
        ) {
            assert!(Instant::now() < deadline, "the prefetch lands");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(prefetch.restored_blocks(), 3);
        assert_eq!(
            fixture.hot_tokens(&adapter),
            40,
            "nothing past the state is published"
        );
        drop(prefetch);
    }

    /// A state whose chain misses one block on the tier starts no
    /// prefetch and leaves the pool as it was.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_state_chain_with_a_missing_block_starts_no_prefetch() {
        let Some(fixture) = StateChainFixture::new("prefetch-missing") else {
            return;
        };
        let missing = fixture.key(4);
        let (mut adapter, manager) = fixture.adapter();
        assert!(manager.remove(&missing), "block 4 leaves the tier");
        let free_before = adapter.allocator_guard().num_free_blocks();
        let prefetch = adapter.begin_chain_prefetch(
            &fixture.tokens,
            63,
            56,
            PrefixKeys::Uniform(&[]),
            0,
            None,
        );
        assert!(
            matches!(prefetch, ChainPrefetchStart::Unavailable),
            "a chain with a hole starts no read"
        );
        assert_eq!(adapter.allocator_guard().num_free_blocks(), free_before);
        assert_eq!(fixture.hot_tokens(&adapter), 16);
        let mut allocator = adapter.allocator_guard();
        let (hot, _) = allocator.find_longest_cache_hit(&fixture.tokens[..63], 8, &[], 0);
        assert!(
            hot.iter().all(|block| block.get_ref_count() == 2),
            "no pin is left: only the cache and this lookup hold the hot base"
        );
        for block in hot {
            allocator.free(block);
        }
    }

    /// Dropping a prefetch gives back every reserved block and every pin,
    /// before it lands and after.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_dropped_prefetch_frees_its_blocks_and_pins() {
        let Some(fixture) = StateChainFixture::new("prefetch-drop") else {
            return;
        };
        for land in [false, true] {
            let (mut adapter, _manager) = fixture.adapter();
            let free_before = adapter.allocator_guard().num_free_blocks();
            let takeable_before = adapter.allocator_guard().free_or_evictable_blocks();
            let mut prefetch = adapter
                .begin_chain_prefetch(&fixture.tokens, 63, 56, PrefixKeys::Uniform(&[]), 0, None)
                .started()
                .expect("the chain is on the tier");
            let pins: Vec<Arc<PhysicalBlock>> = prefetch.hot.iter().map(Arc::clone).collect();
            assert!(pins.iter().all(|block| block.get_ref_count() == 2));
            if land {
                let deadline = Instant::now() + std::time::Duration::from_secs(10);
                while !matches!(
                    adapter
                        .poll_chain_prefetch(&mut prefetch, &mut RestoreUploadBudget::per_pass()),
                    ChainPrefetchPoll::Landed { .. }
                ) {
                    assert!(Instant::now() < deadline, "the prefetch lands");
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }
            drop(prefetch);
            assert!(
                pins.iter().all(|block| block.get_ref_count() == 1),
                "land={land}: the hot base is cache-only again"
            );
            let allocator = adapter.allocator_guard();
            if land {
                assert_eq!(
                    allocator.free_or_evictable_blocks(),
                    takeable_before,
                    "the landed chain stays cached, held by nobody"
                );
            } else {
                assert_eq!(
                    allocator.num_free_blocks(),
                    free_before,
                    "reserved blocks are free"
                );
            }
        }
    }

    /// Geometry of the auxiliary state the reconcile-down test persists.
    /// Deliberately tiny — what is under test is the boundary arithmetic and
    /// the gate, not the payload.
    #[cfg(target_os = "macos")]
    fn reconcile_sidecar_layout(boundary_tokens: u32) -> mlx_paged_attn::ColdSidecarLayout {
        mlx_paged_attn::ColdSidecarLayout {
            group: mlx_paged_attn::ColdGroup::ConvState,
            boundary_tokens,
            num_layers: 2,
            tensors_per_layer: 2,
            dtype: "BFloat16".to_string(),
            dims: vec![4, 8],
            bytes_per_tensor: 6,
        }
    }

    /// THE fail-closed gate. A family whose per-token state is not entirely
    /// inside the paged pool may only resume from a boundary whose auxiliary
    /// state is on disk AND validates; vLLM's rule is that each cache group may
    /// only REDUCE the candidate length
    /// (`vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/kv_cache_coordinator.py`):
    /// "No external tokens back the deeper local hit, so its resume boundary
    /// would have no valid Mamba state. Reconcile to the boundary every group
    /// agrees on."
    ///
    /// Eight full blocks are persisted once, then read back three ways:
    ///
    ///   1. CONTROL — `ColdContextBacking::KvOnly` (dense `qwen3` today) restores all
    ///      eight, byte-identical, under golden cold keys. This path must not
    ///      move at all.
    ///   2. A policy whose state is NOWHERE on disk restores ZERO blocks even
    ///      though all eight KV blocks are present and indexed — and does so
    ///      before a single block is blitted or published (`hits == 0`).
    ///   3. A policy whose state backs only the 32-token boundary truncates the
    ///      eight-block chain to exactly four blocks and hands that state back.
    ///
    /// Both restore entry points are exercised for 2 and 3: the uniform one and
    /// the per-block one that `qwen3_5` / `qwen3_5_moe` / `gemma4` use
    /// exclusively.
    #[cfg(target_os = "macos")]
    #[test]
    fn cold_restore_reconciles_down_to_a_sidecar_backed_boundary() {
        use mlx_paged_attn::metal::MetalDtype;

        let make_config = || PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 2,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let pool_src = match LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16) {
            Ok(pool) => Arc::new(pool),
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping cold_restore_reconciles_down_to_a_sidecar_backed_boundary: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let num_layers = pool_src.num_layers();
        let bytes_per_side = 64 * 8 * 2usize;
        let pattern = |layer: usize, pos: usize| -> (Vec<u8>, Vec<u8>) {
            let keys = (0..bytes_per_side)
                .map(|i| ((i + layer * 13 + pos * 71) % 251) as u8)
                .collect();
            let values = (0..bytes_per_side)
                .map(|i| ((i * 5 + layer * 29 + pos * 43) % 251) as u8)
                .collect();
            (keys, values)
        };

        // Eight full blocks of eight tokens.
        let tokens: Vec<u32> = (0..64u32).map(|i| 700 + i * 3).collect();
        let fingerprint = mlx_paged_attn::ColdCacheFingerprint::from_components([
            b"qwen3-reconcile-down".as_slice(),
        ]);
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-cold-reconcile-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);

        // The chain the walk recomputes, in any group.
        let chain_keys = |group: mlx_paged_attn::ColdGroup| -> Vec<mlx_paged_attn::ColdCacheKey> {
            let mut parent = None;
            (0..8)
                .map(|i| {
                    let key = mlx_paged_attn::ColdCacheKey::chain(
                        group,
                        fingerprint,
                        parent,
                        &tokens[i * 8..(i + 1) * 8],
                        &[],
                        0,
                        i,
                    );
                    parent = Some(key);
                    key
                })
                .collect()
        };

        // --- Capture side: persist all eight blocks. ---
        let mut adapter_src =
            PagedKVCacheAdapter::new(new_allocator(8, 8), Arc::clone(&pool_src), 8)
                .expect("capture adapter ctor");
        let manager_src =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        adapter_src.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager_src),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });
        adapter_src.reset_for_new_request(0).unwrap();
        adapter_src.allocate_suffix_blocks(64).unwrap();
        adapter_src.record_tokens(&tokens).unwrap();
        let source_ids: Vec<u32> = adapter_src
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(
            source_ids.len(),
            8,
            "eight full blocks of size 8 = 64 tokens"
        );
        for (pos, &block_id) in source_ids.iter().enumerate() {
            for layer in 0..num_layers {
                let (keys, values) = pattern(layer, pos);
                pool_src
                    .write_blocks_from_host(layer as u32, &[block_id], &keys, &values)
                    .unwrap();
            }
        }
        assert_eq!(
            adapter_src.register_full_blocks_for_reuse(&[], 0).unwrap(),
            8
        );
        assert!(
            manager_src.drain(std::time::Duration::from_secs(10)),
            "every captured block must be durable before the restore side opens"
        );

        let kv_keys = chain_keys(mlx_paged_attn::ColdGroup::Kv);
        for (i, key) in kv_keys.iter().enumerate() {
            assert!(manager_src.contains(key), "block {i} must be indexed");
        }
        // Golden: the KV chain derivation is frozen. A change here means every
        // cache on disk anywhere silently stopped matching.
        assert_eq!(
            kv_keys[0].to_hex(),
            "9c0f9450e1009988c9d57755602a22748e3dac5db7e699ace16d771485ef31e2",
            "golden cold key for block 0"
        );
        assert_eq!(
            kv_keys[7].to_hex(),
            "328dd15556c4bfb1769c44531356803bfdad94bf2b0d121ce8ebf9aabc809802",
            "golden cold key for block 7"
        );
        drop(adapter_src);
        drop(manager_src);

        // One simulated process restart: fresh pool, allocator, adapter and
        // manager over the same cold root.
        let fresh = |policy: Option<mlx_paged_attn::ColdSidecarPolicy>, per_block: bool| {
            let pool =
                Arc::new(LayerKVPool::new(make_config(), 8, 8, MetalDtype::BFloat16).unwrap());
            let manager = Arc::new(open_test_cold_cache(root.clone()).expect("reopen cold cache"));
            let mut adapter = PagedKVCacheAdapter::new(new_allocator(8, 8), Arc::clone(&pool), 8)
                .expect("restore adapter ctor");
            adapter.set_cold_tier(ColdTierContext {
                manager: Arc::clone(&manager),
                fingerprint,
                backing: policy.map_or(
                    mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
                    mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::Sidecar,
                ),
            });
            adapter.reset_for_new_request(0).unwrap();
            let prefix = if per_block {
                let per_block_keys: Vec<Vec<u64>> = vec![Vec::new(); 8];
                adapter
                    .find_cached_prefix_per_block(&tokens, &per_block_keys, 0, false)
                    .unwrap()
            } else {
                adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap()
            };
            (pool, manager, adapter, prefix)
        };

        // 1. CONTROL: no policy, so the walk is the pre-sidecar walk verbatim.
        {
            let (pool_dst, manager, mut adapter, prefix) = fresh(None, false);
            assert_eq!(
                prefix.cached_token_count, 64,
                "a family with no auxiliary state must restore the whole chain"
            );
            assert_eq!(prefix.blocks.len(), 8);
            for (pos, block) in prefix.blocks.iter().enumerate() {
                for layer in 0..num_layers {
                    let (rk, rv) = pool_dst
                        .read_blocks_to_host(layer as u32, &[block.block_id])
                        .unwrap();
                    let (ek, ev) = pattern(layer, pos);
                    assert_eq!(
                        rk, ek,
                        "restored keys mismatch (block {pos}, layer {layer})"
                    );
                    assert_eq!(
                        rv, ev,
                        "restored values mismatch (block {pos}, layer {layer})"
                    );
                }
            }
            let stats = manager.stats();
            assert_eq!(stats.hits, 8);
            // The control must not move the new counter either. A decline
            // recorded on a walk that served every block would be non-zero on
            // every healthy dense turn, which is how a diagnostic counter
            // becomes noise nobody reads.
            assert_eq!(
                stats.restore_declines, 0,
                "a walk that restored the whole chain declined nothing"
            );
            assert!(
                adapter.take_restored_sidecar().is_none(),
                "a family with no policy must never be handed auxiliary state"
            );
        }

        // The policy is a geometry TEMPLATE: the boundary passed here is
        // dropped, and each candidate boundary is stamped in during the walk.
        let policy = mlx_paged_attn::ColdSidecarPolicy::new(reconcile_sidecar_layout(32))
            .expect("policy geometry must validate");

        // 2. A required state that is nowhere on disk restores NOTHING, through
        //    either entry point, without touching a single KV block.
        for per_block in [true, false] {
            let (_pool, manager, mut adapter, prefix) = fresh(Some(policy.clone()), per_block);
            assert_eq!(
                prefix.cached_token_count, 0,
                "eight KV blocks are on disk, but no boundary is backed \
                 (per_block={per_block}): the prefix must be recomputed, not guessed"
            );
            assert!(prefix.blocks.is_empty());
            assert!(adapter.take_restored_sidecar().is_none());
            let stats = manager.stats();
            assert_eq!(
                stats.hits, 0,
                "the gate must fire BEFORE any block is blitted or published \
                 (per_block={per_block})"
            );
            // THE silent zero. `hits` and `misses` are both 0 here — the walk
            // reached its verdict from index probes that are side-effect free
            // by contract — so without `restore_declines` this refusal is
            // reported as an empty row, identical to a turn that never
            // consulted the tier. Asserted together, because the pair is the
            // observation: a refusal that costs no lookup and still shows up.
            assert_eq!(
                stats.misses, 0,
                "no block was looked up, so nothing may be counted as a miss \
                 (per_block={per_block})"
            );
            assert_eq!(
                stats.restore_declines, 1,
                "a restore refused over an on-disk chain must be counted, or \
                 `0 hits / 0 misses` reads as 'nothing ran' (per_block={per_block})"
            );
        }

        // Persist auxiliary state for the 32-token boundary only — block index
        // 3 of the chain, keyed in the sidecar's own group.
        let sidecar_keys = chain_keys(mlx_paged_attn::ColdGroup::ConvState);
        let layout = reconcile_sidecar_layout(32);
        let tensor_count = layout.tensor_count().unwrap();
        let state = mlx_paged_attn::ColdSidecar {
            key: sidecar_keys[3],
            fingerprint,
            layout,
            tensors: (0..tensor_count)
                .map(|i| (0..6u8).map(|b| i as u8 * 16 + b).collect())
                .collect(),
        };
        {
            let writer =
                open_test_cold_cache(root.clone()).expect("reopen cold cache to write state");
            assert!(writer.enqueue_sidecar(state.clone()).unwrap());
            assert!(writer.drain(std::time::Duration::from_secs(10)));
        }

        // 3. Reconcile DOWN: the KV chain reaches 64 tokens, the state reaches
        //    32, so the reused prefix is 32.
        for per_block in [true, false] {
            let (pool_dst, manager, mut adapter, prefix) = fresh(Some(policy.clone()), per_block);
            assert_eq!(
                prefix.cached_token_count, 32,
                "the prefix must reconcile down to the deepest backed boundary \
                 (per_block={per_block})"
            );
            assert_eq!(
                prefix.blocks.len(),
                4,
                "the returned block list must match the reconciled boundary"
            );
            for (pos, block) in prefix.blocks.iter().enumerate() {
                for layer in 0..num_layers {
                    let (rk, rv) = pool_dst
                        .read_blocks_to_host(layer as u32, &[block.block_id])
                        .unwrap();
                    let (ek, ev) = pattern(layer, pos);
                    assert_eq!(
                        rk, ek,
                        "restored keys mismatch (block {pos}, layer {layer})"
                    );
                    assert_eq!(
                        rv, ev,
                        "restored values mismatch (block {pos}, layer {layer})"
                    );
                }
            }
            let restored = adapter
                .take_restored_sidecar()
                .expect("the state backing the reconciled boundary must be handed back");
            assert_eq!(restored, state, "the exact persisted state, byte for byte");
            assert_eq!(
                restored.layout.boundary_tokens, prefix.cached_token_count,
                "the state's boundary must equal the reused prefix exactly"
            );
            let stats = manager.stats();
            assert_eq!(
                stats.hits, 4,
                "only the backed blocks may be blitted and published \
                 (per_block={per_block})"
            );
            // The negative control the decline counter needs: reconciling DOWN
            // to a shorter backed boundary is reuse working as designed, not a
            // refusal. A counter that also fired here would be non-zero on
            // every healthy hybrid turn and worth nothing.
            assert_eq!(
                stats.restore_declines, 0,
                "a restore that served a reconciled prefix is not a decline \
                 (per_block={per_block})"
            );
            assert!(
                adapter.take_restored_sidecar().is_none(),
                "taking the state must leave none behind"
            );
        }

        // 4. A restore that comes up SHORT of the backed boundary must not keep
        //    the part it got: corrupt block 2 so the chain stops at 16 tokens
        //    while the only state on disk is for 32. Nothing shorter is backed,
        //    so the whole extension is released rather than returned with state
        //    that describes a prefix we do not have.
        std::fs::write(
            root.join(format!("{}.safetensors", kv_keys[2].to_hex())),
            b"not a safetensors object",
        )
        .expect("corrupting a persisted block must succeed");
        {
            let (_pool, manager, mut adapter, prefix) = fresh(Some(policy.clone()), true);
            assert_eq!(
                prefix.cached_token_count, 0,
                "a restore that cannot reach the backed boundary must reuse nothing"
            );
            assert!(prefix.blocks.is_empty());
            assert!(
                adapter.take_restored_sidecar().is_none(),
                "state for a boundary the restore never reached must be dropped"
            );
            let stats = manager.stats();
            assert_eq!(
                stats.corruptions, 1,
                "the malformed block must be counted, not panicked on"
            );
            assert_eq!(
                stats.hits, 2,
                "the two blocks before the corrupt one were published, then released"
            );
            // The most misleading shape of all, and the reason the counter is
            // recorded in phase 4 too: this turn has `hits 2` and non-zero
            // `bytes_restored`, so the tier looks like it reused a prefix —
            // while `cached_token_count` is 0 and every restored block was
            // handed straight back to the allocator.
            assert_eq!(
                stats.restore_declines, 1,
                "a restore whose whole extension was released reused nothing \
                 and must be counted as a decline"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Salt remains legal with a sidecar policy: hybrid families derive their
    /// auxiliary key from the same turn salt as the K/V capture. The adapter
    /// must not reject the K/V half after a successful model turn.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_nonzero_salt_is_accepted_while_a_sidecar_policy_is_installed() {
        let tokens: Vec<u32> = (0..32u32).map(|i| 7_100 + i).collect();
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-salt-guard-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"salt-guard".as_slice()]);
        let allocator = new_allocator(16, 8);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 8) else {
            return;
        };
        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        let per_block: Vec<Vec<u64>> = vec![Vec::new(); 4];

        // No policy: a salt is none of the cold tier's business.
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        assert!(
            adapter
                .register_full_blocks_for_reuse_per_block(&per_block, 42)
                .is_ok(),
            "a family with no auxiliary chain may salt however it likes"
        );
        adapter.release_request().unwrap();

        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::Sidecar(
                mlx_paged_attn::ColdSidecarPolicy::new(reconcile_sidecar_layout(32))
                    .expect("policy geometry must validate"),
            ),
        });
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        assert!(
            adapter
                .register_full_blocks_for_reuse_per_block(&per_block, 42)
                .is_ok(),
            "hybrid K/V publication must accept the salt its sidecar capture also uses"
        );
        adapter.release_request().unwrap();
        drop(adapter);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// THE hot-hit half of the fail-closed gate, and the prerequisite for
    /// allowlisting any hybrid family.
    ///
    /// `ColdTierWalk::restore_extend` reconciles the SSD tier down to a
    /// sidecar-backed boundary, but it only ever runs on what the in-process
    /// prefix cache did NOT already serve — `find_longest_cache_hit*` runs
    /// first and its result is the walk's floor. Blocks whose auxiliary state
    /// was never persisted therefore stay servable as a pure HOT hit: an
    /// ordinary end-of-turn `register_full_blocks_for_reuse` publishes them,
    /// and phase 4's `free` on a reconciled-away tail only decrefs a restored
    /// block to a surviving cache-only entry. So the boundary the reconcile
    /// refused comes straight back through the hot path with no state attached.
    ///
    /// This pins both halves of the fix:
    ///   * a hot hit for a family WITH a `ColdSidecarPolicy` is refused — for
    ///     recording, for registering and for finalizing — until the family
    ///     confirms it holds the out-of-pool state for exactly that prefix, and
    ///     a confirmation for a DIFFERENT boundary is refused too;
    ///   * the `ColdContextBacking::KvOnly` control (dense `qwen3`) is untouched: it
    ///     is never latched and the confirmation is inert at any value.
    #[cfg(target_os = "macos")]
    #[test]
    fn hot_prefix_hit_is_refused_until_the_family_confirms_its_auxiliary_state() {
        let tokens: Vec<u32> = (0..32u32).map(|i| 4_000 + i).collect();
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-hot-hit-gate-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"hot-hit-gate".as_slice()]);

        // One shared allocator holds the hot prefix cache, so the later
        // requests see the first request's registered blocks.
        let allocator = new_allocator(16, 8);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 8) else {
            return;
        };

        // Turn 1 publishes four full blocks into the HOT prefix cache with no
        // cold tier attached, so nothing about the auxiliary half exists
        // anywhere — exactly what a never-captured (or reconciled-away)
        // boundary leaves behind.
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 4);
        adapter.release_request().unwrap();

        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        let policy = mlx_paged_attn::ColdSidecarPolicy::new(reconcile_sidecar_layout(32))
            .expect("policy geometry must validate");

        // --- CONTROL: `ColdContextBacking::KvOnly`. Must not move at all. ---
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
        });
        adapter.reset_for_new_request(1).unwrap();
        let control = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(control.cached_token_count, 32, "the hot hit must stand");
        assert!(
            !adapter.aux_prefix_unbacked(),
            "a family whose every piece of state is inside the paged pool must never be latched"
        );
        adapter.allocate_suffix_blocks(33).unwrap();
        adapter
            .record_tokens(&[9_001])
            .expect("policy-None families build on a hot hit exactly as before");
        // The acknowledgement is inert for them, at any value.
        adapter.confirm_aux_prefix_primed(7).unwrap();
        adapter.release_request().unwrap();

        // --- GATED: same allocator, same hot hit, but the family's state
        //     lives outside the pool. ---
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::Sidecar(
                policy,
            ),
        });
        adapter.reset_for_new_request(2).unwrap();
        let gated = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(
            gated.cached_token_count, 32,
            "the K/V half is genuinely cached; the gate is about the other half"
        );
        assert!(
            adapter.aux_prefix_unbacked(),
            "a hot hit with no state behind it must latch the obligation"
        );
        assert_eq!(
            manager.stats().hits,
            0,
            "a full hot hit never reaches the SSD tier, which is precisely why \
             the reconcile-down gate cannot see it"
        );
        adapter.allocate_suffix_blocks(33).unwrap();

        // Every way of building on — or republishing — the prefix is refused.
        for err in [
            adapter.record_tokens(&[9_002]).unwrap_err(),
            adapter.register_full_blocks_for_reuse(&[], 0).unwrap_err(),
            adapter.finalize_turn_keep_live(&[], 0).unwrap_err(),
        ] {
            assert!(
                err.contains("confirm_aux_prefix_primed"),
                "the refusal must name the obligation, got: {err}"
            );
        }
        assert_eq!(
            adapter.current_token_count(),
            32,
            "a refused record_tokens must not advance the cursor"
        );

        // A confirmation for the WRONG boundary is refused and leaves the latch
        // set — priming 16 tokens of state under a 32-token resume point is the
        // corruption this gate exists to stop.
        let mismatch = adapter.confirm_aux_prefix_primed(16).unwrap_err();
        assert!(
            mismatch.contains("16") && mismatch.contains("32"),
            "the mismatch must report both boundaries, got: {mismatch}"
        );
        assert!(adapter.aux_prefix_unbacked());
        assert!(adapter.record_tokens(&[9_003]).is_err());

        // The family primes the out-of-pool half for exactly the reused prefix;
        // the turn proceeds normally from there.
        adapter.confirm_aux_prefix_primed(32).unwrap();
        assert!(!adapter.aux_prefix_unbacked());
        adapter.record_tokens(&[9_004]).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();
        adapter.release_request().unwrap();

        // A turn that reuses NO prefix has nothing to prime, policy or not.
        let other: Vec<u32> = (0..32u32).map(|i| 8_800 + i).collect();
        adapter.reset_for_new_request(3).unwrap();
        let fresh = adapter.find_cached_prefix(&other, &[], 0, false).unwrap();
        assert_eq!(fresh.cached_token_count, 0);
        assert!(
            !adapter.aux_prefix_unbacked(),
            "no reused prefix means no obligation"
        );
        adapter.allocate_suffix_blocks(32).unwrap();
        adapter.record_tokens(&other).unwrap();
        adapter.release_request().unwrap();

        drop(adapter);
        drop(manager);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The per-block entry point — the one `qwen3_5` / `qwen3_5_moe` /
    /// `gemma4` use exclusively — must latch the same obligation, and
    /// `release_request` / `reset_for_new_request` must clear it so a refused
    /// turn does not poison the adapter.
    #[cfg(target_os = "macos")]
    #[test]
    fn per_block_hot_prefix_hit_latches_and_the_latch_is_request_scoped() {
        let tokens: Vec<u32> = (0..32u32).map(|i| 5_500 + i).collect();
        let per_block: Vec<Vec<u64>> = vec![Vec::new(); 4];
        let root = std::env::temp_dir().join(format!(
            "mlx-adapter-hot-hit-gate-pb-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let fingerprint =
            mlx_paged_attn::ColdCacheFingerprint::from_components([b"hot-hit-gate-pb".as_slice()]);

        let Some(mut adapter) = maybe_adapter(new_allocator(16, 8), 8) else {
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        assert_eq!(
            adapter
                .register_full_blocks_for_reuse_per_block(&per_block, 0)
                .unwrap(),
            4
        );
        adapter.release_request().unwrap();

        let manager =
            Arc::new(open_test_cold_cache(root.clone()).expect("temp-dir cold cache must open"));
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&manager),
            fingerprint,
            backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::Sidecar(
                mlx_paged_attn::ColdSidecarPolicy::new(reconcile_sidecar_layout(32))
                    .expect("policy geometry must validate"),
            ),
        });

        adapter.reset_for_new_request(1).unwrap();
        let gated = adapter
            .find_cached_prefix_per_block(&tokens, &per_block, 0, false)
            .unwrap();
        assert_eq!(gated.cached_token_count, 32);
        assert!(
            adapter.aux_prefix_unbacked(),
            "the per-block lookup must latch exactly like the uniform one"
        );
        let err = adapter
            .register_full_blocks_for_reuse_per_block(&per_block, 0)
            .unwrap_err();
        assert!(err.contains("confirm_aux_prefix_primed"), "got: {err}");
        let err = adapter
            .finalize_turn_keep_live_per_block(&per_block, 0)
            .unwrap_err();
        assert!(err.contains("confirm_aux_prefix_primed"), "got: {err}");

        // Abandoning the turn drops the obligation with the request.
        adapter.release_request().unwrap();
        assert!(!adapter.aux_prefix_unbacked());
        adapter.reset_for_new_request(2).unwrap();
        assert!(!adapter.aux_prefix_unbacked());

        drop(adapter);
        drop(manager);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn prefill_memory_snapshot_is_probed_once_per_chunk() {
        use std::cell::Cell;

        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            return;
        };
        let probes = Cell::new(0u32);
        let expected = PagedPrefillMemorySnapshot {
            allocator_active_bytes: Some(1),
            allocator_cached_bytes: Some(2),
            allocator_limit_bytes: Some(3),
            metal_recommended_working_set_bytes: Some(4),
            metal_current_allocated_bytes: Some(5),
            paged_pool_allocated_bytes: Some(6),
        };

        let first = adapter.prefill_memory_snapshot_with(|_| {
            probes.set(probes.get() + 1);
            expected
        });
        let second = adapter.prefill_memory_snapshot_with(|_| {
            probes.set(probes.get() + 1);
            PagedPrefillMemorySnapshot::default()
        });

        assert_eq!(first, expected);
        assert_eq!(second, expected);
        assert_eq!(probes.get(), 1);

        adapter.reset_for_new_request(1).unwrap();
        adapter.record_tokens(&[7]).unwrap();
        let third = adapter.prefill_memory_snapshot_with(|_| {
            probes.set(probes.get() + 1);
            PagedPrefillMemorySnapshot {
                allocator_active_bytes: Some(7),
                ..PagedPrefillMemorySnapshot::default()
            }
        });
        assert_eq!(third.allocator_active_bytes, Some(7));
        assert_eq!(probes.get(), 2);
    }

    /// Convenience: simulates a previous completed request that registered
    /// its blocks for cross-request reuse. Mirrors the combined effect of
    /// `register_full_blocks_for_reuse` followed by `release_request`:
    /// register each block (BlockAllocator increfs internally as part of
    /// the cache's logical reference), then `free()` the request's own
    /// handle. After return, each block is at ref_count = 1 — the
    /// prefix-cache's long-lived logical reference.
    fn seed_prefix_cache(
        allocator: &Arc<Mutex<BlockAllocator>>,
        tokens: &[u32],
        block_size: u32,
        extra_keys: &[u64],
    ) {
        let mut guard = allocator.lock().unwrap();
        let block_size_us = block_size as usize;
        let num_full = tokens.len() / block_size_us;
        let mut blocks = Vec::with_capacity(num_full);
        for _ in 0..num_full {
            blocks.push(guard.allocate().expect("seed_prefix_cache: free block"));
        }
        guard
            .cache_full_blocks(tokens, &blocks, block_size, extra_keys, 0)
            .expect("seed_prefix_cache: cache_full_blocks");
        // Free the request handle; cache's logical ref keeps each block
        // alive at ref_count = 1.
        for b in blocks {
            guard.free(b);
        }
    }

    fn seed_prefix_cache_per_block(
        allocator: &Arc<Mutex<BlockAllocator>>,
        tokens: &[u32],
        block_size: u32,
        extra_keys_per_block: &[Vec<u64>],
    ) {
        let mut guard = allocator.lock().unwrap();
        let block_size_us = block_size as usize;
        let num_full = tokens.len() / block_size_us;
        let mut blocks = Vec::with_capacity(num_full);
        for _ in 0..num_full {
            blocks.push(
                guard
                    .allocate()
                    .expect("seed_prefix_cache_per_block: free block"),
            );
        }
        guard
            .cache_full_blocks_per_block(tokens, &blocks, block_size, extra_keys_per_block, 0)
            .expect("seed_prefix_cache_per_block: cache_full_blocks_per_block");
        for block in blocks {
            guard.free(block);
        }
    }

    #[test]
    fn test_new_validates_block_size() {
        let allocator = new_allocator(8, 4);
        // Build a pool whose block_size matches the allocator (4) so we
        // isolate the adapter-vs-allocator mismatch.
        let Some(pool_4) = maybe_test_pool(8, 4) else {
            eprintln!("skipping test_new_validates_block_size: Metal device unavailable");
            return;
        };
        let bad = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool_4), 8);
        assert!(bad.is_err(), "expected mismatch error, got Ok");
        let ok = PagedKVCacheAdapter::new(allocator, pool_4, 4);
        assert!(ok.is_ok(), "expected Ok, got {:?}", ok.err());
    }

    /// `PagedKVCacheAdapter::new` must reject a `LayerKVPool` whose
    /// `block_size` disagrees with the adapter, even when the allocator
    /// agrees. Otherwise downstream `update_keys_values` calls would
    /// compute slot indices against the wrong divisor.
    #[test]
    fn test_new_rejects_pool_block_size_mismatch() {
        let allocator = new_allocator(8, 4);
        // Pool intentionally built with block_size=8.
        let Some(mismatched_pool) = maybe_test_pool(8, 8) else {
            eprintln!(
                "skipping test_new_rejects_pool_block_size_mismatch: Metal device unavailable"
            );
            return;
        };
        let res = PagedKVCacheAdapter::new(allocator, mismatched_pool, 4);
        assert!(res.is_err(), "expected pool block_size mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("layer_kv_pool"),
            "error must reference layer_kv_pool, got: {msg}"
        );
    }

    /// `PagedKVCacheAdapter::new` must reject an allocator/pool pair
    /// whose `num_blocks` disagree.
    #[test]
    fn test_new_rejects_pool_num_blocks_mismatch() {
        let allocator = new_allocator(8, 4); // 8 blocks
        let Some(smaller_pool) = maybe_test_pool(4, 4) else {
            // 4 blocks
            eprintln!(
                "skipping test_new_rejects_pool_num_blocks_mismatch: Metal device unavailable"
            );
            return;
        };
        let res = PagedKVCacheAdapter::new(allocator, smaller_pool, 4);
        assert!(res.is_err(), "expected num_blocks mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("num_blocks"),
            "error must reference num_blocks, got: {msg}"
        );
    }

    /// `PagedKVCacheAdapter::new` must reject an allocator/pool pair whose
    /// MAXIMUM block counts disagree. `try_grow_pool` sizes the grow from
    /// the pool's max while `BlockAllocator::grow_by` silently caps at the
    /// allocator's lower max, so mismatched maxima would leave logical
    /// capacity short of the physical pool after a grow.
    #[test]
    fn test_new_rejects_pool_max_num_blocks_mismatch() {
        let allocator = new_allocator(8, 8); // num 8, max 8
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        // Pool with the matching live count (8) but a LARGER max (16).
        let larger_max_pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            8,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(e) => {
                eprintln!("skipping test_new_rejects_pool_max_num_blocks_mismatch: {e}");
                return;
            }
        };
        let res = PagedKVCacheAdapter::new(allocator, larger_max_pool, 8);
        assert!(res.is_err(), "expected max_num_blocks mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("max_num_blocks"),
            "error must reference max_num_blocks, got: {msg}"
        );
    }

    #[test]
    fn test_reset_for_new_request_initializes_state() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_reset_for_new_request_initializes_state: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(7).unwrap();
        let table = adapter.block_table().expect("block_table populated");
        assert_eq!(table.seq_id, 7);
        assert_eq!(table.num_blocks(), 0);
        assert_eq!(table.num_tokens(), 0);
        assert_eq!(adapter.cached_token_count(), 0);
        assert_eq!(adapter.current_token_count(), 0);
    }

    #[test]
    fn test_find_cached_prefix_miss() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_find_cached_prefix_miss: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        let res = adapter
            .find_cached_prefix(&[1, 2, 3, 4, 5], &[], 0, false)
            .unwrap();
        assert!(res.blocks.is_empty());
        assert_eq!(res.cached_token_count, 0);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 0);
        assert_eq!(adapter.cached_token_count(), 0);
    }

    #[test]
    fn test_find_cached_prefix_hit_after_register() {
        let allocator = new_allocator(8, 4);
        let tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_find_cached_prefix_hit_after_register: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(1).unwrap();
        // Look up with same 8 tokens — should hit both blocks.
        let res = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(res.blocks.len(), 2);
        assert_eq!(res.cached_token_count, 8);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 2);
        // Each lookup increments refcount; seed left blocks at 1 (prefix-cache
        // reference). After lookup_prefix we expect ref_count == 2.
        for b in &res.blocks {
            assert_eq!(b.get_ref_count(), 2, "lookup must incref");
        }
    }

    #[test]
    fn test_find_cached_prefix_with_max_tokens_caps_before_lookup() {
        let allocator = new_allocator(8, 4);
        let tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!(
                "skipping test_find_cached_prefix_with_max_tokens_caps_before_lookup: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(1).unwrap();

        // Exact 8-token prompt with max hit length 7 should reuse only the
        // first 4-token block. The final block must be recomputed.
        let res = adapter
            .find_cached_prefix_with_max_tokens(&tokens, &[], 0, false, 7)
            .unwrap();
        assert_eq!(res.blocks.len(), 1);
        assert_eq!(res.cached_token_count, 4);
        assert_eq!(adapter.cached_token_count(), 4);
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 1);
    }

    /// The vLLM-style `max_cache_hit_tokens = prompt.len() - 1` cap is what
    /// production callers use to avoid the zero-delta corner case. With the cap
    /// applied, even when the entire prompt is already cached, the lookup must
    /// leave at least the trailing block out of the reuse set so the model has
    /// a non-empty prefill suffix to forward. Without this cap the paged
    /// forward errors with `chat_*_core_paged: zero-delta prompt (every token
    /// cached) is not yet supported` for client retries of an earlier identical
    /// turn.
    #[test]
    fn test_find_cached_prefix_with_max_tokens_zero_delta_regression() {
        let allocator = new_allocator(8, 4);
        // Cache a full 8-token (2-block) prompt — same shape a previous
        // turn would have registered.
        let tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!(
                "skipping test_find_cached_prefix_with_max_tokens_zero_delta_regression: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(1).unwrap();

        // Production call shape: `max_cache_hit_tokens = prompt.len() - 1`
        // (= 7 here). The cache holds the full 8 tokens but the cap rounds
        // the lookup down to the first full block (4 tokens), so the model
        // sees 4 cached tokens + 4 suffix tokens → safe to prefill.
        let max_cap = (tokens.len() - 1) as u32;
        let res = adapter
            .find_cached_prefix_with_max_tokens(&tokens, &[], 0, false, max_cap)
            .unwrap();
        // Strictly less than prompt length — the cap MUST leave room for
        // the prefill.
        assert!(
            (res.cached_token_count as usize) < tokens.len(),
            "max_cache_hit_tokens cap must guarantee suffix_len > 0; got \
             cached_token_count={}, prompt_len={}",
            res.cached_token_count,
            tokens.len()
        );
    }

    #[test]
    fn test_find_cached_prefix_per_block_with_max_tokens_zero_delta_regression() {
        let allocator = new_allocator(8, 4);
        let tokens: Vec<u32> = (0..8).collect();
        // 2 full blocks of size 4 → 2 per-block extra-key vecs. Empty
        // per-block keys produce hashes bit-equal to the flat variant
        // with `extra_keys = &[]` — exactly the text-only paged dispatch
        // path Qwen3.5 dense / MoE use today.
        let per_block: Vec<Vec<u64>> = vec![Vec::new(), Vec::new()];
        {
            let mut guard = allocator.lock().unwrap();
            let num_full = tokens.len() / 4;
            let mut blocks = Vec::with_capacity(num_full);
            for _ in 0..num_full {
                blocks.push(guard.allocate().expect("free block"));
            }
            guard
                .cache_full_blocks_per_block(&tokens, &blocks, 4, &per_block, 0)
                .expect("cache_full_blocks_per_block");
            // Free the seed handles; the cache's logical ref keeps each
            // block alive at refcount = 1 so a subsequent lookup hits.
            for b in blocks {
                guard.free(b);
            }
        }

        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_find_cached_prefix_per_block_with_max_tokens_zero_delta_regression: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(1).unwrap();

        let max_cap = (tokens.len() - 1) as u32;
        let res = adapter
            .find_cached_prefix_per_block_with_max_tokens(&tokens, &per_block, 0, false, max_cap)
            .unwrap();
        assert!(
            (res.cached_token_count as usize) < tokens.len(),
            "per-block max_cache_hit_tokens cap must guarantee suffix_len > 0; got \
             cached_token_count={}, prompt_len={}",
            res.cached_token_count,
            tokens.len()
        );
    }

    #[test]
    fn test_allocate_suffix_blocks_no_prefix() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_allocate_suffix_blocks_no_prefix: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        // 10 tokens, block_size=4 -> ceil(10/4) = 3 new blocks.
        let n = adapter.allocate_suffix_blocks(10).unwrap();
        assert_eq!(n, 3);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 3);
        // record_tokens not called yet, so num_tokens stays 0.
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 0);
    }

    #[test]
    fn test_allocate_suffix_blocks_after_prefix() {
        let allocator = new_allocator(8, 4);
        let prefix_tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &prefix_tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_allocate_suffix_blocks_after_prefix: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(2).unwrap();
        let res = adapter
            .find_cached_prefix(&prefix_tokens, &[], 0, false)
            .unwrap();
        assert_eq!(res.cached_token_count, 8);
        assert_eq!(res.blocks.len(), 2);

        // Want 13 total tokens; 8 already cached → 5 more → ceil(5/4) = 2 blocks.
        let n = adapter.allocate_suffix_blocks(13).unwrap();
        assert_eq!(n, 2);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 4);
    }

    #[test]
    fn test_record_tokens_appends_to_request_tokens_and_updates_num_tokens() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!(
                "skipping test_record_tokens_appends_to_request_tokens_and_updates_num_tokens: \
                 Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();

        adapter.record_tokens(&[10, 20, 30]).unwrap();
        assert_eq!(adapter.current_token_count(), 3);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 3);

        adapter.record_tokens(&[40]).unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);
    }

    #[test]
    fn test_rollback_last_tokens_reverts_record() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!("skipping test_rollback_last_tokens_reverts_record: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[10, 20, 30, 40]).unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);

        // Rolling back 1 token must restore the cursor and num_tokens
        // exactly as if record_tokens had never been called for that
        // last token.
        adapter.rollback_last_tokens(1).unwrap();
        assert_eq!(adapter.current_token_count(), 3);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 3);
        assert_eq!(adapter.request_tokens(), &[10, 20, 30]);

        // Subsequent record_tokens advances the cursor again, simulating
        // the dispatcher's "C++ failed, retry through pure-Rust" path
        // where run_paged_decode_step calls record_tokens(&[token_id]).
        adapter.record_tokens(&[40]).unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);
        assert_eq!(adapter.request_tokens(), &[10, 20, 30, 40]);

        // Asking to roll back more than recorded must error without
        // mutating state.
        let prior = adapter.current_token_count();
        let err = adapter.rollback_last_tokens(prior + 1).unwrap_err();
        assert!(err.contains("cannot roll back"), "{err}");
        assert_eq!(adapter.current_token_count(), prior);
    }

    /// Regression: aligned rollback to 0 on a sliding-window request that has
    /// both pruned null-block placeholders AND cached live blocks MUST NOT
    /// return the reserved `null_block` to `BlockAllocator`.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_rollback_last_tokens_preserves_sliding_null_block() {
        const WINDOW: u32 = 16;
        let Some(mut fixture) = build_sliding_prefill_fixture(WINDOW).expect("sliding fixture")
        else {
            eprintln!("skipping sliding null-block rollback test: Metal GPU not available");
            return;
        };
        let null_id = fixture.null_block_id;
        let null_ref = Arc::clone(
            fixture
                .adapter
                .null_block_for_test()
                .expect("sliding adapter holds reserved null_block"),
        );
        assert_eq!(null_ref.get_ref_count(), 1);
        fixture.adapter.activate_request(7).unwrap();
        let table = fixture.adapter.block_table().unwrap();
        assert!(
            table.blocks().iter().any(|b| b.block_id == null_id),
            "fixture must contain at least one pruned null placeholder"
        );
        // Publish a live (non-null) page into `prefix_cache` so rolling back
        // to 0 triggers `detach_empty_from = Some(0)` across BOTH null
        // placeholders and cached live pages.
        let live_block = table
            .blocks()
            .iter()
            .find(|b| b.block_id != null_id)
            .cloned()
            .expect("fixture must contain live blocks");
        let bs = fixture.adapter.block_size();
        let dummy_tokens = vec![1u32; bs as usize];
        {
            let mut guard = fixture.adapter.allocator().lock().unwrap();
            assert_eq!(
                guard
                    .cache_full_blocks(&dummy_tokens, &[Arc::clone(&live_block)], bs, &[], 0)
                    .unwrap(),
                1
            );
        }

        let total = fixture.adapter.current_token_count();
        fixture.adapter.rollback_last_tokens(total).unwrap();
        assert_eq!(fixture.adapter.current_token_count(), 0);
        assert_eq!(fixture.adapter.block_table().unwrap().num_blocks(), 0);
        assert_eq!(
            null_ref.get_ref_count(),
            1,
            "rollback must NEVER decref or free the reserved sliding null_block"
        );

        // Drain every allocatable block from the allocator and confirm it
        // never hands out `null_id`.
        let mut drained = Vec::new();
        {
            let mut guard = fixture.adapter.allocator().lock().unwrap();
            while let Some(block) = guard.allocate() {
                assert_ne!(
                    block.block_id, null_id,
                    "allocator must NEVER hand out reserved sliding null_block after rollback"
                );
                drained.push(block);
            }
            for block in drained {
                guard.free(block);
            }
        }
    }

    /// Regression: when `record_tokens` lazily allocated a new block to
    /// hold the new token (block_size=4, going from 4 to 5 tokens), and
    /// then we roll back, the freshly-allocated block stays attached to
    /// the request — which is fine: the immediate retry through
    /// `record_tokens` reuses it without re-allocating, and
    /// `release_request` frees it normally at end-of-turn. This
    /// reproduces the exact state machinery the dispatcher fallback
    /// hits when the C++ forward fails on a block-boundary decode step.
    #[test]
    fn test_rollback_after_block_boundary_record_keeps_block() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(allocator, 4) else {
            eprintln!(
                "skipping test_rollback_after_block_boundary_record_keeps_block: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        // Pre-allocate one block (block_size=4 → 4 slots).
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        let blocks_before_boundary = adapter.num_allocated_blocks();
        assert_eq!(blocks_before_boundary, 1);

        // Crossing the block boundary (5th token) lazily allocates a
        // second block.
        adapter.record_tokens(&[5]).unwrap();
        let blocks_after_boundary = adapter.num_allocated_blocks();
        assert_eq!(blocks_after_boundary, 2);

        // Rollback. The freshly-allocated 2nd block stays attached
        // (rollback only touches the cursor, not the block table) so
        // the next record_tokens call reuses it without re-allocating.
        adapter.rollback_last_tokens(1).unwrap();
        assert_eq!(adapter.current_token_count(), 4);
        assert_eq!(adapter.num_allocated_blocks(), 2);

        // Retry: record_tokens(&[5]) writes into the still-attached
        // 2nd block — `ensure_blocks_for_total_tokens` no-ops because
        // `current_blocks (2) >= needed_total_blocks (2)`.
        adapter.record_tokens(&[5]).unwrap();
        assert_eq!(adapter.current_token_count(), 5);
        assert_eq!(adapter.num_allocated_blocks(), 2);
        assert_eq!(adapter.request_tokens(), &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_register_full_blocks_for_reuse_idempotent() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_register_full_blocks_for_reuse_idempotent: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2, "two full blocks of size 4 = 8 tokens");

        // Second adapter on the same allocator should now see the cached prefix.
        let mut adapter2 = maybe_adapter(allocator, 4).expect("first pool succeeded; second must");
        adapter2.reset_for_new_request(1).unwrap();
        let res = adapter2
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .unwrap();
        assert_eq!(res.cached_token_count, 8);
        assert_eq!(res.blocks.len(), 2);
    }

    /// Adapter-level proof of vLLM's first-block-only
    /// `cache_salt` semantics: registering blocks via the adapter under
    /// `cache_salt = A` does NOT publish them to a tenant looking up
    /// under `cache_salt = B`. This is the user-facing version of the
    /// allocator-level `cache_salt_only_affects_first_block_hash` test;
    /// it exercises the full adapter API surface
    /// (`find_cached_prefix` + `register_full_blocks_for_reuse`) with
    /// matching salts on both sides of the registration / lookup, then
    /// flips one and asserts the cross-tenant miss.
    #[test]
    fn cache_salt_isolates_prefix_lookup_first_block() {
        let allocator = new_allocator(8, 4);
        // Project is macOS+Metal-only (CLAUDE.md "Known Limitations"), so this
        // test must never be silently bypassable: it is the spec-required proof
        // of adapter-level salt isolation. The allocator-level proofs in
        // `block_allocator.rs` (`cache_salt_only_affects_first_block_hash`,
        // `cache_salt_not_mixed_into_block_n_for_n_gt_0`) run without Metal and
        // remain the canonical hash-mixing proofs; this test additionally
        // verifies the property survives through the adapter's
        // `find_cached_prefix` path on a real `LayerKVPool`. If a hypothetical
        // future Metal-less CI host hits this, fail loudly instead of greening.
        //
        // Construct via `maybe_test_pool` directly (instead of `maybe_adapter`)
        // so a pool-construction failure surfaces the underlying error string
        // — `maybe_adapter`'s sibling `maybe_test_pool` swallows
        // "No Metal device found" into `None` (used by every other adapter
        // test to skip), but here we want the real error in the panic message.
        let pool = mlx_paged_attn::LayerKVPool::new_for_test(
            mlx_paged_attn::PagedAttentionConfig {
                block_size: 4,
                num_kv_heads: 1,
                head_size: 32,
                num_layers: 2,
                ..mlx_paged_attn::PagedAttentionConfig::default()
            },
            8,
            2,
            mlx_paged_attn::metal::MetalDtype::Float16,
        )
        .unwrap_or_else(|e| {
            panic!(
                "cache_salt_isolates_prefix_lookup_first_block: this test \
                 intentionally panics instead of skipping because it is the \
                 spec-required adapter-level proof of vLLM first-block-only \
                 cache_salt isolation, and the project is macOS+Metal-only \
                 (CLAUDE.md \"Known Limitations\"). LayerKVPool construction \
                 failed: {e}"
            )
        });
        let pool = Arc::new(pool);
        let mut adapter_a = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("PagedKVCacheAdapter::new must succeed once the pool exists");
        adapter_a.reset_for_new_request(0).unwrap();

        // Tenant A registers a fully-formed 2-block (8-token) prefix
        // under cache_salt=A.
        adapter_a.allocate_suffix_blocks(8).unwrap();
        adapter_a.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let salt_a: u64 = 0xAAAA_AAAA_AAAA_AAAA;
        let salt_b: u64 = 0xBBBB_BBBB_BBBB_BBBB;
        let registered = adapter_a
            .register_full_blocks_for_reuse(&[], salt_a)
            .unwrap();
        assert_eq!(registered, 2);

        // Tenant B (different cache_salt) tries to look up the same
        // tokens. The first-block hash differs because the salt is mixed
        // into block 0 only — so block 0 misses, the chain breaks, and
        // tenant A's cached blocks are NOT reused. This is the load-
        // bearing isolation property: cache_salt = "namespace" of the
        // first block of the prefix cache.
        let mut adapter_b = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("PagedKVCacheAdapter::new must succeed for tenant B");
        adapter_b.reset_for_new_request(1).unwrap();
        let res_miss = adapter_b
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], salt_b, false)
            .unwrap();
        assert_eq!(
            res_miss.cached_token_count, 0,
            "different cache_salt must isolate block 0; cross-tenant prefix reuse forbidden"
        );
        assert!(res_miss.blocks.is_empty());

        // Sanity: same salt on the lookup side hits — proves the miss
        // above wasn't due to anything else (different tokens, missing
        // registration, eviction, etc.).
        let mut adapter_c = PagedKVCacheAdapter::new(allocator, pool, 4)
            .expect("PagedKVCacheAdapter::new must succeed for tenant C");
        adapter_c.reset_for_new_request(2).unwrap();
        let res_hit = adapter_c
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], salt_a, false)
            .unwrap();
        assert_eq!(
            res_hit.cached_token_count, 8,
            "matching cache_salt must hit the registered prefix"
        );
        assert_eq!(res_hit.blocks.len(), 2);
    }

    /// Adapter-level proof of vLLM's `skip_reading_prefix_cache`
    /// semantics (`vllm/v1/request.py:169`,
    /// `vllm/v1/core/kv_cache_manager.py:199`): when `skip_lookup = true`,
    /// `find_cached_prefix` short-circuits the lookup and returns 0
    /// cached tokens, even when the data is registered and would
    /// otherwise hit. Suppression is read-only — the registered blocks
    /// stay reachable for any future request that doesn't pass the flag.
    /// This is the spec-required proof of the read-side gate, so it
    /// constructs the pool directly via `LayerKVPool::new_for_test` and
    /// `.expect`s success rather than skipping silently
    /// (mirrors `cache_salt_isolates_prefix_lookup_first_block`).
    #[test]
    fn skip_lookup_short_circuits_prefix_cache_read() {
        let allocator = new_allocator(8, 4);
        // Project is macOS+Metal-only (CLAUDE.md "Known Limitations"); fail
        // loudly if a hypothetical Metal-less host hits this — the
        // suppression contract must not silently green on missing GPU.
        let pool = mlx_paged_attn::LayerKVPool::new_for_test(
            mlx_paged_attn::PagedAttentionConfig {
                block_size: 4,
                num_kv_heads: 1,
                head_size: 32,
                num_layers: 2,
                ..mlx_paged_attn::PagedAttentionConfig::default()
            },
            8,
            2,
            mlx_paged_attn::metal::MetalDtype::Float16,
        )
        .unwrap_or_else(|e| {
            panic!(
                "skip_lookup_short_circuits_prefix_cache_read: this test \
                 intentionally panics instead of skipping because it is the \
                 spec-required adapter-level proof of vLLM \
                 skip_reading_prefix_cache read-side suppression, and the \
                 project is macOS+Metal-only. LayerKVPool construction \
                 failed: {e}"
            )
        });
        let pool = Arc::new(pool);
        let mut adapter_a = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("PagedKVCacheAdapter::new must succeed once the pool exists");

        // Request A registers a fully-formed 2-block (8-token) prefix for
        // future cross-request reuse. After this point a fresh adapter
        // looking up the same tokens with skip_lookup=false MUST hit.
        adapter_a.reset_for_new_request(0).unwrap();
        adapter_a.allocate_suffix_blocks(8).unwrap();
        adapter_a.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let registered = adapter_a.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2);
        adapter_a.release_request().unwrap();

        // Assertion 1: same tokens, skip_lookup=false → cache HIT.
        // Confirms the data is reachable (so assertion 2's miss is
        // attributable to the gate, not to a missing registration).
        let mut adapter_b = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("PagedKVCacheAdapter::new must succeed for adapter_b");
        adapter_b.reset_for_new_request(1).unwrap();
        let res_hit = adapter_b
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .expect("find_cached_prefix with skip_lookup=false must succeed");
        assert!(
            res_hit.cached_token_count > 0,
            "skip_lookup=false: registered 8-token prefix must be reachable \
             (got cached_token_count = {})",
            res_hit.cached_token_count
        );
        assert!(!res_hit.blocks.is_empty());
        adapter_b.release_request().unwrap();

        // Assertion 2: same tokens, skip_lookup=true → cache MISS even
        // though the registration is still live. Mirrors vLLM
        // `kv_cache_manager.py:199` `skip_reading_prefix_cache` short-
        // circuit.
        let mut adapter_c = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("PagedKVCacheAdapter::new must succeed for adapter_c");
        adapter_c.reset_for_new_request(2).unwrap();
        let res_skip = adapter_c
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, true)
            .expect("find_cached_prefix with skip_lookup=true must succeed");
        assert_eq!(
            res_skip.cached_token_count, 0,
            "skip_lookup=true must short-circuit the prefix-cache read; \
             expected 0 cached tokens, got {}",
            res_skip.cached_token_count
        );
        assert!(
            res_skip.blocks.is_empty(),
            "skip_lookup=true must return an empty block list"
        );
        adapter_c.release_request().unwrap();

        // Assertion 3: the suppressed lookup MUST NOT have evicted
        // anything. vLLM's `skip_reading_prefix_cache` is read-side only;
        // a third request that does not set the flag must still hit.
        let mut adapter_d = PagedKVCacheAdapter::new(allocator, pool, 4)
            .expect("PagedKVCacheAdapter::new must succeed for adapter_d");
        adapter_d.reset_for_new_request(3).unwrap();
        let res_after = adapter_d
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .expect("find_cached_prefix after suppressed lookup must succeed");
        assert!(
            res_after.cached_token_count > 0,
            "skip_lookup=true must NOT have evicted the registered prefix; \
             post-suppression find_cached_prefix(skip_lookup=false) must \
             still hit (got cached_token_count = {})",
            res_after.cached_token_count
        );
    }

    #[test]
    fn test_release_request_decrefs_blocks() {
        let allocator = new_allocator(8, 4);
        let initial_free = allocator.lock().unwrap().num_free_blocks();
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_release_request_decrefs_blocks: Metal unavailable");
            return;
        };

        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap(); // 2 blocks
        assert_eq!(
            allocator.lock().unwrap().num_free_blocks(),
            initial_free - 2
        );

        let freed = adapter.release_request().unwrap();
        assert_eq!(freed, 2);
        assert!(adapter.block_table().is_none());
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), initial_free);

        // Calling twice is a no-op.
        let again = adapter.release_request().unwrap();
        assert_eq!(again, 0);
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), initial_free);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn release_request_none_path_clears_stale_decode_metadata() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping release_request_none_path_clears_stale_decode_metadata: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter
            .decode_attention_inputs()
            .expect("populate decode metadata");
        let stale = adapter
            .meta_mut_for_test()
            .request
            .decode_attention_inputs_cache
            .take()
            .expect("decode cache populated");

        assert_eq!(adapter.release_request().unwrap(), 1);
        // Recreate the historical bad state: no request table, but a stale
        // graph metadata cache survived a prior failed cleanup.
        adapter
            .meta_mut_for_test()
            .request
            .decode_attention_inputs_cache = Some(stale);
        assert_eq!(adapter.release_request().unwrap(), 0);
        assert!(
            adapter
                .meta_for_test()
                .request
                .decode_attention_inputs_cache
                .is_none(),
            "idempotent release must repair stale request-shaped metadata"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn release_request_is_transactional_when_allocator_lock_is_poisoned() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping release_request_is_transactional_when_allocator_lock_is_poisoned: \
                 Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter
            .decode_attention_inputs()
            .expect("populate decode metadata");

        let poison_allocator = Arc::clone(&allocator);
        let poisoned = std::thread::spawn(move || {
            let _guard = poison_allocator.lock().expect("lock before poison");
            panic!("poison allocator for release regression");
        })
        .join();
        assert!(poisoned.is_err());

        let error = adapter
            .release_request()
            .expect_err("poisoned allocator must reject release");
        assert!(error.contains("poisoned"), "unexpected error: {error}");
        assert!(
            adapter.block_table().is_some(),
            "failed release must retain the live table transactionally"
        );
        assert_eq!(adapter.request_tokens(), &[1, 2, 3, 4]);
        assert!(
            adapter
                .meta_for_test()
                .request
                .decode_attention_inputs_cache
                .is_none(),
            "failed release must still clear graph-native metadata"
        );
    }

    #[test]
    fn test_register_then_release_keeps_blocks_alive_in_prefix_cache() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_register_then_release_keeps_blocks_alive_in_prefix_cache: \
                 Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        adapter.allocate_suffix_blocks(8).unwrap();
        let tokens: Vec<u32> = (10..18).collect();
        adapter.record_tokens(&tokens).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2);

        // Release this request. Because register_prefix doesn't bump the
        // refcount but DOES hold an Arc clone in prefix_cache, freeing the
        // request's reference brings refcount to 1 (held by the cache map +
        // the `allocated` map). The block survives prefix lookup.
        let freed = adapter.release_request().unwrap();
        assert_eq!(freed, 2);

        // A fresh adapter on the same allocator can resurrect the prefix.
        let mut adapter2 = maybe_adapter(allocator, 4).expect("first pool succeeded; second must");
        adapter2.reset_for_new_request(1).unwrap();
        let res = adapter2.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(
            res.cached_token_count, 8,
            "prefix cache must survive release_request"
        );
        assert_eq!(res.blocks.len(), 2);
    }

    #[test]
    fn test_two_adapters_share_prefix() {
        // Adapter A finishes a request whose first 8 tokens are SYS_8 and
        // next 4 are USER_A_4 → 3 full blocks. Register A's blocks, release.
        // Adapter B starts a new request with SYS_8 + USER_B_4. The first 2
        // blocks (SYS_8) are shared via the prefix cache; USER_B_4 differs
        // so block 3 is a miss.
        let allocator = new_allocator(16, 4);
        let sys_tokens: Vec<u32> = (1..=8).collect();
        let user_a_tokens: Vec<u32> = vec![100, 101, 102, 103];
        let user_b_tokens: Vec<u32> = vec![200, 201, 202, 203];

        let mut full_a = sys_tokens.clone();
        full_a.extend_from_slice(&user_a_tokens);
        let mut full_b = sys_tokens.clone();
        full_b.extend_from_slice(&user_b_tokens);

        // Adapter A.
        let Some(mut adapter_a) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_two_adapters_share_prefix: Metal unavailable");
            return;
        };
        adapter_a.reset_for_new_request(0).unwrap();
        adapter_a
            .allocate_suffix_blocks(full_a.len() as u32)
            .unwrap();
        adapter_a.record_tokens(&full_a).unwrap();
        let reg_a = adapter_a.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(reg_a, 3);
        adapter_a.release_request().unwrap();

        // Adapter B.
        let mut adapter_b = maybe_adapter(allocator, 4).expect("first pool succeeded; second must");
        adapter_b.reset_for_new_request(1).unwrap();
        let res = adapter_b
            .find_cached_prefix(&full_b, &[], 0, false)
            .unwrap();
        // SYS prefix shared (8 tokens / 2 blocks); USER_B differs → miss.
        assert_eq!(
            res.cached_token_count, 8,
            "shared SYS prefix must hit even when USER suffix differs"
        );
        assert_eq!(res.blocks.len(), 2);
    }

    /// De-risk the request-table port independently of its bookkeeping:
    /// two simultaneously-live adapters may share the same allocator AND the
    /// same physical K/V pool, and a prefix published by A is attached to B's
    /// own block table without copying or renumbering its physical blocks.
    ///
    /// This is the Rust-side equivalent of vLLM's global `BlockPool` plus
    /// request-keyed `req_to_blocks`: physical storage is model-global while
    /// the logical block-table cursor remains request-owned.
    #[test]
    fn two_live_adapters_share_prefix_blocks_in_one_pool() {
        let allocator = new_allocator(16, 4);
        let Some(pool) = maybe_test_pool(16, 4) else {
            eprintln!(
                "skipping two_live_adapters_share_prefix_blocks_in_one_pool: Metal unavailable"
            );
            return;
        };
        let mut adapter_a = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4)
            .expect("adapter A must share the model pool");
        let mut adapter_b = PagedKVCacheAdapter::new(allocator, Arc::clone(&pool), 4)
            .expect("adapter B must share the model pool");
        assert!(Arc::ptr_eq(
            adapter_a.layer_kv_pool(),
            adapter_b.layer_kv_pool()
        ));

        let tokens: Vec<u32> = (1..=8).collect();
        adapter_a.reset_for_new_request(10).unwrap();
        adapter_a
            .allocate_suffix_blocks(tokens.len() as u32)
            .unwrap();
        adapter_a.record_tokens(&tokens).unwrap();
        adapter_a.register_full_blocks_for_reuse(&[], 0).unwrap();
        let a_ids = adapter_a.block_table().unwrap().block_ids();

        // A remains live here: B must acquire its own references to exactly
        // the same physical blocks, not rely on A releasing first.
        adapter_b.reset_for_new_request(20).unwrap();
        let hit = adapter_b
            .find_cached_prefix(&tokens, &[], 0, false)
            .expect("B must attach A's published prefix");
        assert_eq!(hit.cached_token_count, tokens.len() as u32);
        assert_eq!(adapter_b.block_table().unwrap().block_ids(), a_ids);
        assert_eq!(
            adapter_b.block_table().unwrap().physical_revision(),
            1,
            "B's request-owned table must record the shared prefix batch attachment"
        );
    }

    #[test]
    fn request_table_alternates_rows_without_releasing_either() {
        let allocator = new_allocator(16, 4);
        let Some(pool) = maybe_test_pool(16, 4) else {
            eprintln!(
                "skipping request_table_alternates_rows_without_releasing_either: Metal unavailable"
            );
            return;
        };
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 4).unwrap();

        adapter.begin_request(101).unwrap();
        adapter.allocate_suffix_blocks_for(101, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        adapter.begin_request(202).unwrap();
        adapter.allocate_suffix_blocks_for(202, 8).unwrap();
        adapter
            .record_tokens(&[20, 21, 22, 23, 24, 25, 26, 27])
            .unwrap();
        assert_eq!(adapter.request_count(), 2);

        adapter.record_token_for(101, 5).unwrap();
        adapter.record_token_for(202, 28).unwrap();
        assert_eq!(adapter.current_token_count_for(101), Some(5));
        assert_eq!(adapter.current_token_count_for(202), Some(9));
        assert_eq!(adapter.block_table_for(101).unwrap().num_tokens(), 5);
        assert_eq!(adapter.block_table_for(202).unwrap().num_tokens(), 9);
        assert_ne!(
            adapter.block_table_for(101).unwrap().block_ids(),
            adapter.block_table_for(202).unwrap().block_ids(),
            "independent rows must not alias a whole logical block table"
        );

        assert!(adapter.release_request_for(101).unwrap() > 0);
        assert_eq!(adapter.request_count(), 1);
        assert_eq!(adapter.current_token_count_for(202), Some(9));
    }

    #[test]
    fn request_table_allocation_failure_rolls_back_only_that_row() {
        let allocator = new_allocator(3, 4);
        let Some(pool) = maybe_test_pool(3, 4) else {
            eprintln!(
                "skipping request_table_allocation_failure_rolls_back_only_that_row: Metal unavailable"
            );
            return;
        };
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 4).unwrap();
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        let a_ids = adapter.block_table().unwrap().block_ids();

        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 4).unwrap();
        adapter.record_tokens(&[20, 21, 22, 23]).unwrap();
        let b_ids = adapter.block_table().unwrap().block_ids();

        let error = adapter
            .activate_request(1)
            .and_then(|()| adapter.record_tokens(&[5, 6, 7, 8, 9, 10, 11, 12]))
            .expect_err("A needs two more blocks but only one is free");
        assert!(
            error.contains("could not reserve 2 more block"),
            "got: {error}"
        );
        assert_eq!(adapter.current_token_count_for(1), Some(4));
        assert_eq!(adapter.block_table_for(1).unwrap().block_ids(), a_ids);
        assert_eq!(adapter.current_token_count_for(2), Some(4));
        assert_eq!(adapter.block_table_for(2).unwrap().block_ids(), b_ids);
    }

    /// `record_tokens_batched` snapshots every row's pre-record cursor, then
    /// advances each request exactly one token — the batched-decode
    /// `planned_rows` contract the model families consume.
    #[test]
    fn record_tokens_batched_returns_prerecord_positions_and_advances() {
        let Some(mut adapter) = maybe_adapter(new_allocator(16, 4), 4) else {
            eprintln!(
                "skipping record_tokens_batched_returns_prerecord_positions_and_advances: Metal unavailable"
            );
            return;
        };
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 8).unwrap();
        adapter.record_tokens(&[5, 6, 7, 8, 9, 10, 11, 12]).unwrap();

        let planned = adapter
            .record_tokens_batched(&[(1, 100), (2, 200)])
            .unwrap();
        assert_eq!(planned, vec![(1, 4), (2, 8)]);
        assert_eq!(adapter.current_token_count_for(1), Some(5));
        assert_eq!(adapter.current_token_count_for(2), Some(9));
        assert_eq!(adapter.request_tokens_for(1).unwrap().last(), Some(&100));
        assert_eq!(adapter.request_tokens_for(2).unwrap().last(), Some(&200));
    }

    /// A duplicated seq_id is rejected during the snapshot pass, before ANY
    /// row's token is recorded.
    #[test]
    fn record_tokens_batched_rejects_duplicate_sequence() {
        let Some(mut adapter) = maybe_adapter(new_allocator(16, 4), 4) else {
            eprintln!(
                "skipping record_tokens_batched_rejects_duplicate_sequence: Metal unavailable"
            );
            return;
        };
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        let error = adapter
            .record_tokens_batched(&[(1, 100), (1, 200)])
            .expect_err("a duplicated seq_id must be rejected");
        assert!(error.contains("duplicate sequence 1"), "got: {error}");
        assert_eq!(adapter.current_token_count_for(1), Some(4));
        assert_eq!(adapter.request_tokens_for(1).unwrap(), &[1, 2, 3, 4]);
    }

    /// A mid-batch record failure unwinds the already-recorded rows
    /// newest-first, leaving every request exactly where the wave started.
    /// A 5-of-6 pool (below the max, so the wave gate passes) with the grow
    /// probe declining: three 1-block rows leave two free blocks, so rows 1
    /// and 2 cross a block boundary and row 3 exhausts the allocator —
    /// exercising the reverse-order rollback of both rows.
    #[cfg(target_os = "macos")]
    #[test]
    fn record_tokens_batched_rolls_back_prior_rows_on_failure() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            5,
            6,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                eprintln!(
                    "skipping record_tokens_batched_rolls_back_prior_rows_on_failure: {error}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(5, 6, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.set_grow_headroom_probe_override(Some(Arc::new(|_: u32| -> Result<u32, String> {
            Ok(0)
        })));
        let prompt: Vec<u32> = (1..=8).collect();
        for seq_id in [1, 2, 3] {
            adapter.begin_request(seq_id).unwrap();
            adapter.allocate_suffix_blocks_for(seq_id, 8).unwrap();
            adapter.record_tokens(&prompt).unwrap();
        }

        let error = adapter
            .record_tokens_batched(&[(1, 100), (2, 200), (3, 300)])
            .expect_err("row 3's record must fail on allocator exhaustion");
        assert!(
            error.contains("failed to record sequence 3"),
            "got: {error}"
        );
        for seq_id in [1, 2, 3] {
            assert_eq!(adapter.current_token_count_for(seq_id), Some(8));
            assert_eq!(adapter.request_tokens_for(seq_id).unwrap(), &prompt[..]);
            assert_eq!(adapter.block_table_for(seq_id).unwrap().num_tokens(), 8);
        }
    }

    fn cache_dead_chain(allocator: &Arc<Mutex<BlockAllocator>>, tokens: &[u32]) {
        let mut guard = allocator.lock().unwrap();
        let block_size = guard.block_size();
        let blocks: Vec<_> = (0..tokens.len() as u32 / block_size)
            .map(|_| guard.allocate().expect("a block for the dead chain"))
            .collect();
        guard
            .cache_full_blocks(tokens, &blocks, block_size, &[], 0)
            .expect("cache the dead chain");
        for block in blocks {
            guard.free(block);
        }
    }

    fn chain_hit_blocks(allocator: &Arc<Mutex<BlockAllocator>>, tokens: &[u32]) -> usize {
        let mut guard = allocator.lock().unwrap();
        let block_size = guard.block_size();
        let (hit, _) = guard.find_longest_cache_hit(tokens, block_size, &[], 0);
        let n = hit.len();
        for block in hit {
            guard.free(block);
        }
        n
    }

    /// At the max pool a wave records all of its rows or none: two rows at
    /// a full block each need 2 more blocks against 0 free and 1 evictable.
    /// Mutation: drop the `check_wave_fits` call in `record_decode_wave` →
    /// red (row 1 takes the dead leaf, hit 0, the error names sequence 2).
    #[test]
    fn max_pool_wave_records_nothing_it_cannot_cover() {
        let allocator = new_allocator(3, 4);
        let Some(pool) = maybe_test_pool(3, 4) else {
            eprintln!("skipping max_pool_wave_records_nothing_it_cannot_cover: Metal unavailable");
            return;
        };
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), pool, 4).unwrap();
        for (seq_id, base) in [(1, 1), (2, 20)] {
            adapter.begin_request(seq_id).unwrap();
            adapter.allocate_suffix_blocks_for(seq_id, 4).unwrap();
            adapter
                .record_tokens(&[base, base + 1, base + 2, base + 3])
                .unwrap();
        }
        let dead = [50, 51, 52, 53];
        cache_dead_chain(&allocator, &dead);
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), 0);

        let error = adapter
            .record_tokens_batched(&[(1, 9), (2, 9)])
            .expect_err("the wave needs 2 blocks with 1 evictable");
        assert!(
            error.contains("could not reserve 2 more block"),
            "got: {error}"
        );
        assert!(!error.contains("sequence 2"), "got: {error}");
        assert_eq!(adapter.current_token_count_for(1), Some(4));
        assert_eq!(adapter.current_token_count_for(2), Some(4));
        assert_eq!(chain_hit_blocks(&allocator, &dead), 1);
    }

    /// At the max pool a sliding restore takes nothing it cannot cover.
    /// Mutation: the bare `allocate()` loop in `restore_sliding_prefix_for`
    /// → red (the dead chain is evicted and the error says 1 of 2).
    #[test]
    fn sliding_restore_at_the_max_evicts_nothing_it_cannot_cover() {
        let allocator = new_allocator(3, 4);
        let Some(pool) = maybe_test_pool(3, 4) else {
            eprintln!(
                "skipping sliding_restore_at_the_max_evicts_nothing_it_cannot_cover: Metal unavailable"
            );
            return;
        };
        let num_layers = pool.num_layers();
        let mut adapter =
            PagedKVCacheAdapter::new_sliding(Arc::clone(&allocator), pool, 4, 8, 64).unwrap();
        let dead = [50, 51, 52, 53];
        cache_dead_chain(&allocator, &dead);
        let held = allocator
            .lock()
            .unwrap()
            .allocate()
            .expect("the last free block");
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), 0);

        let layer_kv = (0..num_layers)
            .map(|_| {
                Ok((
                    MxArray::from_float32(&[0.0], &[1])?,
                    MxArray::from_float32(&[0.0], &[1])?,
                ))
            })
            .collect::<napi::Result<Vec<_>>>()
            .expect("placeholder layer arrays");
        let prompt: Vec<u32> = (0..8).collect();
        let error = adapter
            .restore_sliding_prefix_for(7, &prompt, 8, &layer_kv)
            .expect_err("2 live blocks with 1 evictable");
        assert!(error.contains("could allocate only 0 of 2"), "got: {error}");
        assert_eq!(chain_hit_blocks(&allocator, &dead), 1);
        allocator.lock().unwrap().free(held);
    }

    /// Below the max (3/6) with the grow declined, 2 free blocks and one
    /// cached dead leaf: a 4-block prompt fails and takes nothing, so the
    /// leaf still hits; a 3-block prompt is covered and takes the leaf, as
    /// before. Mutations: put `self.num_blocks >= self.max_num_blocks &&`
    /// back in front of the `reserve` gate -> red (the error says reserved
    /// 3, hit 0); count only free blocks in the gate -> red (the 3-block
    /// prompt fails).
    #[cfg(target_os = "macos")]
    #[test]
    fn below_max_refused_reserve_takes_nothing_after_the_grow() {
        let dead: Vec<u32> = (50..58).collect();
        for (blocks, fits) in [(4u32, false), (3, true)] {
            let cfg = mlx_paged_attn::PagedAttentionConfig {
                block_size: 8,
                num_kv_heads: 1,
                head_size: 64,
                num_layers: 2,
                gpu_memory_mb: 256,
                max_seq_len: Some(128),
                max_batch_size: Some(2),
            };
            let pool = match mlx_paged_attn::LayerKVPool::new(
                cfg,
                3,
                6,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            ) {
                Ok(pool) => Arc::new(pool),
                Err(error) => {
                    eprintln!(
                        "skipping below_max_refused_reserve_takes_nothing_after_the_grow: {error}"
                    );
                    return;
                }
            };
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(3, 6, 8)));
            let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), pool, 8).unwrap();
            adapter.set_grow_headroom_probe_override(Some(Arc::new(
                |_: u32| -> Result<u32, String> { Ok(0) },
            )));
            cache_dead_chain(&allocator, &dead);
            assert_eq!(allocator.lock().unwrap().num_free_blocks(), 2);

            adapter.begin_request(1).unwrap();
            let result = adapter.allocate_suffix_blocks_for(1, blocks * 8);
            if fits {
                assert_eq!(result, Ok(3));
                assert_eq!(chain_hit_blocks(&allocator, &dead), 0);
            } else {
                let error = result.expect_err("4 blocks against 2 free and 1 evictable");
                assert!(error.contains("reserved 0 before rollback"), "got: {error}");
                assert_eq!(chain_hit_blocks(&allocator, &dead), 1);
                assert_eq!(allocator.lock().unwrap().num_free_blocks(), 2);
            }
        }
    }

    /// A table kept past its turn is freed at its turn-end stamp, so it is
    /// older than a request that ended after it. Mutation: `release_request`
    /// frees with plain `free` → red (seq 2's block is taken).
    #[test]
    fn kept_table_release_keeps_its_turn_end_stamp() {
        let allocator = new_allocator(2, 4);
        let Some(pool) = maybe_test_pool(2, 4) else {
            eprintln!("skipping kept_table_release_keeps_its_turn_end_stamp: Metal unavailable");
            return;
        };
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), pool, 4).unwrap();
        let first = [1, 2, 3, 4];
        adapter
            .prepare_turn(1, &first, first.len() as u32, true, &[], 0, false)
            .unwrap();
        adapter.record_tokens(&first).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();
        assert!(adapter.turn_end_stamp(1).is_some());
        let first_id = adapter.block_table_for(1).unwrap().block_ids()[0];

        let second = [20, 21, 22, 23];
        adapter
            .prepare_turn(2, &second, second.len() as u32, true, &[], 0, false)
            .unwrap();
        adapter.record_tokens(&second).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        adapter.release_request().unwrap();

        adapter.release_request_for(1).unwrap();
        assert_eq!(adapter.turn_end_stamp(1), None);

        adapter.begin_request(3).unwrap();
        adapter.allocate_suffix_blocks_for(3, 4).unwrap();
        assert_eq!(adapter.block_table_for(3).unwrap().block_ids()[0], first_id);
        assert_eq!(chain_hit_blocks(&allocator, &second), 1);
    }

    /// Telemetry reports a marked chain as reclaimable but not evictable.
    /// Mutation: `reclaimable_blocks: num_evictable_blocks()` in
    /// `block_telemetry` → red (0).
    #[test]
    fn telemetry_counts_marked_chains_as_reclaimable_only() {
        let allocator = new_allocator(3, 4);
        let Some(adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping telemetry_counts_marked_chains_as_reclaimable_only: Metal unavailable"
            );
            return;
        };
        let tokens: Vec<u32> = (0..8).collect();
        cache_dead_chain(&allocator, &tokens);
        let hashes = mlx_paged_attn::chain_hashes(&tokens, 4, &[], 0);
        allocator.lock().unwrap().set_state_marks([hashes[1]]);

        let telemetry = adapter.block_telemetry().unwrap();
        assert_eq!(telemetry.reclaimable_blocks, 2);
        assert_eq!(telemetry.evictable_blocks, 0);
        assert_eq!(telemetry.free_blocks, 1);
    }

    /// A 4-block adapter at its max whose sequence 9 holds `held` blocks.
    fn adapter_with_held_blocks(held: u32) -> Option<PagedKVCacheAdapter> {
        let mut adapter = maybe_adapter(new_allocator(4, 4), 4)?;
        adapter.begin_request(9).unwrap();
        adapter.allocate_suffix_blocks_for(9, held * 4).unwrap();
        Some(adapter)
    }

    /// A passing reservation clears only its own sequence's refusal.
    /// Mutation: clear every refusal at the top of `allocate_suffix_blocks`
    /// and `ensure_blocks_for_total_tokens` → red (`None`).
    #[test]
    fn a_retried_reservation_clears_only_its_own_refusal() {
        let Some(mut adapter) = adapter_with_held_blocks(3) else {
            eprintln!(
                "skipping a_retried_reservation_clears_only_its_own_refusal: Metal unavailable"
            );
            return;
        };
        adapter.begin_request(1).unwrap();
        assert!(adapter.allocate_suffix_blocks_for(1, 8).is_err());
        assert_eq!(adapter.refusal_of(1), Some(2));
        adapter.begin_request(2).unwrap();
        assert!(adapter.reserve_rows_for(2, 8).is_err());
        adapter.reserve_rows_for(2, 4).unwrap();
        assert_eq!(adapter.take_refusal(), Some(2));
        assert_eq!(adapter.take_refusal(), None);
    }

    /// A released sequence leaves no refusal, a failed prepare's sequence
    /// (no table left) included.
    /// Mutation: drop `clear_refusal` from `release_request` → red (seq 3);
    /// move it after the early return in `release_request_for` → red (seq 4).
    #[test]
    fn a_released_sequence_leaves_no_refusal() {
        let Some(mut adapter) = adapter_with_held_blocks(3) else {
            eprintln!("skipping a_released_sequence_leaves_no_refusal: Metal unavailable");
            return;
        };
        adapter.begin_request(3).unwrap();
        assert!(adapter.allocate_suffix_blocks(8).is_err());
        assert_eq!(adapter.refusal_of(3), Some(2));
        adapter.release_request().unwrap();
        assert_eq!(adapter.take_refusal(), None);

        let prompt: Vec<u32> = (100..108).collect();
        assert!(
            adapter
                .prepare_turn(4, &prompt, prompt.len() as u32, true, &[], 0, false)
                .is_err()
        );
        assert!(adapter.block_table_for(4).is_none());
        assert_eq!(adapter.refusal_of(4), Some(2));
        adapter.release_request_for(4).unwrap();
        assert_eq!(adapter.take_refusal(), None);
    }

    /// A failed prepare keeps its refusal across its own release, plus the
    /// hit blocks that release hands back (the retry hits them again).
    /// Mutations: drop the record after the release in `prepare_turn_inner`
    /// → red (`None`); drop `back` → red (`Some(3)`).
    #[test]
    fn a_failed_prepare_keeps_its_refusal() {
        let allocator = new_allocator(6, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping a_failed_prepare_keeps_its_refusal: Metal unavailable");
            return;
        };
        let chain: Vec<u32> = (0..8).collect();
        cache_dead_chain(&allocator, &chain);
        adapter.begin_request(9).unwrap();
        adapter.allocate_suffix_blocks_for(9, 16).unwrap();
        let block_telemetry = adapter.block_telemetry().unwrap();
        assert_eq!(
            (
                block_telemetry.free_blocks,
                block_telemetry.evictable_blocks
            ),
            (0, 2)
        );
        let prompt: Vec<u32> = chain.iter().copied().chain(50..62).collect();
        assert!(
            adapter
                .prepare_turn(1, &prompt, prompt.len() as u32, true, &[], 0, false)
                .is_err()
        );
        assert_eq!(adapter.take_refusal(), Some(5));
    }

    /// A growth probes the memory plan's ceiling once the load sets it, and
    /// the automatic hard budget before.
    /// Mutation: return the automatic budget whatever `memory_ceiling` holds
    /// in `grow_probe_budget` → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn grow_probe_uses_the_plan_ceiling() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                eprintln!("skipping grow_probe_uses_the_plan_ceiling: {error}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        assert_eq!(
            adapter.grow_probe_budget(),
            mlx_core::engine::memory_plan::test_hooks::automatic_hard_budget()
        );
        adapter.set_memory_ceiling(12_345_678);
        assert_eq!(adapter.grow_probe_budget(), Ok(12_345_678));
    }

    #[test]
    fn prepare_failure_and_divergence_release_only_the_selected_request() {
        let Some(mut adapter) = maybe_adapter(new_allocator(16, 4), 4) else {
            eprintln!(
                "skipping prepare_failure_and_divergence_release_only_the_selected_request: Metal unavailable"
            );
            return;
        };
        let a = [1, 2, 3, 4, 5];
        adapter
            .prepare_turn(1, &a, a.len() as u32, true, &[], 0, false)
            .unwrap();
        adapter.record_tokens(&a).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let b = [20, 21, 22, 23];
        adapter
            .prepare_turn(2, &b, b.len() as u32, true, &[], 0, false)
            .unwrap();
        adapter.record_tokens(&b).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();
        let b_ids = adapter.block_table().unwrap().block_ids();

        let diverged = [100, 101, 102, 103];
        adapter
            .prepare_turn(1, &diverged, diverged.len() as u32, true, &[], 0, false)
            .unwrap();
        assert_eq!(adapter.request_count(), 2);
        assert_eq!(adapter.current_token_count_for(2), Some(b.len() as u32));
        assert_eq!(adapter.block_table_for(2).unwrap().block_ids(), b_ids);
        assert_eq!(adapter.current_token_count_for(1), Some(0));
    }

    #[test]
    fn release_all_requests_returns_every_uncached_block() {
        let allocator = new_allocator(8, 4);
        let initial_free = allocator.lock().unwrap().num_free_blocks();
        let Some(pool) = maybe_test_pool(8, 4) else {
            eprintln!(
                "skipping release_all_requests_returns_every_uncached_block: Metal unavailable"
            );
            return;
        };
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), pool, 4).unwrap();
        for seq_id in [1, 2] {
            adapter.begin_request(seq_id).unwrap();
            adapter.allocate_suffix_blocks_for(seq_id, 4).unwrap();
            adapter.record_token_for(seq_id, seq_id).unwrap();
        }
        assert_eq!(adapter.release_all_requests().unwrap(), 2);
        assert_eq!(adapter.request_count(), 0);
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), initial_free);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn batched_native_write_checks_each_request_cursor() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping batched_native_write_checks_each_request_cursor: Metal unavailable"
            );
            return;
        };
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 8).unwrap();
        adapter
            .record_tokens(&[10, 11, 12, 13, 14, 15, 16, 17])
            .unwrap();

        let keys = MxArray::zeros(&[2, 1, 32], Some(DType::Float16)).unwrap();
        let values = MxArray::zeros(&[2, 1, 32], Some(DType::Float16)).unwrap();
        let error = adapter
            .update_keys_values_native_batched(0, &keys, &values, &[(1, 3), (2, 6)])
            .expect_err("B's expected suffix starts at 7, not 6");
        assert!(
            error.contains("sequence 2 position 6") && error.contains("expected 7"),
            "got: {error}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "release metadata microbenchmark; run without other workloads"]
    fn benchmark_packed_metadata_reuse() {
        use std::hint::black_box;
        let Some(mut adapter) = maybe_adapter(new_allocator(1100, 16), 16) else {
            return;
        };
        let mut rows = Vec::new();
        for seq in 1..=4 {
            adapter.begin_request(seq).unwrap();
            adapter.allocate_suffix_blocks_for(seq, 4096).unwrap();
            adapter.record_tokens(&vec![1; 4096]).unwrap();
            rows.push(PagedRaggedRow {
                seq_id: seq,
                first_logical_position: 4095,
                query_len: 1,
            });
        }
        adapter.ragged_attention_inputs(&rows).unwrap();
        for rebuild in [true, false, false, true] {
            let started = Instant::now();
            for _ in 0..1000 {
                if rebuild {
                    adapter.meta_mut_for_test().ragged_inputs_cache = None;
                }
                black_box(adapter.ragged_attention_inputs(&rows).unwrap());
            }
            println!(
                "packed_metadata rows=4 context=4096 queries=1 rebuild={rebuild} us_per_call={:.3}",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn uniform_metadata_reuses_the_write_wave_and_keeps_shared_read_slots_safe() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            return;
        };
        for seq in [1, 2] {
            adapter.begin_request(seq).unwrap();
            adapter.allocate_suffix_blocks_for(seq, 4).unwrap();
            adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        }
        let (tables, lens, _) = adapter.decode_attention_inputs_batched(&[1, 2]).unwrap();
        let values = MxArray::zeros(&[2, 1, 32], Some(DType::Float16)).unwrap();
        adapter
            .update_keys_values_native_batched(0, &values, &values, &[(1, 3), (2, 3)])
            .unwrap();
        let slots = adapter
            .meta_for_test()
            .ragged_inputs_cache
            .as_ref()
            .unwrap()
            .slot_mapping
            .clone();
        adapter.activate_request(1).unwrap();
        let (again, lens_again, _) = adapter.decode_attention_inputs_batched(&[1, 2]).unwrap();
        assert_eq!(tables.as_raw_ptr(), again.as_raw_ptr());
        assert_eq!(lens.as_raw_ptr(), lens_again.as_raw_ptr());
        assert_eq!(
            slots.as_raw_ptr(),
            adapter
                .meta_for_test()
                .ragged_inputs_cache
                .as_ref()
                .unwrap()
                .slot_mapping
                .as_raw_ptr()
        );
        adapter.eval_pending_pool_writes().unwrap();

        // Prefix reads may share a physical slot, but a write wave must not.
        let shared = adapter.block_table_for(1).unwrap().blocks()[0].clone();
        shared.incref();
        adapter.activate_request(2).unwrap();
        let old = adapter.block_table().unwrap().blocks()[0].clone();
        adapter
            .block_table_mut_for_test()
            .unwrap()
            .replace_block(0, shared);
        allocator.lock().unwrap().free(old);
        let (shared_tables, _, _) = adapter.decode_attention_inputs_batched(&[1, 2]).unwrap();
        assert_eq!(
            shared_tables.item_at_int32(0).unwrap(),
            shared_tables.item_at_int32(1).unwrap()
        );
        let error = adapter
            .update_keys_values_native_batched(0, &values, &values, &[(1, 3), (2, 3)])
            .unwrap_err();
        assert!(error.contains("aliases physical slot"), "{error}");
        assert!(adapter.decode_attention_inputs_batched(&[1, 1]).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ragged_metadata_reuses_arrays_and_rejects_stale_owner_layouts() {
        let allocator = new_allocator(16, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            return;
        };
        for seq in [1, 2] {
            adapter.begin_request(seq).unwrap();
            adapter.allocate_suffix_blocks_for(seq, 8).unwrap();
            adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        }
        let mut rows = [
            PagedRaggedRow {
                seq_id: 1,
                first_logical_position: 7,
                query_len: 1,
            },
            PagedRaggedRow {
                seq_id: 2,
                first_logical_position: 7,
                query_len: 1,
            },
        ];
        let (tables, lens, cumulative, _, _) = adapter.ragged_attention_inputs(&rows).unwrap();
        let slots = adapter
            .meta_for_test()
            .ragged_inputs_cache
            .as_ref()
            .unwrap()
            .slot_mapping
            .clone();
        adapter.activate_request(1).unwrap();
        let (again, lens_again, cumulative_again, _, _) =
            adapter.ragged_attention_inputs(&rows).unwrap();
        assert_eq!(tables.as_raw_ptr(), again.as_raw_ptr());
        assert_eq!(lens.as_raw_ptr(), lens_again.as_raw_ptr());
        assert_eq!(cumulative.as_raw_ptr(), cumulative_again.as_raw_ptr());
        assert_eq!(
            slots.as_raw_ptr(),
            adapter
                .meta_for_test()
                .ragged_inputs_cache
                .as_ref()
                .unwrap()
                .slot_mapping
                .as_raw_ptr()
        );

        // A changed physical table at the same frontier must rebuild addresses.
        let replacement = allocator.lock().unwrap().allocate().unwrap();
        let replacement_id = replacement.block_id;
        let old = adapter.block_table().unwrap().blocks()[1].clone();
        adapter
            .block_table_mut_for_test()
            .unwrap()
            .replace_block(1, replacement);
        allocator.lock().unwrap().free(old);
        let (replaced, _, _, _, _) = adapter.ragged_attention_inputs(&rows).unwrap();
        assert_ne!(tables.as_raw_ptr(), replaced.as_raw_ptr());
        assert_eq!(replaced.item_at_int32(1).unwrap(), replacement_id as i32);
        assert_eq!(
            adapter
                .meta_for_test()
                .ragged_inputs_cache
                .as_ref()
                .unwrap()
                .slot_mapping
                .item_at_int32(0)
                .unwrap(),
            (replacement_id * 4 + 3) as i32
        );

        // Cursor rollback is also a new immutable wave; old graph metadata
        // retains its original lengths while a rejected suffix is retracted.
        adapter.activate_request(2).unwrap();
        adapter.rollback_last_tokens(1).unwrap();
        assert!(adapter.ragged_attention_inputs(&rows).is_err());
        rows[1].first_logical_position = 6;
        let (_, rolled, _, _, _) = adapter.ragged_attention_inputs(&rows).unwrap();
        assert_eq!(rolled.to_int32().unwrap().as_ref(), &[8, 7]);
        assert_eq!(lens.to_int32().unwrap().as_ref(), &[8, 8]);

        // A recycled sequence can repeat both the old revision and frontier.
        let previous_identity = adapter.block_table_for(2).unwrap().metadata_identity();
        adapter.release_request_for(2).unwrap();
        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 8).unwrap();
        adapter.record_tokens(&[9, 9, 9, 9, 9, 9, 9]).unwrap();
        assert_ne!(
            previous_identity,
            adapter.block_table_for(2).unwrap().metadata_identity()
        );
        let (_, recycled, _, _, _) = adapter.ragged_attention_inputs(&rows).unwrap();
        assert_ne!(rolled.as_raw_ptr(), recycled.as_raw_ptr());
        let mut reverse = rows;
        reverse.reverse();
        let (_, reverse_lens, reverse_cu, _, _) =
            adapter.ragged_attention_inputs(&reverse).unwrap();
        assert_eq!(reverse_lens.to_int32().unwrap().as_ref(), &[7, 8]);
        assert_eq!(reverse_cu.to_int32().unwrap().as_ref(), &[0, 1, 2]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ragged_metadata_and_native_write_preserve_real_query_boundaries() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping ragged_metadata_and_native_write_preserve_real_query_boundaries: Metal unavailable"
            );
            return;
        };
        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 8).unwrap();
        adapter
            .record_tokens(&[10, 11, 12, 13, 14, 15, 16, 17])
            .unwrap();
        let rows = [
            PagedRaggedRow {
                seq_id: 1,
                first_logical_position: 2,
                query_len: 2,
            },
            PagedRaggedRow {
                seq_id: 2,
                first_logical_position: 5,
                query_len: 3,
            },
        ];
        let (_, lens, cu_seqlens_q, max_context, total_queries) =
            adapter.ragged_attention_inputs(&rows).unwrap();
        assert_eq!(lens.to_int32().unwrap().as_ref(), &[4, 8]);
        assert_eq!(cu_seqlens_q.to_int32().unwrap().as_ref(), &[0, 2, 5]);
        assert_eq!(max_context, 8);
        assert_eq!(total_queries, 5);

        let keys = MxArray::zeros(&[5, 1, 32], Some(DType::Float16)).unwrap();
        let values = MxArray::zeros(&[5, 1, 32], Some(DType::Float16)).unwrap();
        let mut wrong = rows;
        wrong[1].first_logical_position = 4;
        let error = adapter
            .update_keys_values_native_ragged(0, &keys, &values, &wrong)
            .expect_err("B's three-token suffix begins at 5");
        assert!(
            error.contains("sequence 2 position 4") && error.contains("expected 5"),
            "got: {error}"
        );
        adapter
            .update_keys_values_native_ragged(0, &keys, &values, &rows)
            .expect("real ragged slot mapping must write once");
    }

    #[test]
    fn prefix_lookup_once_latch_is_scoped_per_request() {
        let Some(mut adapter) = maybe_adapter(new_allocator(16, 4), 4) else {
            eprintln!("skipping prefix_lookup_once_latch_is_scoped_per_request: Metal unavailable");
            return;
        };
        let prompt = [1, 2, 3, 4];

        adapter.begin_request(11).unwrap();
        adapter.find_cached_prefix(&prompt, &[], 0, false).unwrap();
        adapter.begin_request(22).unwrap();
        adapter.find_cached_prefix(&prompt, &[], 0, false).unwrap();

        adapter.activate_request(11).unwrap();
        assert!(
            adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .unwrap_err()
                .contains("already called"),
            "A's at-most-once latch must survive a switch through B"
        );
        adapter.activate_request(22).unwrap();
        assert!(
            adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .unwrap_err()
                .contains("already called"),
            "B must own an independent at-most-once latch"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_cache_is_scoped_by_request_and_physical_revision() {
        let Some(mut adapter) = maybe_adapter(new_allocator(16, 4), 4) else {
            eprintln!(
                "skipping decode_metadata_cache_is_scoped_by_request_and_physical_revision: Metal unavailable"
            );
            return;
        };

        adapter.begin_request(1).unwrap();
        adapter.allocate_suffix_blocks_for(1, 4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter.decode_attention_inputs().unwrap();
        let a_ids = adapter.block_table().unwrap().block_ids();
        let a_revision = adapter.block_table().unwrap().physical_revision();
        assert_eq!(
            adapter
                .meta_for_test()
                .request
                .decode_attention_inputs_cache
                .as_ref()
                .unwrap()
                .token_count,
            4
        );

        adapter.begin_request(2).unwrap();
        adapter.allocate_suffix_blocks_for(2, 8).unwrap();
        adapter
            .record_tokens(&[10, 11, 12, 13, 14, 15, 16, 17])
            .unwrap();
        adapter.decode_attention_inputs().unwrap();
        let b_ids = adapter.block_table().unwrap().block_ids();
        assert_ne!(a_ids, b_ids);
        adapter.record_token_for(2, 18).unwrap();
        adapter.decode_attention_inputs().unwrap();
        assert_eq!(
            adapter
                .meta_for_test()
                .request
                .decode_attention_inputs_cache
                .as_ref()
                .unwrap()
                .token_count,
            9
        );
        let b_ids_after_append = adapter.block_table().unwrap().block_ids();
        let (tables, lens, max_context) = adapter.decode_attention_inputs_batched(&[1, 2]).unwrap();
        assert_eq!(tables.shape().unwrap().as_ref(), &[2, 3]);
        assert_eq!(lens.to_int32().unwrap().as_ref(), &[4, 9]);
        assert_eq!(max_context, 9);
        let table_values = tables.to_int32().unwrap();
        assert_eq!(
            table_values.as_ref(),
            &[
                a_ids[0] as i32,
                0,
                0,
                b_ids_after_append[0] as i32,
                b_ids_after_append[1] as i32,
                b_ids_after_append[2] as i32,
            ],
            "A's shorter table must be padded, never replaced by B's physical ids"
        );

        // Query A after B appended across another physical block boundary.
        // A must recover its own row and its own cached metadata, not reuse B's
        // newer token cursor or materialized block table.
        adapter.activate_request(1).unwrap();
        let (_, _, a_block_count) = adapter.decode_attention_inputs().unwrap();
        let a_cache = adapter
            .meta_for_test()
            .request
            .decode_attention_inputs_cache
            .as_ref()
            .unwrap();
        assert_eq!(a_cache.token_count, 4);
        assert_eq!(a_cache.physical_revision, a_revision);
        assert_eq!(a_cache.block_count, a_block_count);
        assert_eq!(adapter.block_table().unwrap().block_ids(), a_ids);
    }

    /// Calling `register_full_blocks_for_reuse` twice on the same request
    /// must NOT double-incref. With the BlockAllocator-owned cache
    /// reference, even a duplicate call wouldn't permanently elevate
    /// ref_count (same-(block, hash) re-register is a refresh that
    /// stamps nothing and does not incref), but the adapter's idempotency
    /// guard still prevents the re-locking work.
    #[test]
    fn test_register_full_blocks_for_reuse_idempotent_repeat() {
        let allocator = new_allocator(8, 4);
        let initial_free = allocator.lock().unwrap().num_free_blocks();
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_register_full_blocks_for_reuse_idempotent_repeat: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();

        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2, "two full blocks of size 4 = 8 tokens");

        // After the first registration each freshly-allocated block has
        // ref_count == 2: alloc(1) + cache's logical ref taken by
        // BlockAllocator::register_prefix(1).
        let block_table = adapter.block_table().unwrap();
        let first_blocks: Vec<_> = block_table.blocks().to_vec();
        for b in &first_blocks {
            assert_eq!(
                b.get_ref_count(),
                2,
                "first register: 1 (alloc) + 1 (cache's ref)"
            );
        }

        // Second call must be a no-op: returns 0 and does NOT incref again.
        let registered_again = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered_again, 0, "second register must be a no-op");
        for b in &first_blocks {
            assert_eq!(
                b.get_ref_count(),
                2,
                "second register must NOT bump ref_count"
            );
        }

        // Release the request. Each block decrefs from 2 → 1; they remain
        // pinned in the prefix cache (NOT returned to the free pool) so a
        // future `find_cached_prefix` can hit them.
        let freed = adapter.release_request().unwrap();
        assert_eq!(freed, 2);
        for b in &first_blocks {
            assert_eq!(
                b.get_ref_count(),
                1,
                "after release: ref_count must be exactly 1 (prefix-cache \
                 reference). >1 indicates a leaked reference."
            );
        }
        // The prefix-cache holds 2 blocks → free pool is short by 2.
        assert_eq!(
            allocator.lock().unwrap().num_free_blocks(),
            initial_free - 2,
            "2 blocks pinned in prefix cache; the rest must be free"
        );

        // A fresh adapter on the same allocator must still be able to
        // recover the prefix via `find_cached_prefix`.
        let mut adapter2 = maybe_adapter(allocator, 4).expect("first pool succeeded; second must");
        adapter2.reset_for_new_request(1).unwrap();
        let res = adapter2
            .find_cached_prefix(&[1, 2, 3, 4, 5, 6, 7, 8], &[], 0, false)
            .unwrap();
        assert_eq!(res.cached_token_count, 8);
        assert_eq!(res.blocks.len(), 2);
    }

    /// A prefill's committed blocks register while the request runs (Splash
    /// `Cache::publishCommittedBlocks`): once each, a second pass adds no
    /// cache reference, and the finalize then registers the whole request
    /// as it would alone.
    /// Mutation RB1 (the op sets the registration latch) → red (the
    /// finalize registers nothing new).
    #[test]
    fn committed_blocks_register_once() {
        const BS: u32 = 16;
        let tokens: Vec<u32> = (0..80u32).map(|i| i * 3 + 1).collect();
        let keys = vec![Vec::new(); 5];
        let run = |committed: bool| -> Option<Vec<u32>> {
            let allocator = new_allocator(8, BS);
            let mut adapter = maybe_adapter(Arc::clone(&allocator), BS)?;
            adapter.reset_for_new_request(0).unwrap();
            adapter.allocate_suffix_blocks(80).unwrap();
            adapter.record_tokens(&tokens).unwrap();
            let refs = |adapter: &PagedKVCacheAdapter| -> Vec<u32> {
                adapter
                    .block_table()
                    .unwrap()
                    .blocks()
                    .iter()
                    .map(|block| block.get_ref_count())
                    .collect()
            };
            if committed {
                adapter.register_committed_blocks(48, &keys, 0).unwrap();
                assert_eq!(refs(&adapter), vec![2, 2, 2, 1, 1], "three insertions");
                adapter.register_committed_blocks(52, &keys, 0).unwrap();
                assert_eq!(refs(&adapter), vec![2, 2, 2, 1, 1], "none again");
            }
            adapter
                .register_full_blocks_for_reuse_per_block(&keys, 0)
                .unwrap();
            Some(refs(&adapter))
        };
        let Some(alone) = run(false) else {
            eprintln!("skipping committed_blocks_register_once: Metal unavailable");
            return;
        };
        assert_eq!(alone, vec![2; 5]);
        assert_eq!(run(true).unwrap(), alone);
    }

    /// `release_request` must reset the `already_registered` flag so a
    /// later reset → register cycle on the same adapter actually does the
    /// work (rather than seeing a stale `true` and short-circuiting).
    #[test]
    fn test_release_request_resets_already_registered() {
        let allocator = new_allocator(16, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_release_request_resets_already_registered: Metal unavailable");
            return;
        };

        // First request: register, then explicit release.
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2);
        adapter.release_request().unwrap();

        // Second request: register must do work again (different tokens
        // so the prefix-cache hit doesn't skew `cached_token_count`).
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter
            .record_tokens(&[100, 101, 102, 103, 104, 105, 106, 107])
            .unwrap();
        let registered_again = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(
            registered_again, 2,
            "release_request must reset already_registered so the next \
             register actually runs"
        );
        adapter.release_request().unwrap();
    }

    /// `reset_for_new_request` must reset the `already_registered` flag.
    /// This test exercises the auto-release path inside
    /// `reset_for_new_request` (no explicit release between requests).
    #[test]
    fn test_reset_for_new_request_resets_already_registered() {
        let allocator = new_allocator(16, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_reset_for_new_request_resets_already_registered: Metal unavailable"
            );
            return;
        };

        // First request: register, then jump straight to a new reset
        // (auto-release path).
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 2);

        // Reset without explicit release — the prior request is auto-released
        // by reset_for_new_request, and the flag must come back to false.
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter
            .record_tokens(&[200, 201, 202, 203, 204, 205, 206, 207])
            .unwrap();
        let registered_again = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(
            registered_again, 2,
            "reset_for_new_request must reset already_registered so the \
             next register actually runs"
        );
    }

    /// Regression test for the allocation-pressure / cache-eviction gap:
    /// the adapter must keep making progress when the pool fills up
    /// purely with cache-pinned blocks. With a tiny allocator (2 blocks)
    /// and a large prefix cache, two register-and-release cycles leave
    /// every block pinned by the cache. The next request must succeed
    /// by taking the oldest dead leaf.
    #[test]
    fn test_adapter_can_progress_when_pool_exhausted_by_cache() {
        let allocator = new_allocator(2, 4);
        // Default cache cap is large; both prior cycles' blocks survive.
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_adapter_can_progress_when_pool_exhausted_by_cache: \
                 Metal unavailable"
            );
            return;
        };

        // Cycle 1: register + release for prompt P1. First block held by
        // cache.
        let p1: [u32; 4] = [1, 2, 3, 4];
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(p1.len() as u32).unwrap();
        let p1_block_id = adapter.block_table().unwrap().blocks()[0].block_id;
        adapter.record_tokens(&p1).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        adapter.release_request().unwrap();

        // Cycle 2: register + release for prompt P2. Second block held
        // by cache. Pool now empty.
        let p2: [u32; 4] = [10, 20, 30, 40];
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(p2.len() as u32).unwrap();
        let p2_block_id = adapter.block_table().unwrap().blocks()[0].block_id;
        adapter.record_tokens(&p2).unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        adapter.release_request().unwrap();

        assert_eq!(
            allocator.lock().unwrap().num_free_blocks(),
            0,
            "after two cycles both blocks are cache-pinned"
        );
        assert_ne!(p1_block_id, p2_block_id);

        // Cycle 3: a third unique prompt P3. find_cached_prefix misses
        // (P3 hash is not in the cache). allocate_suffix_blocks must
        // succeed by taking the oldest dead leaf (P1's).
        let p3: [u32; 4] = [100, 200, 300, 400];
        adapter.reset_for_new_request(2).unwrap();
        let cached = adapter.find_cached_prefix(&p3, &[], 0, false).unwrap();
        assert_eq!(cached.cached_token_count, 0, "P3 must miss");

        let n_alloc = adapter
            .allocate_suffix_blocks(p3.len() as u32)
            .expect("allocate must succeed by taking the oldest dead leaf");
        assert_eq!(n_alloc, 1, "single 4-token prompt = 1 block");

        // The newly-issued block should be P1's recycled id (P1's leaf
        // carries the oldest stamp).
        let new_block_id = adapter.block_table().unwrap().blocks()[0].block_id;
        assert_eq!(
            new_block_id, p1_block_id,
            "taken block must be P1's (oldest dead leaf)"
        );

        // P2's prefix entry must still resolve — eviction targeted P1
        // alone.
        adapter.record_tokens(&p3).unwrap();
        adapter.release_request().unwrap();

        // Confirm: a fresh adapter looking up P2 still hits.
        let mut adapter2 =
            maybe_adapter(Arc::clone(&allocator), 4).expect("first pool succeeded; second must");
        adapter2.reset_for_new_request(99).unwrap();
        let p2_lookup = adapter2.find_cached_prefix(&p2, &[], 0, false).unwrap();
        assert_eq!(
            p2_lookup.cached_token_count, 4,
            "P2's cache entry must survive eviction of P1"
        );

        // And P1's hash is gone.
        adapter2.release_request().unwrap();
        let mut adapter3 = maybe_adapter(allocator, 4).expect("first pool succeeded; third must");
        adapter3.reset_for_new_request(100).unwrap();
        let p1_lookup = adapter3.find_cached_prefix(&p1, &[], 0, false).unwrap();
        assert_eq!(
            p1_lookup.cached_token_count, 0,
            "P1 was evicted to satisfy allocation; lookup must miss"
        );
    }

    /// `find_cached_prefix` must seed `request_tokens` with the cached
    /// prefix tokens automatically. After a hit, the caller can call
    /// `record_tokens` for ONLY the suffix tokens — the adapter's
    /// internal book-keeping replays the prefix, so
    /// `request_tokens.len() == block_table.num_tokens()` stays an
    /// invariant the adapter maintains rather than a contract the caller
    /// has to remember. Prevents `register_full_blocks_for_reuse` from
    /// publishing a cache entry whose hashed token slice doesn't match
    /// the actual KV contents.
    #[test]
    fn test_find_cached_prefix_seeds_request_tokens() {
        let allocator = new_allocator(16, 4);
        // Pre-populate cache with 2 blocks (8 tokens).
        let prefix_tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &prefix_tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_find_cached_prefix_seeds_request_tokens: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        // 12-token prompt: 8-token cached prefix + 4-token new suffix.
        let mut full_prompt = prefix_tokens.clone();
        full_prompt.extend_from_slice(&[100, 101, 102, 103]);

        let res = adapter
            .find_cached_prefix(&full_prompt, &[], 0, false)
            .unwrap();
        assert_eq!(res.cached_token_count, 8, "two-block prefix hit");
        assert_eq!(res.blocks.len(), 2);

        // Adapter must have seeded `request_tokens` with the 8 cached
        // tokens, and `block_table.num_tokens` must agree.
        assert_eq!(
            adapter.current_token_count(),
            8,
            "find_cached_prefix must seed request_tokens with the cached prefix"
        );
        assert_eq!(
            adapter.block_table().unwrap().num_tokens(),
            8,
            "block_table.num_tokens must agree with seeded request_tokens"
        );

        // Allocate the suffix block and record ONLY the suffix tokens —
        // the caller does NOT need to know to replay the prefix.
        adapter.allocate_suffix_blocks(12).unwrap();
        adapter.record_tokens(&[100, 101, 102, 103]).unwrap();
        assert_eq!(adapter.current_token_count(), 12);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 12);

        // Register succeeds: invariant `request_tokens.len() ==
        // block_table.num_tokens()` holds (12 == 12). Three full blocks
        // (12 tokens / block_size 4) are eligible.
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(
            registered, 3,
            "12 tokens / block_size 4 = 3 full blocks eligible for registration"
        );
    }

    /// `find_cached_prefix` must reject a second call on the same request.
    /// The first call appends matched prefix blocks to `block_table`; a
    /// second call would re-append the same blocks (producing
    /// `[cached..., cached...]`) and double-incref each block via
    /// `BlockAllocator::lookup_prefix`. The duplicated entries break the
    /// slot-mapping math in `update_keys_values` (`logical_pos /
    /// block_size`), silently routing later suffix writes into the
    /// duplicate prefix block. The guard must fire BEFORE the allocator
    /// lookup so a rejected call leaves no side-effects.
    #[test]
    fn test_find_cached_prefix_rejects_double_call() {
        let allocator = new_allocator(8, 4);
        let tokens: Vec<u32> = (0..8).collect();
        seed_prefix_cache(&allocator, &tokens, 4, &[]);

        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_find_cached_prefix_rejects_double_call: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        // First call: cache hit, populates block_table with 2 blocks.
        let first = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(first.cached_token_count, 8);
        assert_eq!(first.blocks.len(), 2);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 2);
        // Each block: 1 (prefix-cache ref) + 1 (this request's lookup) = 2.
        for b in &first.blocks {
            assert_eq!(b.get_ref_count(), 2, "first lookup must incref to 2");
        }

        // Second call: must reject without touching state.
        let res = adapter.find_cached_prefix(&tokens, &[], 0, false);
        assert!(res.is_err(), "second call must error");
        let msg = res.unwrap_err();
        assert!(
            msg.contains("already called"),
            "error must explain double-call: {msg}"
        );

        // Side-effects: rejection must NOT have appended duplicate blocks
        // or double-increfed the existing ones.
        assert_eq!(
            adapter.block_table().unwrap().num_blocks(),
            2,
            "rejected call must not append duplicate blocks"
        );
        for b in &first.blocks {
            assert_eq!(b.get_ref_count(), 2, "rejected call must not double-incref");
        }

        // After release + reset, a fresh lookup is allowed again.
        adapter.release_request().unwrap();
        adapter.reset_for_new_request(1).unwrap();
        let again = adapter.find_cached_prefix(&tokens, &[], 0, false).unwrap();
        assert_eq!(
            again.cached_token_count, 8,
            "lookup must succeed after reset_for_new_request"
        );
    }

    /// Same re-entrancy guard must fire after a MISS too. A miss leaves the
    /// block_table empty (num_blocks == 0), so a guard keyed solely to
    /// num_blocks would accept a second lookup and could graft cached
    /// blocks (registered by another request between the two calls) into a
    /// request whose miss path already started.
    #[test]
    fn test_find_cached_prefix_rejects_double_call_after_miss() {
        let allocator = new_allocator(8, 4);
        // No seed → first call misses.

        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_find_cached_prefix_rejects_double_call_after_miss: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        let first = adapter
            .find_cached_prefix(&[1, 2, 3, 4], &[], 0, false)
            .unwrap();
        assert_eq!(first.cached_token_count, 0, "must miss");
        assert!(first.blocks.is_empty());
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 0);

        // Second call must reject even though block_table is still empty.
        let res = adapter.find_cached_prefix(&[1, 2, 3, 4], &[], 0, false);
        assert!(res.is_err(), "second call after miss must error");
        let msg = res.unwrap_err();
        assert!(
            msg.contains("already called"),
            "error must explain double-call after miss: {msg}"
        );
    }

    // ------------------------ update_keys_values ------------------------

    /// Build a 3-D zero-filled `MxArray` of bf16 with the requested
    /// num_tokens dimension. Helper for the error-path tests below.
    fn dummy_kv(num_tokens: i64, num_kv_heads: i64, head_size: i64) -> MxArray {
        dummy_kv_with_dtype(
            num_tokens,
            num_kv_heads,
            head_size,
            mlx_core::array::DType::BFloat16,
        )
    }

    fn dummy_kv_with_dtype(
        num_tokens: i64,
        num_kv_heads: i64,
        head_size: i64,
        dtype: mlx_core::array::DType,
    ) -> MxArray {
        MxArray::zeros(&[num_tokens, num_kv_heads, head_size], Some(dtype)).expect("zeros")
    }

    /// `update_keys_values` must reject calls before any request is
    /// active. Otherwise we would compute slot indices against a
    /// missing block_table and panic.
    #[test]
    fn test_update_keys_values_no_active_request() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_update_keys_values_no_active_request: Metal unavailable");
            return;
        };
        let k = dummy_kv(1, 1, 32);
        let v = dummy_kv(1, 1, 32);
        let res = adapter.update_keys_values_native(0, &k, &v, 0);
        assert!(res.is_err(), "expected error before reset_for_new_request");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("reset_for_new_request") || msg.contains("no active request"),
            "error must mention missing request, got: {msg}"
        );
    }

    /// Out-of-range `layer_idx` must return a descriptive error rather
    /// than triggering UB inside the kernel.
    #[test]
    fn test_update_keys_values_layer_out_of_bounds() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_update_keys_values_layer_out_of_bounds: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        let k = dummy_kv(4, 1, 32);
        let v = dummy_kv(4, 1, 32);
        // Pool was constructed with num_layers = 2; 99 is far out of range.
        let res = adapter.update_keys_values_native(99, &k, &v, 0);
        assert!(res.is_err(), "expected layer_idx OOB error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("layer_idx") || msg.contains("out of range"),
            "error must mention layer_idx, got: {msg}"
        );
    }

    /// Mismatched leading dim between `keys` and `values` must error.
    #[test]
    fn test_update_keys_values_shape_mismatch() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_update_keys_values_shape_mismatch: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        let k = dummy_kv(4, 1, 32);
        let v = dummy_kv(3, 1, 32); // wrong num_tokens
        let res = adapter.update_keys_values_native(0, &k, &v, 0);
        assert!(res.is_err(), "expected shape mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("disagree on num_tokens") || msg.contains("num_tokens"),
            "error must mention num_tokens mismatch, got: {msg}"
        );
    }

    /// `first_logical_position` must align with the recorded suffix.
    /// Otherwise the chunk would be written to the wrong slots.
    #[test]
    fn test_update_keys_values_misaligned_first_position() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping test_update_keys_values_misaligned_first_position: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[10, 11, 12, 13]).unwrap();
        let k = dummy_kv_with_dtype(4, 1, 32, mlx_core::array::DType::Float16);
        let v = dummy_kv_with_dtype(4, 1, 32, mlx_core::array::DType::Float16);
        // Correct value is current(4) - num_tokens(4) = 0. Pass 7 to force misalignment.
        let res = adapter.update_keys_values_native(0, &k, &v, 7);
        assert!(res.is_err(), "expected alignment error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("first_logical_position") || msg.contains("align"),
            "error must mention alignment, got: {msg}"
        );
    }

    /// Pure CPU correctness check on the slot-mapping encoding. The
    /// kernel reads `block_idx = slot / block_size` and
    /// `offset = slot % block_size`, so the entry at logical position
    /// `p` must equal `block_id_at(p / B) * B + (p % B)` where the
    /// `block_id_at` lookup goes through the request's block_table.
    /// Verifying this against an explicit table lets us catch any future
    /// drift in either the kernel or the encoding.
    #[test]
    fn test_update_keys_values_slot_mapping_encoding() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_update_keys_values_slot_mapping_encoding: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        // Allocate 3 blocks (12 slots) and record 12 tokens.
        adapter.allocate_suffix_blocks(12).unwrap();
        adapter
            .record_tokens(&(0u32..12).collect::<Vec<_>>())
            .unwrap();

        // Snapshot the actual block ids the allocator handed out.
        let block_ids: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(block_ids.len(), 3);

        let slots = adapter.build_slot_mapping(0, 12).expect("slot mapping");
        assert_eq!(slots.len(), 12);
        for p in 0..12u32 {
            let expected = block_ids[(p / 4) as usize] as i64 * 4 + (p % 4) as i64;
            assert_eq!(
                slots[p as usize],
                expected,
                "slot at position {p} must encode (block_id={}, offset={}) as block_id*B+offset",
                block_ids[(p / 4) as usize],
                p % 4
            );
        }
    }

    /// `build_slot_mapping` must reject positions beyond the allocated
    /// block table — the caller forgot to allocate enough suffix blocks.
    /// Catches the silently-overflow-into-junk-slot bug at the boundary.
    #[test]
    fn test_update_keys_values_slot_mapping_out_of_range() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping test_update_keys_values_slot_mapping_out_of_range: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        // Allocate ONE block (4 slots) and try to map 5 positions.
        adapter.allocate_suffix_blocks(4).unwrap();
        let res = adapter.build_slot_mapping(0, 5);
        assert!(res.is_err(), "expected out-of-range error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("no allocated block") || msg.contains("allocate more"),
            "error must hint at missing allocation, got: {msg}"
        );
    }

    /// CPU-only `PagedAttentionConfig` matching `maybe_test_pool` shape:
    /// `num_kv_heads = 1`, `head_size = 32`. No allocation, no Metal —
    /// safe to use in any environment. Used by the `validate_kv_input`
    /// rejection tests so they can run without `MetalState::get()`.
    fn validation_test_config() -> mlx_paged_attn::PagedAttentionConfig {
        mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 32,
            num_layers: 2,
            ..mlx_paged_attn::PagedAttentionConfig::default()
        }
    }

    /// Build a `KvTensorMeta` literal — the CPU-only descriptor consumed
    /// by `validate_kv_input`. No `MxArray` construction, no MLX runtime,
    /// safe to call inside sandboxes that abort on foreign exceptions.
    fn meta(num_tokens: i64, num_kv_heads: i64, head_size: i64, dtype: DType) -> KvTensorMeta {
        KvTensorMeta {
            ndim: 3,
            shape: vec![num_tokens, num_kv_heads, head_size],
            dtype,
        }
    }

    /// `validate_kv_input` must reject keys whose dim 1 does not match the
    /// pool config's `num_kv_heads`. The kernel re-derives strides from
    /// `num_kv_heads * head_size`; an inner-dim mismatch would walk past
    /// the end of the input buffer and read garbage on the GPU.
    ///
    /// CPU-only (no `MxArray`, no `LayerKVPool`, no Metal, no MLX C++
    /// runtime) so the rejection path is covered on every platform —
    /// `update_keys_values` extracts the same metadata and routes through
    /// `validate_kv_input` for exactly this check.
    #[test]
    fn test_update_keys_values_rejects_wrong_num_kv_heads() {
        let cfg = validation_test_config();
        // Pass 4 KV heads instead of 1.
        let k = meta(4, 4, 32, DType::BFloat16);
        let v = meta(4, 4, 32, DType::BFloat16);
        let res = validate_kv_input(&k, &v, &cfg, mlx_paged_attn::metal::MetalDtype::BFloat16);
        assert!(res.is_err(), "expected num_kv_heads mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("num_kv_heads"),
            "error must mention num_kv_heads, got: {msg}"
        );
    }

    /// `validate_kv_input` must reject keys whose dim 2 does not match the
    /// pool config's `head_size`. Same OOB-read hazard as the
    /// num_kv_heads case. CPU-only.
    #[test]
    fn test_update_keys_values_rejects_wrong_head_size() {
        let cfg = validation_test_config();
        // Pass head_size = 16 instead of 32.
        let k = meta(4, 1, 16, DType::BFloat16);
        let v = meta(4, 1, 16, DType::BFloat16);
        let res = validate_kv_input(&k, &v, &cfg, mlx_paged_attn::metal::MetalDtype::BFloat16);
        assert!(res.is_err(), "expected head_size mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("head_size"),
            "error must mention head_size, got: {msg}"
        );
    }

    /// `validate_kv_input` must reject keys/values whose dtypes disagree.
    /// The kernel templates on a single `KV_T`, so passing distinct
    /// dtypes would silently reinterpret one of the buffers (e.g. read
    /// F32 bytes as F16, garbage cache). CPU-only.
    #[test]
    fn test_update_keys_values_rejects_keys_values_dtype_mismatch() {
        let cfg = validation_test_config();
        let k = meta(4, 1, 32, DType::Float16);
        let v = meta(4, 1, 32, DType::BFloat16);
        let res = validate_kv_input(&k, &v, &cfg, mlx_paged_attn::metal::MetalDtype::BFloat16);
        assert!(res.is_err(), "expected dtype mismatch error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("dtype"),
            "error must mention dtype mismatch, got: {msg}"
        );
    }

    /// `validate_kv_input` must reject Float32 K/V input. `LayerKVPool`
    /// allocates 2-byte bf16/f16 buffers (mirroring
    /// `CacheEngine::initialize`); routing F32 K/V through `write_kv`
    /// would dispatch `reshape_and_cache_kv_float_cache_float` against a
    /// half-sized buffer, silently corrupting the cache or writing
    /// out-of-bounds on the GPU. CPU-only.
    #[test]
    fn test_update_keys_values_rejects_float32_input() {
        let cfg = validation_test_config();
        let k = meta(4, 1, 32, DType::Float32);
        let v = meta(4, 1, 32, DType::Float32);
        let res = validate_kv_input(&k, &v, &cfg, mlx_paged_attn::metal::MetalDtype::BFloat16);
        assert!(res.is_err(), "expected Float32 rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("Float32") && msg.contains("not supported"),
            "error must mention Float32 unsupported, got: {msg}"
        );
        assert!(
            msg.contains("Float16") && msg.contains("BFloat16"),
            "error must list supported dtypes, got: {msg}"
        );
    }

    /// `validate_kv_input` must reject other unsupported (non-2-byte)
    /// dtypes too — e.g. integer types, Float64. We pick `Int32` which
    /// shares the 4-byte element width of Float32 and would similarly
    /// overflow the 2-byte pool buffers. CPU-only.
    #[test]
    fn test_update_keys_values_rejects_int32_input() {
        let cfg = validation_test_config();
        let k = meta(4, 1, 32, DType::Int32);
        let v = meta(4, 1, 32, DType::Int32);
        let res = validate_kv_input(&k, &v, &cfg, mlx_paged_attn::metal::MetalDtype::BFloat16);
        assert!(res.is_err(), "expected Int32 rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("not supported"),
            "error must mention unsupported dtype, got: {msg}"
        );
    }

    /// Happy-path Metal dispatch on a tiny pool. The block id for the
    /// freshly allocated request is recorded, then we write 2 tokens at
    /// logical positions 0 and 1 of layer 0. We can't read back the K/V
    /// payload (paged_attention gather is out of scope) but the kernel
    /// dispatch must succeed without error.
    ///
    /// Uses a real `LayerKVPool` (production constructor) to exercise
    /// the whole path including buffer allocation, dtype routing, and
    /// kernel name lookup. Skipped on non-macOS (Metal only).
    #[cfg(target_os = "macos")]
    #[test]
    fn test_update_keys_values_writes_succeed_on_metal() {
        // Production path: validated config (block_size 8, head_size 64).
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                // Headless CI / VMs without Metal: skip rather than fail.
                eprintln!("Skipping test_update_keys_values_writes_succeed_on_metal: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(42).unwrap();
        adapter.allocate_suffix_blocks(2).unwrap();
        adapter.record_tokens(&[7, 9]).unwrap();

        // Float16 input + Float16 cache: instantiated by the metal source as
        // `reshape_and_cache_kv_half_cache_half`.
        let k = dummy_kv_with_dtype(2, 1, 64, mlx_core::array::DType::Float16);
        let v = dummy_kv_with_dtype(2, 1, 64, mlx_core::array::DType::Float16);
        // Force materialization so the Metal buffer is real before we
        // dispatch the cache write.
        k.eval();
        v.eval();

        let res = adapter
            .update_keys_values_native(0, &k, &v, 0)
            .and_then(|()| adapter.eval_pending_pool_writes());
        match res {
            Ok(()) => {}
            Err(e) => {
                // Some macOS sandboxed CI environments lack Metal — accept
                // the explicit "Metal GPU not available" error as a skip.
                assert!(
                    e.contains("Metal GPU not available"),
                    "unexpected error from update_keys_values_native: {e}"
                );
            }
        }
    }

    /// BF16 happy-path Metal dispatch. Qwen3.5 — the largest model in this
    /// codebase — runs in BF16 in production, so the BF16 input route MUST
    /// route to the `reshape_and_cache_kv_bfloat16_t_cache_bfloat16_t`
    /// kernel rather than failing kernel-name lookup. Graceful skip if
    /// Metal isn't available (CI / sandboxed VMs).
    #[cfg(target_os = "macos")]
    #[test]
    fn test_update_keys_values_writes_succeed_on_metal_bf16() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        // BF16 cache to match the BF16 K/V input below (post-cache_dtype-fix
        // routing: the pool's recorded cache dtype determines the kernel-name
        // template, NOT a re-derivation from the input dtype).
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("Skipping test_update_keys_values_writes_succeed_on_metal_bf16: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(43).unwrap();
        adapter.allocate_suffix_blocks(2).unwrap();
        adapter.record_tokens(&[1, 2]).unwrap();

        let k = dummy_kv_with_dtype(2, 1, 64, mlx_core::array::DType::BFloat16);
        let v = dummy_kv_with_dtype(2, 1, 64, mlx_core::array::DType::BFloat16);
        k.eval();
        v.eval();

        let res = adapter
            .update_keys_values_native(0, &k, &v, 0)
            .and_then(|()| adapter.eval_pending_pool_writes());
        match res {
            Ok(()) => {}
            Err(e) => {
                assert!(
                    e.contains("Metal GPU not available"),
                    "unexpected error from update_keys_values_native (BF16): {e}"
                );
            }
        }
    }

    // ------------------------ gather_kv_for_decode ------------------------
    //
    // Validation tests use the CPU-only `validate_query_input` helper so the
    // rejection paths run on any platform (no Metal, no MLX runtime, no
    // `MxArray::zeros`). The single happy-path Metal dispatch test gracefully
    // skips when no Metal device is present (CI VMs / sandboxes).

    /// Build a `KvTensorMeta` for a queries tensor of the given shape +
    /// dtype. Mirrors the `meta` helper used by `validate_kv_input` tests.
    fn q_meta(num_seqs: i64, num_query_heads: i64, head_size: i64, dtype: DType) -> KvTensorMeta {
        KvTensorMeta {
            ndim: 3,
            shape: vec![num_seqs, num_query_heads, head_size],
            dtype,
        }
    }

    /// `validate_query_input` must reject queries with the wrong rank. The
    /// kernel re-derives strides assuming a 3-D layout; a 2-D query would
    /// silently underflow stride math.
    #[test]
    fn test_gather_kv_rejects_wrong_rank() {
        let cfg = validation_test_config();
        let bad = KvTensorMeta {
            ndim: 2,
            shape: vec![1, 32],
            dtype: DType::Float16,
        };
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected rank rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("ndim") || msg.contains("3-D"),
            "error must mention rank, got: {msg}"
        );
    }

    /// `validate_query_input` must reject queries whose leading dim != 1.
    /// The adapter is per-request (single sequence); multi-seq batching is
    /// out of scope.
    #[test]
    fn test_gather_kv_rejects_wrong_leading_dim() {
        let cfg = validation_test_config();
        let bad = q_meta(2, 4, 32, DType::Float16);
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected leading-dim rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("shape_at(0)") || msg.contains("expected 1"),
            "error must mention leading dim mismatch, got: {msg}"
        );
    }

    /// `validate_query_input` must reject queries whose innermost dim does
    /// not match the pool's head_size. Same OOB-read hazard as the K/V
    /// validation case.
    #[test]
    fn test_gather_kv_rejects_wrong_head_size() {
        let cfg = validation_test_config();
        // Pool head_size = 32 (from `validation_test_config`); pass 16.
        let bad = q_meta(1, 4, 16, DType::Float16);
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected head_size rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("head_size"),
            "error must mention head_size, got: {msg}"
        );
    }

    /// `validate_query_input` must reject zero query heads — kernel dispatch
    /// would then have num_heads=0 and skip all work.
    #[test]
    fn test_gather_kv_rejects_zero_query_heads() {
        let cfg = validation_test_config();
        let bad = q_meta(1, 0, 32, DType::Float16);
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected zero-heads rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("shape_at(1)") || msg.contains("at least one"),
            "error must mention zero heads, got: {msg}"
        );
    }

    /// `validate_query_input` must reject Float32 / Int32 query inputs.
    /// The kernel io_type template is fixed at half-precision; routing
    /// 4-byte elements would silently corrupt the read.
    #[test]
    fn test_gather_kv_rejects_unsupported_dtype_float32() {
        let cfg = validation_test_config();
        let bad = q_meta(1, 4, 32, DType::Float32);
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected Float32 rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("not supported") && msg.contains("Float32"),
            "error must mention Float32 unsupported, got: {msg}"
        );
    }

    #[test]
    fn test_gather_kv_rejects_unsupported_dtype_int32() {
        let cfg = validation_test_config();
        let bad = q_meta(1, 4, 32, DType::Int32);
        let res = validate_query_input(&bad, &cfg, 2, 0);
        assert!(res.is_err(), "expected Int32 rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("not supported"),
            "error must mention unsupported, got: {msg}"
        );
    }

    /// `validate_query_input` must reject layer_idx beyond `num_layers`.
    /// Triggers the same descriptive error as the runtime layer-OOB check.
    #[test]
    fn test_gather_kv_rejects_layer_idx_out_of_range() {
        let cfg = validation_test_config();
        let q = q_meta(1, 4, 32, DType::Float16);
        // Pool created with num_layers = 2; layer_idx = 5 is out of range.
        let res = validate_query_input(&q, &cfg, 2, 5);
        assert!(res.is_err(), "expected layer_idx OOB rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("layer_idx"),
            "error must mention layer_idx, got: {msg}"
        );
    }

    /// `validate_query_input` must accept Float16 and BFloat16 (the kernel
    /// io_type is half-precision in the existing routing). Belt-and-suspenders
    /// check that we don't accidentally over-restrict the dtype gate.
    #[test]
    fn test_gather_kv_accepts_half_precision() {
        let cfg = validation_test_config();
        let f16 = q_meta(1, 4, 32, DType::Float16);
        assert!(
            validate_query_input(&f16, &cfg, 2, 0).is_ok(),
            "Float16 must pass"
        );
        let bf16 = q_meta(1, 4, 32, DType::BFloat16);
        assert!(
            validate_query_input(&bf16, &cfg, 2, 0).is_ok(),
            "BFloat16 must pass"
        );
    }

    /// `gather_kv_for_decode` must reject calls before any request is active.
    /// The early return fires before any layer / metal access — uses the
    /// validation-test pool (graceful skip on no-Metal hosts).
    #[test]
    fn test_gather_kv_no_active_request() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_gather_kv_no_active_request: Metal unavailable");
            return;
        };
        // Float16 zeros so this never reaches the kernel anyway, but the
        // active-request guard fires first.
        let q = MxArray::zeros(&[1, 1, 32], Some(DType::Float16)).expect("zeros");
        let res = adapter.gather_kv_for_decode_graph(0, &q, 0.5, 1.0);
        assert!(res.is_err(), "expected error before reset_for_new_request");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("reset_for_new_request"),
            "error must mention missing request, got: {msg}"
        );
    }

    /// `gather_kv_for_decode` must reject calls before any tokens have been
    /// recorded (`block_table.num_tokens() == 0`). Attending to nothing
    /// would dispatch a zero-context kernel and produce garbage.
    #[test]
    fn test_gather_kv_zero_tokens() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_gather_kv_zero_tokens: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        // Note: NO record_tokens here.
        let q = MxArray::zeros(&[1, 1, 32], Some(DType::Float16)).expect("zeros");
        let res = adapter.gather_kv_for_decode_graph(0, &q, 0.5, 1.0);
        assert!(res.is_err(), "expected error when num_tokens == 0");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("any tokens recorded") || msg.contains("tokens"),
            "error must mention zero-tokens, got: {msg}"
        );
    }

    /// Pure-CPU correctness check on the block-id marshalling. Build a
    /// `SequenceBlockTable` with three blocks whose `block_id`s are
    /// `[42, 3, 17]` and assert the produced `Vec<i32>` is `[42, 3, 17]`
    /// in the same order. Catches signed-cast / endianness / order bugs
    /// without needing Metal — `BlockAllocator` allocates on a CPU-only
    /// path so `new_allocator` works in any sandbox.
    #[test]
    fn test_gather_kv_block_table_marshalling() {
        // BlockAllocator hands out blocks with monotonically-increasing
        // `block_id`s starting from 0. To get a non-monotonic order
        // [42, 3, 17] we'd have to instantiate `PhysicalBlock` directly,
        // but only `BlockAllocator` can. Instead allocate enough blocks
        // and pick a non-monotonic subset — that still exercises the
        // ordering: marshalled vec must match the table's iteration
        // order verbatim.
        let allocator = new_allocator(64, 4);
        let mut table = SequenceBlockTable::new(0, 4);

        // Allocate 64 blocks, free all but the ones we want.
        let mut all = Vec::with_capacity(64);
        {
            let mut g = allocator.lock().unwrap();
            for _ in 0..64 {
                all.push(g.allocate().expect("alloc"));
            }
        }
        // Pick blocks 42, 3, 17 in that order and add to the table.
        // Each `Arc<PhysicalBlock>` here has block_id == its index in
        // the allocator's free list because allocate() returns IDs in
        // numerical order from a fresh allocator.
        let want = [42u32, 3, 17];
        for &idx in &want {
            let block = Arc::clone(&all[idx as usize]);
            assert_eq!(
                block.block_id, idx,
                "fresh allocator hands out IDs 0..N in order"
            );
            table.add_block(block);
        }

        let marshalled = build_decode_block_ids(&table, 0);
        assert_eq!(
            marshalled,
            vec![42i32, 3, 17],
            "marshalling must preserve table iteration order, with u32 → i32 cast"
        );
        assert_eq!(
            build_decode_block_ids(&table, 1),
            vec![3i32, 17],
            "a sliding read starts at its first retained block"
        );
    }

    /// Both decode routes (graph-native and raw) take their table start and
    /// context length from `decode_read_span`: whole blocks before a sliding
    /// window are dropped, the partial page stays for the kernel's mask, and
    /// full-attention groups always start at block 0.
    #[test]
    fn decode_read_span_drops_whole_blocks_before_the_window() {
        // (context, window, block size) -> (first block, visible tokens)
        for (context, window, block_size, expected) in [
            (4_015, 0, 16, (0, 4_015)),
            (4_015, 512, 16, (218, 527)),
            (4_016, 512, 16, (219, 512)),
            (512, 512, 16, (0, 512)),
            (100, 512, 16, (0, 100)),
            (48, 16, 8, (4, 16)),
            (49, 16, 8, (4, 17)),
        ] {
            assert_eq!(
                decode_read_span(context, window, block_size),
                expected,
                "context={context} window={window} block_size={block_size}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_reuses_same_token_and_splits_cursor_lifetime() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping decode_metadata_reuses_same_token_and_splits_cursor_lifetime: \
                 Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1]).unwrap();

        let (block_1, seq_1, count_1) = adapter.decode_attention_inputs().unwrap();
        let revision = adapter.block_table().unwrap().physical_revision();
        let (block_1_again, seq_1_again, count_1_again) =
            adapter.decode_attention_inputs().unwrap();
        assert_eq!(block_1.as_raw_ptr(), block_1_again.as_raw_ptr());
        assert_eq!(seq_1.as_raw_ptr(), seq_1_again.as_raw_ptr());
        assert_eq!(count_1, count_1_again);

        adapter.record_tokens(&[2]).unwrap();
        let (block_2, seq_2, count_2) = adapter.decode_attention_inputs().unwrap();
        assert_eq!(adapter.block_table().unwrap().physical_revision(), revision);
        assert_eq!(block_1.as_raw_ptr(), block_2.as_raw_ptr());
        assert_ne!(
            seq_1.as_raw_ptr(),
            seq_2.as_raw_ptr(),
            "cursor advancement must replace, never mutate, seq_lens storage"
        );
        assert_eq!(seq_1.item_at_int32(0).unwrap(), 1);
        assert_eq!(seq_2.item_at_int32(0).unwrap(), 2);
        assert_eq!(count_1, count_2);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_rebuilds_at_lazy_block_boundary() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping decode_metadata_rebuilds_at_lazy_block_boundary: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        let (one_block, old_seq, old_count) = adapter.decode_attention_inputs().unwrap();
        let old_revision = adapter.block_table().unwrap().physical_revision();

        adapter.record_tokens(&[5]).unwrap();
        let (two_blocks, new_seq, new_count) = adapter.decode_attention_inputs().unwrap();
        assert_eq!(old_count, 1);
        assert_eq!(new_count, 2);
        assert_ne!(
            adapter.block_table().unwrap().physical_revision(),
            old_revision
        );
        assert_ne!(one_block.as_raw_ptr(), two_blocks.as_raw_ptr());
        assert_ne!(old_seq.as_raw_ptr(), new_seq.as_raw_ptr());
        assert_eq!(new_seq.item_at_int32(0).unwrap(), 5);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_rollback_retry_keeps_physical_table() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!(
                "skipping decode_metadata_rollback_retry_keeps_physical_table: Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        adapter.record_tokens(&[5]).unwrap();
        let (grown_table, seq_5, grown_count) = adapter.decode_attention_inputs().unwrap();
        let grown_revision = adapter.block_table().unwrap().physical_revision();

        adapter.rollback_last_tokens(1).unwrap();
        let (rolled_back_table, seq_4, rolled_back_count) =
            adapter.decode_attention_inputs().unwrap();
        assert_eq!(
            adapter.block_table().unwrap().physical_revision(),
            grown_revision
        );
        assert_eq!(grown_count, 2, "lazy growth retains the second block");
        assert_eq!(rolled_back_count, grown_count);
        assert_eq!(grown_table.as_raw_ptr(), rolled_back_table.as_raw_ptr());
        assert_ne!(seq_5.as_raw_ptr(), seq_4.as_raw_ptr());
        assert_eq!(seq_4.item_at_int32(0).unwrap(), 4);

        adapter.record_tokens(&[5]).unwrap();
        let (retry_table, retry_seq, retry_count) = adapter.decode_attention_inputs().unwrap();
        assert_eq!(
            adapter.block_table().unwrap().physical_revision(),
            grown_revision
        );
        assert_eq!(retry_count, grown_count);
        assert_eq!(grown_table.as_raw_ptr(), retry_table.as_raw_ptr());
        assert_ne!(seq_4.as_raw_ptr(), retry_seq.as_raw_ptr());
        assert_eq!(retry_seq.item_at_int32(0).unwrap(), 5);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_physical_replacement_invalidates_block_array() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping decode_metadata_physical_replacement_invalidates_block_array: \
                 Metal unavailable"
            );
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let (old_table_array, _, _) = adapter.decode_attention_inputs().unwrap();
        let old_id = old_table_array.item_at_int32(0).unwrap();
        let old_revision = adapter.block_table().unwrap().physical_revision();

        let replacement = allocator.lock().unwrap().allocate().unwrap();
        let replacement_id = replacement.block_id as i32;
        let old_block = adapter.block_table().unwrap().blocks()[0].clone();
        assert!(
            adapter
                .block_table_mut_for_test()
                .unwrap()
                .replace_block(0, replacement)
        );
        allocator.lock().unwrap().free(old_block);

        let (new_table_array, _, _) = adapter.decode_attention_inputs().unwrap();
        assert_ne!(
            adapter.block_table().unwrap().physical_revision(),
            old_revision
        );
        assert_ne!(old_table_array.as_raw_ptr(), new_table_array.as_raw_ptr());
        assert_ne!(old_id, replacement_id);
        assert_eq!(new_table_array.item_at_int32(0).unwrap(), replacement_id);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn decode_metadata_reset_release_and_prefix_restore_never_reuse_stale_arrays() {
        let allocator = new_allocator(8, 4);
        let Some(pool) = maybe_test_pool(8, 4) else {
            eprintln!(
                "skipping decode_metadata_reset_release_and_prefix_restore_never_reuse_stale_arrays: \
                 Metal unavailable"
            );
            return;
        };
        let mut adapter =
            PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 4).unwrap();
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        let (first_request_table, _, _) = adapter.decode_attention_inputs().unwrap();
        adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        adapter.release_request().unwrap();
        assert!(
            adapter
                .meta_for_test()
                .request
                .decode_attention_inputs_cache
                .is_none()
        );

        adapter.reset_for_new_request(1).unwrap();
        let prefix = adapter
            .find_cached_prefix(&tokens, &[], 0, false)
            .expect("restore registered prefix");
        assert_eq!(prefix.cached_token_count, tokens.len() as u32);
        let (restored_table, restored_seq, restored_count) =
            adapter.decode_attention_inputs().unwrap();
        assert_eq!(restored_count, 2);
        assert_eq!(restored_seq.item_at_int32(0).unwrap(), tokens.len() as i32);
        assert_ne!(
            first_request_table.as_raw_ptr(),
            restored_table.as_raw_ptr(),
            "a new SequenceBlockTable must rematerialize even when IDs/revision match"
        );
    }

    /// Focused decode-metadata benchmark for the long-context, five-global-layer
    /// Gemma4 hot path. The first measurement calls the metadata builder five
    /// times at one token position (one call per global layer). The second
    /// advances the sequence one token at a time while the physical block table
    /// remains unchanged, then repeats the same five-layer fanout.
    ///
    /// Run with:
    /// `cargo test --release -p mlx-core --lib transformer::paged_kv_cache_adapter::tests::benchmark_decode_attention_metadata_cache -- --ignored --exact --nocapture`
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "long-context metadata microbenchmark"]
    fn benchmark_decode_attention_metadata_cache() {
        use std::hint::black_box;
        use std::time::Instant;

        const BLOCK_SIZE: u32 = 16;
        const NUM_BLOCKS: u32 = 5_738;
        const GLOBAL_LAYERS: usize = 5;
        const SAME_TOKEN_ROUNDS: usize = 1_000;
        const ADVANCE_TOKENS: usize = 128;

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: BLOCK_SIZE,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some(NUM_BLOCKS * BLOCK_SIZE),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            NUM_BLOCKS,
            NUM_BLOCKS,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                eprintln!("skipping benchmark_decode_attention_metadata_cache: {error}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            NUM_BLOCKS, NUM_BLOCKS, BLOCK_SIZE,
        )));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, BLOCK_SIZE).expect("adapter");
        adapter.reset_for_new_request(0).expect("reset");
        adapter
            .allocate_suffix_blocks(NUM_BLOCKS * BLOCK_SIZE)
            .expect("allocate long-context table");
        let initial_tokens = NUM_BLOCKS * BLOCK_SIZE - ADVANCE_TOKENS as u32;
        adapter
            .record_tokens(&vec![1; initial_tokens as usize])
            .expect("record initial context");
        black_box(
            adapter
                .decode_attention_inputs()
                .expect("warm metadata cache"),
        );

        let same_token_started = Instant::now();
        for _ in 0..SAME_TOKEN_ROUNDS {
            for _ in 0..GLOBAL_LAYERS {
                black_box(
                    adapter
                        .decode_attention_inputs()
                        .expect("same-token metadata"),
                );
            }
        }
        let same_token_elapsed = same_token_started.elapsed();

        let advancing_started = Instant::now();
        for token in 0..ADVANCE_TOKENS {
            adapter
                .record_tokens(&[token as u32])
                .expect("advance decode cursor");
            for _ in 0..GLOBAL_LAYERS {
                black_box(
                    adapter
                        .decode_attention_inputs()
                        .expect("advancing metadata"),
                );
            }
        }
        let advancing_elapsed = advancing_started.elapsed();

        eprintln!(
            "decode_attention_metadata_bench blocks={NUM_BLOCKS} same_token_calls={} \
             same_token_total_ms={:.3} same_token_us_per_call={:.3} \
             advancing_tokens={ADVANCE_TOKENS} advancing_total_ms={:.3} \
             advancing_us_per_token={:.3}",
            SAME_TOKEN_ROUNDS * GLOBAL_LAYERS,
            same_token_elapsed.as_secs_f64() * 1_000.0,
            same_token_elapsed.as_secs_f64() * 1_000_000.0
                / (SAME_TOKEN_ROUNDS * GLOBAL_LAYERS) as f64,
            advancing_elapsed.as_secs_f64() * 1_000.0,
            advancing_elapsed.as_secs_f64() * 1_000_000.0 / ADVANCE_TOKENS as f64,
        );
    }

    /// Release-only microbenchmark for the Gemma4 decode write fanout: one
    /// token is written into each of five full-attention layer pools, then the
    /// resulting graph is drained before the next token. This keeps the
    /// factory/scheduling cost separate from the Metal drain while also
    /// reporting the end-to-end total that decides whether a candidate is
    /// worth keeping.
    ///
    /// Run with:
    /// `cargo test --release -p mlx-core --lib transformer::paged_kv_cache_adapter::tests::benchmark_single_token_paged_kv_write_factory -- --ignored --exact --nocapture`
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "single-token paged KV write microbenchmark"]
    fn benchmark_single_token_paged_kv_write_factory() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        const BLOCK_SIZE: u32 = 16;
        const NUM_BLOCKS: u32 = 16;
        const GLOBAL_LAYERS: u32 = 5;
        const NUM_KV_HEADS: usize = 2;
        const HEAD_SIZE: usize = 512;
        const WARM_TOKENS: u32 = 16;
        const MEASURED_TOKENS: u32 = 128;

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: BLOCK_SIZE,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_size: HEAD_SIZE as u32,
            num_layers: GLOBAL_LAYERS,
            gpu_memory_mb: 256,
            max_seq_len: Some(NUM_BLOCKS * BLOCK_SIZE),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            NUM_BLOCKS,
            NUM_BLOCKS,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                eprintln!("skipping benchmark_single_token_paged_kv_write_factory: {error}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            NUM_BLOCKS, NUM_BLOCKS, BLOCK_SIZE,
        )));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, BLOCK_SIZE).expect("adapter");
        let element_count = NUM_KV_HEADS * HEAD_SIZE;
        let keys = MxArray::from_bfloat16(
            &vec![0u16; element_count],
            &[1, NUM_KV_HEADS as i64, HEAD_SIZE as i64],
        )
        .expect("keys");
        let values = MxArray::from_bfloat16(
            &vec![0u16; element_count],
            &[1, NUM_KV_HEADS as i64, HEAD_SIZE as i64],
        )
        .expect("values");

        // Pay one-time graph, Metal pipeline, and pool-view initialization
        // outside the measurement. Drain every token, matching autoregressive
        // decode rather than building an artificial many-token write chain.
        adapter.reset_for_new_request(0).expect("warm reset");
        for token_position in 0..WARM_TOKENS {
            adapter
                .record_tokens(&[token_position])
                .expect("warm record token");
            for layer_idx in 0..GLOBAL_LAYERS {
                adapter
                    .update_keys_values_native(black_box(layer_idx), &keys, &values, token_position)
                    .expect("warm paged KV write");
            }
            adapter
                .eval_pending_pool_writes()
                .expect("warm paged KV drain");
        }
        adapter.release_request().expect("release warm request");

        adapter.reset_for_new_request(1).expect("measured reset");
        let total_started = Instant::now();
        let mut factory_schedule_elapsed = Duration::ZERO;
        let mut drain_elapsed = Duration::ZERO;
        for token_position in 0..MEASURED_TOKENS {
            adapter
                .record_tokens(&[token_position])
                .expect("measured record token");

            let factory_schedule_started = Instant::now();
            for layer_idx in 0..GLOBAL_LAYERS {
                adapter
                    .update_keys_values_native(black_box(layer_idx), &keys, &values, token_position)
                    .expect("measured paged KV write");
            }
            factory_schedule_elapsed += factory_schedule_started.elapsed();

            let drain_started = Instant::now();
            adapter
                .eval_pending_pool_writes()
                .expect("measured paged KV drain");
            drain_elapsed += drain_started.elapsed();
        }
        let total_elapsed = total_started.elapsed();
        adapter.release_request().expect("release measured request");

        eprintln!(
            "single_token_paged_kv_write_bench tokens={MEASURED_TOKENS} \
             global_layers={GLOBAL_LAYERS} factory_schedule_total_ms={:.3} \
             factory_schedule_us_per_token={:.3} drain_total_ms={:.3} \
             drain_us_per_token={:.3} total_ms={:.3} total_us_per_token={:.3}",
            factory_schedule_elapsed.as_secs_f64() * 1_000.0,
            factory_schedule_elapsed.as_secs_f64() * 1_000_000.0 / MEASURED_TOKENS as f64,
            drain_elapsed.as_secs_f64() * 1_000.0,
            drain_elapsed.as_secs_f64() * 1_000_000.0 / MEASURED_TOKENS as f64,
            total_elapsed.as_secs_f64() * 1_000.0,
            total_elapsed.as_secs_f64() * 1_000_000.0 / MEASURED_TOKENS as f64,
        );
    }

    #[test]
    fn test_prefill_block_table_marshalling_truncates_to_required_prefix() {
        let allocator = new_allocator(64, 4);
        let mut table = SequenceBlockTable::new(0, 4);

        let mut all = Vec::with_capacity(64);
        {
            let mut g = allocator.lock().unwrap();
            for _ in 0..64 {
                all.push(g.allocate().expect("alloc"));
            }
        }
        let want = [42u32, 3, 17, 5];
        for &idx in &want {
            let block = Arc::clone(&all[idx as usize]);
            table.add_block(block);
        }
        table.set_num_tokens(16);

        let marshalled = build_prefill_block_ids_for_total(&table, 9, 4)
            .expect("9 tokens at block_size 4 require the first 3 blocks");
        assert_eq!(
            marshalled,
            vec![42i32, 3, 17],
            "prefix replay metadata must not include blocks beyond required_tokens"
        );
    }

    #[test]
    fn test_prefill_block_table_marshalling_rejects_missing_blocks() {
        let allocator = new_allocator(2, 4);
        let mut table = SequenceBlockTable::new(0, 4);
        {
            let mut g = allocator.lock().unwrap();
            table.add_block(g.allocate().expect("alloc"));
        }

        let err = build_prefill_block_ids_for_total(&table, 5, 4)
            .expect_err("5 tokens at block_size 4 require 2 blocks");
        assert!(
            err.contains("require 2 blocks"),
            "error should state the required block count, got: {err}"
        );
    }

    /// Happy-path Metal dispatch on a tiny pool. Allocate 4 tokens worth
    /// (block_size 8 → 1 block fits), record them, write zero-K/V, and
    /// dispatch `gather_kv_for_decode`. Validates the kernel name lookup,
    /// param construction, buffer marshalling, and output shape. We don't
    /// assert numerical contents — V is uninitialized GPU memory so the
    /// output is whatever the kernel reads from those slots — only that
    /// the path returns Ok with the right shape and Float32 dtype (the
    /// `to_mlx_array` GPU → CPU → MLX path materializes Float32).
    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_decode_writes_succeed_on_metal() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_gather_kv_for_decode_writes_succeed_on_metal: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        // Write four tokens of zeros so the cache slots have a defined
        // value (not strictly required to call gather, but matches the
        // production update-then-gather pattern).
        let k = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("k zeros");
        let v = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("v zeros");
        k.eval();
        v.eval();
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_decode_writes_succeed_on_metal: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }

        // Two query heads, head_size matches the pool, dtype Float16.
        let q = MxArray::zeros(&[1, 2, 64], Some(DType::Float16)).expect("q zeros");
        q.eval();

        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let out = match adapter.gather_kv_for_decode_graph(0, &q, scale, 1.0) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_decode_writes_succeed_on_metal: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from gather_kv_for_decode_graph: {e}"),
        };
        out.eval();

        // Output shape: [1, num_query_heads, head_size]. The kernel writes
        // Float16 and the adapter wraps that Metal buffer as an MLX view.
        assert_eq!(out.ndim().unwrap(), 3, "output must be 3-D");
        assert_eq!(out.shape_at(0).unwrap(), 1);
        assert_eq!(out.shape_at(1).unwrap(), 2);
        assert_eq!(out.shape_at(2).unwrap(), 64);
        assert_eq!(out.dtype().unwrap(), DType::Float16);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_decode_graph_reads_lazy_native_write_on_metal() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping test_gather_kv_for_decode_graph_reads_lazy_native_write_on_metal: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        // Leave the native write lazy. The graph decode path must consume the
        // dependency-carrying pool arrays and still observe V=1.0 without an
        // explicit eval_pending_pool_write_for_layer sync.
        let k = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("k zeros");
        let v = MxArray::ones(&[4, 1, 64], Some(DType::Float16)).expect("v ones");
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_gather_kv_for_decode_graph_reads_lazy_native_write_on_metal: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }

        // With Q=0 and K=0, attention is uniform over the four context tokens;
        // V is all ones, so every output element should be one.
        let q = MxArray::zeros(&[1, 2, 64], Some(DType::Float16)).expect("q zeros");
        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let out = match adapter.gather_kv_for_decode_graph(0, &q, scale, 1.0) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_gather_kv_for_decode_graph_reads_lazy_native_write_on_metal: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from gather_kv_for_decode_graph: {e}"),
        };

        assert_eq!(out.ndim().unwrap(), 3, "output must be 3-D");
        assert_eq!(out.shape_at(0).unwrap(), 1);
        assert_eq!(out.shape_at(1).unwrap(), 2);
        assert_eq!(out.shape_at(2).unwrap(), 64);
        assert_eq!(out.dtype().unwrap(), DType::Float16);

        let values = out.to_float32().expect("decode graph output to_float32");
        for (i, actual) in values.iter().copied().enumerate() {
            assert!(
                (actual - 1.0).abs() < 0.05,
                "output[{i}] = {actual}, expected 1.0 from lazy native write"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_prefill_chunk_writes_succeed_on_metal() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_gather_kv_for_prefill_chunk_writes_succeed_on_metal: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        let k = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("k zeros");
        let v = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("v zeros");
        k.eval();
        v.eval();
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_prefill_chunk_writes_succeed_on_metal: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }

        let q = MxArray::zeros(&[2, 2, 64], Some(DType::Float16)).expect("q zeros");
        q.eval();
        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let out = match adapter.gather_kv_for_prefill_chunk(0, &q, 2, scale) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_prefill_chunk_writes_succeed_on_metal: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from gather_kv_for_prefill_chunk: {e}"),
        };

        assert_eq!(out.ndim().unwrap(), 3, "output must be 3-D");
        assert_eq!(out.shape_at(0).unwrap(), 2);
        assert_eq!(out.shape_at(1).unwrap(), 2);
        assert_eq!(out.shape_at(2).unwrap(), 64);
        assert_eq!(
            out.dtype().unwrap(),
            DType::Float16,
            "MLX paged_attention bridge should keep output on-device in the IO dtype"
        );

        let compact_out = match adapter.gather_kv_for_prefill_chunk_varlen(0, &q, 2, scale) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping compact half of test_gather_kv_for_prefill_chunk_writes_succeed_on_metal: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from compact varlen prefill: {e}"),
        };
        assert_eq!(compact_out.ndim().unwrap(), 3);
        assert_eq!(compact_out.shape_at(0).unwrap(), 2);
        assert_eq!(compact_out.shape_at(1).unwrap(), 2);
        assert_eq!(compact_out.shape_at(2).unwrap(), 64);
        assert_eq!(compact_out.dtype().unwrap(), DType::Float16);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_prefill_chunk_respects_causal_prefix_lengths() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping test_gather_kv_for_prefill_chunk_respects_causal_prefix_lengths: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        // Q/K = 0 makes attention scores uniform. V[token] = token + 1, so
        // the first suffix token at prefix len 2 should average [1,2,3] = 2,
        // and the second should average [1,2,3,4] = 2.5.
        let k = MxArray::zeros(&[4, 1, 64], Some(DType::Float16)).expect("k zeros");
        let mut v_bits = Vec::with_capacity(4 * 64);
        for token_idx in 0..4 {
            let bits = f16::from_f32((token_idx + 1) as f32).to_bits();
            v_bits.extend(std::iter::repeat_n(bits, 64));
        }
        let v = MxArray::from_float16(&v_bits, &[4, 1, 64]).expect("v values");
        k.eval();
        v.eval();
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_gather_kv_for_prefill_chunk_respects_causal_prefix_lengths: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }

        let q = MxArray::zeros(&[2, 2, 64], Some(DType::Float16)).expect("q zeros");
        q.eval();
        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let out = match adapter.gather_kv_for_prefill_chunk(0, &q, 2, scale) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_gather_kv_for_prefill_chunk_respects_causal_prefix_lengths: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from gather_kv_for_prefill_chunk: {e}"),
        };

        assert_eq!(out.ndim().unwrap(), 3, "output must be 3-D");
        assert_eq!(out.shape_at(0).unwrap(), 2);
        assert_eq!(out.shape_at(1).unwrap(), 2);
        assert_eq!(out.shape_at(2).unwrap(), 64);

        let values = out.to_float32().expect("prefill output to_float32");
        let expected_by_token = [2.0_f32, 2.5_f32];
        for (token_idx, expected) in expected_by_token.iter().copied().enumerate() {
            for head_idx in 0..2 {
                let base = (token_idx * 2 + head_idx) * 64;
                let actual = values[base];
                assert!(
                    (actual - expected).abs() < 0.05,
                    "token {token_idx} head {head_idx}: got {actual}, expected {expected}"
                );
            }
        }

        let compact_out = adapter
            .gather_kv_for_prefill_chunk_varlen(0, &q, 2, scale)
            .expect("compact varlen prefill");
        let compact_values = compact_out
            .to_float32()
            .expect("compact prefill output to_float32");
        for (token_idx, expected) in expected_by_token.iter().copied().enumerate() {
            for head_idx in 0..2 {
                let base = (token_idx * 2 + head_idx) * 64;
                let actual = compact_values[base];
                assert!(
                    (actual - expected).abs() < 0.05,
                    "compact token {token_idx} head {head_idx}: got {actual}, expected {expected}"
                );
            }
        }
    }

    /// A multi-token cache-hit prefill on a sliding-window group must not
    /// attend to positions the window has retired, whichever paged-attention
    /// entry point serves it.
    ///
    /// Geometry: `block_size = 8`, `sliding_window = 16`, 48 recorded tokens,
    /// `cached_prefix_len = 32`, so the chunk is 16 query tokens sitting on a
    /// 32-token cached prefix — the exact shape Gemma4's
    /// `run_paged_prefill_chunk` produces for every body chunk after the
    /// first. `prune_sliding_window_for` has already retired logical blocks
    /// 0-1 (positions 0..15) onto the reserved null block, so those positions
    /// are both out-of-window *and* physically unwritten.
    ///
    /// `V[pos] = pos + 1` with `Q = K = 0`: every unmasked score is identical,
    /// so each output element is the arithmetic mean of the `V` values the
    /// kernel actually summed. That makes the attended position set directly
    /// readable off the output.
    ///
    /// Both routes must agree with the reference window mask
    /// `max(0, ctx_len - window) <= p < ctx_len`.
    #[cfg(target_os = "macos")]
    #[test]
    fn sliding_window_masks_retired_positions_on_every_prefill_route() {
        const BLOCK_SIZE: u32 = 8;
        const WINDOW: u32 = 16;
        const HEAD_SIZE: i64 = 64;
        const NUM_Q_HEADS: i64 = 2;
        const PREFIX_LEN: u32 = 32;
        const CHUNK_LEN: u32 = 16;
        const TOTAL: u32 = PREFIX_LEN + CHUNK_LEN;

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: BLOCK_SIZE,
            num_kv_heads: 1,
            head_size: HEAD_SIZE as u32,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            16,
            16,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping sliding_window_masks_retired_positions: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(16, 16, BLOCK_SIZE)));
        let mut adapter =
            PagedKVCacheAdapter::new_sliding(allocator, pool, BLOCK_SIZE, WINDOW, 128)
                .expect("sliding adapter");
        adapter.reset_for_new_request(7).unwrap();

        // `V[pos] = pos + 1`, broadcast across every head component so any
        // component of the output reads as the mean of the attended positions.
        let write_span =
            |adapter: &mut PagedKVCacheAdapter, first_pos: u32, len: u32| -> Result<(), String> {
                let n = len as i64;
                let k = MxArray::zeros(&[n, 1, HEAD_SIZE], Some(DType::Float16))
                    .map_err(|e| format!("k zeros: {e}"))?;
                let mut v_bits = Vec::with_capacity((n * HEAD_SIZE) as usize);
                for offset in 0..len {
                    let bits = f16::from_f32((first_pos + offset + 1) as f32).to_bits();
                    v_bits.extend(std::iter::repeat_n(bits, HEAD_SIZE as usize));
                }
                let v = MxArray::from_float16(&v_bits, &[n, 1, HEAD_SIZE])
                    .map_err(|e| format!("v values: {e}"))?;
                k.eval();
                v.eval();
                adapter
                    .update_keys_values_native(0, &k, &v, first_pos)
                    .and_then(|()| adapter.eval_pending_pool_writes())
            };

        // Chunk boundary that production reaches before the chunk under test:
        // record and write the 32-token prefix, then prune. cutoff =
        // 32 - 16 = 16 -> logical blocks 0-1 become the null placeholder.
        adapter
            .record_tokens(&(0..PREFIX_LEN).collect::<Vec<_>>())
            .unwrap();
        match write_span(&mut adapter, 0, PREFIX_LEN) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping sliding_window_masks_retired_positions: {e}");
                return;
            }
            Err(e) => panic!("unexpected prefix write failure: {e}"),
        }
        let released = adapter.prune_sliding_window_for(7).unwrap();
        assert_eq!(
            released, 2,
            "prune must retire the two blocks wholly left of the live window"
        );
        let null_id = adapter
            .null_block_for_test()
            .expect("sliding adapter reserves a null block")
            .block_id;
        {
            let table = adapter.block_table_for(7).expect("request table");
            assert!(
                table.blocks()[..2].iter().all(|b| b.block_id == null_id),
                "positions 0..15 must point at the never-written null block"
            );
        }

        // The chunk under test: 16 new tokens on top of the 32 cached ones.
        adapter
            .record_tokens(&(PREFIX_LEN..TOTAL).collect::<Vec<_>>())
            .unwrap();
        write_span(&mut adapter, PREFIX_LEN, CHUNK_LEN).expect("chunk write");

        // Direct read of what the retired positions actually hold. The pool is
        // `StorageModePrivate` and explicitly not zeroed (layer_kv_pool.rs),
        // so this is driver behaviour and formally undefined -- reported to
        // characterise the symptom, never asserted on. The gather handing them
        // back at all is the finding, which is why the windowed reader is the
        // only spelling that serves a sliding group.
        let (null_k_max, null_v_max) = {
            let (keys, values, _window) = adapter
                .gather_kv_for_dense_cache_hit_prefill(0, TOTAL)
                .expect("dense gather of a sliding group's full context");
            let k_vals = keys.to_float32().expect("K to_float32");
            let v_vals = values.to_float32().expect("V to_float32");
            // The two blocks `prune` retired above cover positions 0..15.
            let span = (2 * BLOCK_SIZE * HEAD_SIZE as u32) as usize;
            let max_abs = |slice: &[f32]| slice.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
            (max_abs(&k_vals[..span]), max_abs(&v_vals[..span]))
        };
        eprintln!(
            "never-written null block, positions 0..{}: max|K| = {null_k_max}, max|V| = {null_v_max}",
            2 * BLOCK_SIZE - 1
        );

        let q = MxArray::zeros(
            &[CHUNK_LEN as i64, NUM_Q_HEADS, HEAD_SIZE],
            Some(DType::Float16),
        )
        .expect("q zeros");
        q.eval();
        let scale = 1.0_f32 / (HEAD_SIZE as f32).sqrt();

        // Reference: the window mask the Metal kernel applies when it is told
        // the window. Mean of `V[p] = p + 1` over
        // `max(0, ctx_len - WINDOW) <= p < ctx_len`.
        let reference: Vec<f32> = (0..CHUNK_LEN)
            .map(|i| {
                let ctx_len = PREFIX_LEN + i + 1;
                let lower = ctx_len.saturating_sub(WINDOW);
                let count = ctx_len - lower;
                let sum: u32 = (lower..ctx_len).map(|p| p + 1).sum();
                sum as f32 / count as f32
            })
            .collect();

        let read_head0 = |out: &MxArray| -> Vec<f32> {
            let values = out.to_float32().expect("output to_float32");
            (0..CHUNK_LEN as usize)
                .map(|t| values[t * NUM_Q_HEADS as usize * HEAD_SIZE as usize])
                .collect()
        };

        let legacy = match adapter.gather_kv_for_prefill_chunk(0, &q, PREFIX_LEN, scale) {
            Ok(out) => read_head0(&out),
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping sliding_window_masks_retired_positions: {e}");
                return;
            }
            Err(e) => panic!("unexpected legacy prefill failure: {e}"),
        };
        let varlen = adapter
            .gather_kv_for_prefill_chunk_varlen(0, &q, PREFIX_LEN, scale)
            .map(|out| read_head0(&out))
            .expect("varlen prefill");

        eprintln!("token abs_pos  reference   legacy     varlen");
        for i in 0..CHUNK_LEN as usize {
            eprintln!(
                "{i:>5} {:>7}  {:>9.4} {:>9.4} {:>9.4}",
                PREFIX_LEN as usize + i,
                reference[i],
                legacy[i],
                varlen[i]
            );
        }
        // Total V mass the never-written null block contributed to the first
        // query token, backed out of an unwindowed mean over 0..=32:
        //   mean * 33 - sum(V[16..=32]).  Zero iff the null block reads back
        //   as zeros. Undefined either way -- reported, never relied on.
        let unwindowed_count = (PREFIX_LEN + 1) as f32;
        let live_sum: u32 = (WINDOW..=PREFIX_LEN).map(|p| p + 1).sum();
        eprintln!(
            "null-block V mass leaked into token 0 (0 => reads as zeros): {:.4}",
            varlen[0] * unwindowed_count - live_sum as f32
        );

        for i in 0..CHUNK_LEN as usize {
            assert!(
                legacy[i].is_finite() && varlen[i].is_finite(),
                "token {i}: non-finite output (legacy={}, varlen={})",
                legacy[i],
                varlen[i]
            );
        }
        // Tolerance: f16 V values reach 48, and the mean is accumulated in
        // f32, so 0.05 is far tighter than the smallest disagreement a
        // dropped window can produce here (>= 4.0).
        for i in 0..CHUNK_LEN as usize {
            assert!(
                (legacy[i] - reference[i]).abs() < 0.05,
                "legacy token {i} (abs pos {}): got {}, window-masked reference {}",
                PREFIX_LEN as usize + i,
                legacy[i],
                reference[i]
            );
        }
        for i in 0..CHUNK_LEN as usize {
            assert!(
                (varlen[i] - reference[i]).abs() < 0.05,
                "varlen token {i} (abs pos {}): got {}, window-masked reference {}. \
                 The varlen prefill-chunk wrapper dropped the sliding window, so the \
                 kernel attended retired positions (including the unwritten null block).",
                PREFIX_LEN as usize + i,
                varlen[i],
                reference[i]
            );
        }
    }

    /// Geometry shared by the sliding cache-hit prefill numerics tests.
    ///
    /// Scaled 2x from the obvious `block_size = 4` illustration because the
    /// Metal kernel only instantiates block sizes 8, 16 and 32 -- a
    /// block-size-4 dispatch finds no kernel, and the C++ validator only
    /// checks `block_size > 0`, so it would fail at pipeline lookup rather
    /// than validation.
    #[cfg(target_os = "macos")]
    struct SlidingPrefillFixture {
        adapter: PagedKVCacheAdapter,
        null_block_id: u32,
    }

    #[cfg(target_os = "macos")]
    const FIX_BLOCK_SIZE: u32 = 8;
    #[cfg(target_os = "macos")]
    const FIX_HEAD_SIZE: i64 = 64;
    #[cfg(target_os = "macos")]
    const FIX_NUM_Q_HEADS: i64 = 2;
    #[cfg(target_os = "macos")]
    const FIX_PREFIX_LEN: u32 = 32;
    #[cfg(target_os = "macos")]
    const FIX_CHUNK_LEN: u32 = 16;
    #[cfg(target_os = "macos")]
    const FIX_TOTAL: u32 = FIX_PREFIX_LEN + FIX_CHUNK_LEN;

    /// Build an adapter that has already reached the state production hits at
    /// every body chunk after the first: a written+pruned prefix, then the
    /// chunk under test written on top.
    ///
    /// `window == 0` builds a full-attention adapter, which is the control:
    /// nothing here may change for a non-windowed group.
    ///
    /// `V[pos] = pos + 1` broadcast across every head component, `K = 0`, so
    /// with `Q = 0` every unmasked score is identical and each output element
    /// is the arithmetic mean of the `V` values actually summed. The attended
    /// position set is therefore directly readable off the output.
    #[cfg(target_os = "macos")]
    fn build_sliding_prefill_fixture(window: u32) -> Result<Option<SlidingPrefillFixture>, String> {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: FIX_BLOCK_SIZE,
            num_kv_heads: 1,
            head_size: FIX_HEAD_SIZE as u32,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            16,
            16,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => return Err(e.to_string()),
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(16, 16, FIX_BLOCK_SIZE)));
        let mut adapter = if window == 0 {
            PagedKVCacheAdapter::new(allocator, pool, FIX_BLOCK_SIZE)?
        } else {
            PagedKVCacheAdapter::new_sliding(allocator, pool, FIX_BLOCK_SIZE, window, 128)?
        };
        adapter.reset_for_new_request(7)?;

        let write_span =
            |adapter: &mut PagedKVCacheAdapter, first_pos: u32, len: u32| -> Result<(), String> {
                let n = len as i64;
                let k = MxArray::zeros(&[n, 1, FIX_HEAD_SIZE], Some(DType::Float16))
                    .map_err(|e| format!("k zeros: {e}"))?;
                let mut v_bits = Vec::with_capacity((n * FIX_HEAD_SIZE) as usize);
                for offset in 0..len {
                    let bits = f16::from_f32((first_pos + offset + 1) as f32).to_bits();
                    v_bits.extend(std::iter::repeat_n(bits, FIX_HEAD_SIZE as usize));
                }
                let v = MxArray::from_float16(&v_bits, &[n, 1, FIX_HEAD_SIZE])
                    .map_err(|e| format!("v values: {e}"))?;
                k.eval();
                v.eval();
                adapter
                    .update_keys_values_native(0, &k, &v, first_pos)
                    .and_then(|()| adapter.eval_pending_pool_writes())
            };

        adapter.record_tokens(&(0..FIX_PREFIX_LEN).collect::<Vec<_>>())?;
        match write_span(&mut adapter, 0, FIX_PREFIX_LEN) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => return Ok(None),
            Err(e) => return Err(e),
        }
        // Production ordering: prune runs AFTER the chunk that was just
        // written, never before the chunk about to be computed. Reversing it
        // would turn the now-correct window into UNDER-attention.
        adapter.prune_sliding_window_for(7)?;
        let null_block_id = adapter
            .null_block_for_test()
            .map(|b| b.block_id)
            .unwrap_or(u32::MAX);

        adapter.record_tokens(&(FIX_PREFIX_LEN..FIX_TOTAL).collect::<Vec<_>>())?;
        write_span(&mut adapter, FIX_PREFIX_LEN, FIX_CHUNK_LEN)?;

        Ok(Some(SlidingPrefillFixture {
            adapter,
            null_block_id,
        }))
    }

    /// Mean of `V[p] = p + 1` over the positions a correct kernel attends:
    /// `max(0, ctx_len - window) <= p < ctx_len`, with `window == 0` meaning
    /// full causal.
    #[cfg(target_os = "macos")]
    fn windowed_reference(window: u32) -> Vec<f32> {
        (0..FIX_CHUNK_LEN)
            .map(|i| {
                let ctx_len = FIX_PREFIX_LEN + i + 1;
                let lower = if window == 0 {
                    0
                } else {
                    ctx_len.saturating_sub(window)
                };
                let count = ctx_len - lower;
                let sum: u32 = (lower..ctx_len).map(|p| p + 1).sum();
                sum as f32 / count as f32
            })
            .collect()
    }

    /// Head-0 output value per query token, for a `[1, H, T, D]` result.
    #[cfg(target_os = "macos")]
    fn read_bhtd_head0(out: &MxArray) -> Vec<f32> {
        let values = out.to_float32().expect("output to_float32");
        (0..FIX_CHUNK_LEN as usize)
            .map(|t| values[t * FIX_HEAD_SIZE as usize])
            .collect()
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn per_call_grouped_stripes_preserve_attention_and_cache() {
        assert_eq!(
            unsafe { mlx_sys::mlx_paged_attention_plan_identity_test() },
            1
        );
        use mlx_paged_attn::metal::MetalDtype;
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        for (q_heads, kv_heads) in [(8, 1), (16, 1), (16, 2), (32, 4)] {
            let config = mlx_paged_attn::PagedAttentionConfig {
                block_size: 16,
                num_kv_heads: kv_heads,
                head_size: 512,
                num_layers: 1,
                gpu_memory_mb: 256,
                max_seq_len: Some(1024),
                max_batch_size: Some(1),
            };
            let pool = Arc::new(
                mlx_paged_attn::LayerKVPool::new(config, 64, 64, MetalDtype::BFloat16).unwrap(),
            );
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(64, 64, 16)));
            let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 16).unwrap();
            if !adapter
                .grouped_d512_decode_capability(DType::BFloat16, q_heads)
                .unwrap()
            {
                continue;
            }
            adapter.reset_for_new_request(7).unwrap();
            // Partial final page and nonuniform scores/values exercise stripe
            // reduction, masking, and per-KV-head addressing independently.
            let n = 529;
            adapter.record_tokens(&(0..n).collect::<Vec<_>>()).unwrap();
            let len = (n * kv_heads * 512) as usize;
            let k = MxArray::from_float32(
                &(0..len)
                    .map(|i| (i as f32 * 0.017).sin())
                    .collect::<Vec<_>>(),
                &[n as i64, kv_heads as i64, 512],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let v = MxArray::from_float32(
                &(0..len)
                    .map(|i| (i as f32 * 0.013).cos())
                    .collect::<Vec<_>>(),
                &[n as i64, kv_heads as i64, 512],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            k.eval();
            v.eval();
            adapter.update_keys_values_native(0, &k, &v, 0).unwrap();
            let q = MxArray::from_float32(
                &(0..q_heads * 512)
                    .map(|i| (i as f32 * 0.021).cos())
                    .collect::<Vec<_>>(),
                &[1, q_heads as i64, 512],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let reference = adapter
                .gather_kv_for_decode_graph_with_plan(
                    0,
                    &q,
                    0.04,
                    0.0,
                    PagedDecodeRouteHint::ForceGeneric,
                    0,
                )
                .unwrap()
                .to_float32()
                .unwrap();
            for stripes in [4, 8, 16, 32, 64, 128, 256] {
                let result = adapter
                    .gather_kv_for_decode_graph_with_plan(
                        0,
                        &q,
                        0.04,
                        0.0,
                        PagedDecodeRouteHint::ForceD512Staged,
                        stripes,
                    )
                    .unwrap()
                    .to_float32()
                    .unwrap();
                for (&got, &expected) in result.iter().zip(reference.iter()) {
                    assert!(
                        got.is_finite() && (got - expected).abs() < 0.002,
                        "Hq={q_heads} Hkv={kv_heads} stripes={stripes}: {got} != {expected}"
                    );
                }
                assert_eq!(adapter.current_token_count(), n);
            }
            assert!(
                adapter
                    .gather_kv_for_decode_graph_with_plan(
                        0,
                        &q,
                        0.04,
                        0.0,
                        PagedDecodeRouteHint::ForceD512Staged,
                        3
                    )
                    .is_err()
            );
            assert!(
                adapter
                    .gather_kv_for_decode_graph_with_plan(
                        0,
                        &q,
                        0.04,
                        0.0,
                        PagedDecodeRouteHint::ForceGeneric,
                        32
                    )
                    .is_err()
            );
        }
    }

    /// Exercise compact GPU reads at aligned, partial-page, one-token and
    /// nonbinding windows. Absolute cache positions must survive rebasing.
    #[cfg(target_os = "macos")]
    #[test]
    fn sliding_window_compact_reads_preserve_prefill_and_decode_positions() {
        for window in [0, 1, 16, 17, 64] {
            let Some(fixture) = build_sliding_prefill_fixture(window).expect("fixture") else {
                return;
            };
            let mut adapter = fixture.adapter;
            let (keys, values, dense_window, origin) = adapter
                .gather_kv_for_windowed_prefill(0, FIX_TOTAL, FIX_CHUNK_LEN)
                .expect("compact gather");
            let expected_origin = if window == 0 {
                0
            } else {
                FIX_PREFIX_LEN.saturating_sub(window)
            };
            assert_eq!(origin, expected_origin);
            assert_eq!(keys.shape_at(2).unwrap(), (FIX_TOTAL - origin) as i64);
            let q = MxArray::zeros(
                &[1, FIX_NUM_Q_HEADS, FIX_CHUNK_LEN as i64, FIX_HEAD_SIZE],
                Some(DType::Float16),
            )
            .unwrap();
            let mask = mlx_core::array::mask::create_causal_mask(
                FIX_CHUNK_LEN as i32,
                Some((FIX_PREFIX_LEN - origin) as i32),
                dense_window.is_windowed().then_some(window as i32),
            )
            .unwrap();
            let out = mlx_core::array::attention::scaled_dot_product_attention(
                &q,
                &keys,
                &values,
                1.0,
                Some(&mask),
            )
            .unwrap();
            for (got, expected) in read_bhtd_head0(&out).iter().zip(windowed_reference(window)) {
                assert!(
                    (got - expected).abs() < 0.05,
                    "window {window}: {got} != {expected}"
                );
            }

            adapter.prune_sliding_window_for(7).unwrap();
            let (table, lens, count) = adapter.decode_attention_inputs().unwrap();
            let first_block = if window == 0 {
                0
            } else {
                FIX_TOTAL.saturating_sub(window) / FIX_BLOCK_SIZE
            };
            let visible = FIX_TOTAL - first_block * FIX_BLOCK_SIZE;
            assert_eq!(lens.to_int32().unwrap().to_vec(), vec![visible as i32]);
            assert_eq!(count, visible.div_ceil(FIX_BLOCK_SIZE));
            assert_eq!(table.shape_at(1).unwrap(), count as i64);
            let (_, cached_lens, cached_count) = adapter.decode_attention_inputs().unwrap();
            assert_eq!(
                cached_lens.to_int32().unwrap().to_vec(),
                vec![visible as i32]
            );
            assert_eq!(cached_count, count);
            assert_eq!(adapter.current_token_count(), FIX_TOTAL);

            let q =
                MxArray::zeros(&[1, FIX_NUM_Q_HEADS, FIX_HEAD_SIZE], Some(DType::Float16)).unwrap();
            let decoded = adapter.gather_kv_for_decode_graph(0, &q, 1.0, 0.0).unwrap();
            let (batch_table, batch_lens, max_context) =
                adapter.decode_attention_inputs_batched(&[7]).unwrap();
            assert_eq!(batch_table.shape_at(1).unwrap(), count as i64);
            assert_eq!(batch_lens.to_int32().unwrap().as_ref(), &[visible as i32]);
            assert_eq!(max_context, visible);
            let batched = adapter
                .gather_kv_for_decode_graph_batched(0, &q, &[7], 1.0, 0.0)
                .unwrap();
            assert_eq!(adapter.current_token_count(), FIX_TOTAL);
            let lower = if window == 0 {
                0
            } else {
                FIX_TOTAL.saturating_sub(window)
            };
            let expected = (lower + 1 + FIX_TOTAL) as f32 / 2.0;
            for &value in decoded.to_float32().unwrap().iter() {
                assert!(
                    (value - expected).abs() < 0.05,
                    "window {window}: {value} != {expected}"
                );
            }
            for &value in batched.to_float32().unwrap().iter() {
                assert!(
                    (value - expected).abs() < 0.05,
                    "batched window {window}: {value} != {expected}"
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a bounded capture from the pinned real Muse fixture"]
    fn replay_captured_muse_attention() {
        let path = std::env::var("MLX_CAPTURE_MUSE_ATTENTION").unwrap();
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(format!("{path}.json")).unwrap()).unwrap();
        let tensors = mlx_core::utils::safetensors::load_safetensors_lazy(&path).unwrap();
        for t in tensors.values() {
            t.eval();
        }
        let stripes: u32 = std::env::var("MLX_MUSE_GROUPED_STRIPES")
            .unwrap()
            .parse()
            .unwrap();
        assert!(
            unsafe {
                mlx_sys::mlx_paged_grouped_d128_max_stripes(
                    meta["context"].as_u64().unwrap() as u32,
                    1,
                    32,
                    2,
                )
            } >= stripes
        );
        let run = |route| {
            let ptr = unsafe {
                mlx_sys::mlx_paged_attention_forward_with_plan(
                    tensors["q"].as_raw_ptr(),
                    tensors["k"].as_raw_ptr(),
                    tensors["v"].as_raw_ptr(),
                    tensors["table"].as_raw_ptr(),
                    tensors["lens"].as_raw_ptr(),
                    tensors["ks"].as_raw_ptr(),
                    tensors["vs"].as_raw_ptr(),
                    meta["scale"].as_f64().unwrap() as f32,
                    meta["softcap"].as_f64().unwrap() as f32,
                    meta["window"].as_i64().unwrap() as i32,
                    16,
                    32,
                    2,
                    128,
                    meta["kv_dtype"].as_u64().unwrap() as u8,
                    route,
                    if route == 3 { stripes } else { 0 },
                    std::ptr::null_mut(),
                )
            };
            MxArray::from_handle(ptr, "capture_replay").unwrap()
        };
        let reference = run(2).to_float32().unwrap().to_vec();
        let candidate = run(3).to_float32().unwrap().to_vec();
        let max_error = reference
            .iter()
            .zip(&candidate)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rms = (reference
            .iter()
            .zip(&candidate)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / reference.len() as f64)
            .sqrt();
        for route in [2, 3, 3, 2] {
            for _ in 0..8 {
                run(route).eval();
            }
            let start = std::time::Instant::now();
            for _ in 0..64 {
                run(route).eval();
            }
            println!(
                "MUSE_REPLAY {}",
                serde_json::json!({"route":route,"stripes":stripes, "context":meta["context"],"us":start.elapsed().as_secs_f64()*1e6/64.0,"max_error":max_error,"rms_error":rms})
            );
        }
        let q = tensors["q"].to_float32().unwrap().to_vec();
        let k = tensors["k"].to_float32().unwrap().to_vec();
        let v = tensors["v"].to_float32().unwrap().to_vec();
        let table = tensors["table"].to_uint32().unwrap().to_vec();
        let context = meta["context"].as_u64().unwrap() as usize;
        let scale = meta["scale"].as_f64().unwrap();
        let mut dense_errors = [0.0f64; 2];
        for head in [0usize, 15, 16, 31] {
            let kv = head / 16;
            let mut scores = Vec::with_capacity(context);
            for pos in 0..context {
                let block = table[pos / 16] as usize;
                let mut dot = 0.0;
                for d in 0..128 {
                    let ki = (((block * 2 + kv) * 16 + d / 8) * 16 + pos % 16) * 8 + d % 8;
                    dot += f64::from(q[head * 128 + d]) * f64::from(k[ki]);
                }
                scores.push(dot * scale);
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = scores
                .iter_mut()
                .map(|value| {
                    *value = (*value - max).exp();
                    *value
                })
                .sum();
            for d in 0..128 {
                let expected: f64 = scores
                    .iter()
                    .enumerate()
                    .map(|(pos, weight)| {
                        let block = table[pos / 16] as usize;
                        weight * f64::from(v[((block * 2 + kv) * 128 + d) * 16 + pos % 16])
                    })
                    .sum::<f64>()
                    / sum;
                for (index, values) in [&reference, &candidate].into_iter().enumerate() {
                    let error = (f64::from(values[head * 128 + d]) - expected).abs();
                    dense_errors[index] = dense_errors[index].max(error);
                    assert!(
                        error <= 0.008 * expected.abs().max(1.0),
                        "head={head}, dim={d}, variant={index}, got={}, expected={expected}",
                        values[head * 128 + d]
                    );
                }
            }
        }
        println!(
            "MUSE_DENSE_REFERENCE {}",
            serde_json::json!({"stripes":stripes,"generic_max_abs_error":dense_errors[0],"grouped_max_abs_error":dense_errors[1]})
        );
        assert!(max_error < 0.03, "captured attention error: {max_error}");
    }

    /// Rebasing changes partition boundaries and therefore BF16 rounding.
    /// Check nonuniform Q/K/V against an independent FP64 softmax reference,
    /// across the generic kernel's 512-token partition and 16-token pages.
    #[cfg(target_os = "macos")]
    #[test]
    fn compact_bf16_attention_matches_dense_window_reference() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        const N: u32 = 2579;
        const HQ: usize = 32;
        const HKV: usize = 2;
        const D: usize = 128;
        let data = |len: usize, stride: usize, period: usize| {
            (0..len)
                .map(|i| ((i * stride % period) as f32 - (period / 2) as f32) / 64.0)
                .collect::<Vec<_>>()
        };
        // These binary fractions are exactly representable in BF16.
        let k_data = data(N as usize * HKV * D, 13, 113);
        let v_data = data(N as usize * HKV * D, 17, 127);
        let k = MxArray::from_float32(&k_data, &[N as i64, HKV as i64, D as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let v = MxArray::from_float32(&v_data, &[N as i64, HKV as i64, D as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let scale = 1.0 / (D as f32).sqrt();
        for window in [0, 513, 2048] {
            let config = mlx_paged_attn::PagedAttentionConfig {
                block_size: 16,
                num_kv_heads: HKV as u32,
                head_size: D as u32,
                num_layers: 1,
                gpu_memory_mb: 256,
                max_seq_len: Some(8192),
                max_batch_size: Some(1),
            };
            let pool = Arc::new(
                mlx_paged_attn::LayerKVPool::new(
                    config,
                    512,
                    512,
                    mlx_paged_attn::metal::MetalDtype::BFloat16,
                )
                .unwrap(),
            );
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(512, 512, 16)));
            let mut adapter = if window == 0 {
                PagedKVCacheAdapter::new(allocator, pool, 16).unwrap()
            } else {
                PagedKVCacheAdapter::new_sliding(allocator, pool, 16, window, 8192).unwrap()
            };
            adapter.reset_for_new_request(7).unwrap();
            adapter.record_tokens(&(0..N).collect::<Vec<_>>()).unwrap();
            adapter.update_keys_values_native(0, &k, &v, 0).unwrap();
            for query_len in [1u32, 17] {
                let q_data = data(query_len as usize * HQ * D, 19, 109);
                let q = MxArray::from_float32(&q_data, &[query_len as i64, HQ as i64, D as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let rows = [PagedRaggedRow {
                    seq_id: 7,
                    first_logical_position: N - query_len,
                    query_len,
                }];
                let output = if query_len == 1 {
                    adapter.gather_kv_for_decode_graph_batched(0, &q, &[7], scale, 0.0)
                } else {
                    adapter.gather_kv_for_ragged_graph(0, &q, &rows, scale, 0.0)
                }
                .unwrap();
                assert_eq!(output.dtype().unwrap(), DType::BFloat16);
                let output = output.to_float32().unwrap().to_vec();
                let mut outputs = vec![(0u32, output)];
                if query_len == 1
                    && unsafe {
                        mlx_sys::mlx_paged_grouped_d128_max_stripes(N, 1, HQ as u32, HKV as u32)
                    } > 0
                {
                    // Include empty trailing stripes and a partially filled
                    // boundary page, then compare each route with FP64.
                    for stripes in [4, 16, 128, 256, 512, 1024] {
                        let grouped = adapter
                            .gather_kv_for_decode_graph_batched_with_plan(
                                0,
                                &q,
                                &[7],
                                scale,
                                0.0,
                                PagedDecodeRouteHint::ForceD128,
                                stripes,
                            )
                            .unwrap();
                        assert_eq!(grouped.dtype().unwrap(), DType::BFloat16);
                        outputs.push((stripes, grouped.to_float32().unwrap().to_vec()));
                    }
                }
                for row in 0..query_len as usize {
                    let end = (N - query_len) as usize + row + 1;
                    let start = if window == 0 {
                        0
                    } else {
                        end.saturating_sub(window as usize)
                    };
                    for head in 0..HQ {
                        let kv_head = head / (HQ / HKV);
                        let q_base = (row * HQ + head) * D;
                        let scores: Vec<f64> = (start..end)
                            .map(|pos| {
                                let k_base = (pos * HKV + kv_head) * D;
                                (0..D)
                                    .map(|d| {
                                        f64::from(q_data[q_base + d])
                                            * f64::from(k_data[k_base + d])
                                    })
                                    .sum::<f64>()
                                    * f64::from(scale)
                            })
                            .collect();
                        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let probs: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
                        let total: f64 = probs.iter().sum();
                        for d in 0..D {
                            let expected = probs
                                .iter()
                                .enumerate()
                                .map(|(i, p)| {
                                    p * f64::from(v_data[((start + i) * HKV + kv_head) * D + d])
                                })
                                .sum::<f64>()
                                / total;
                            for (stripes, output) in &outputs {
                                let got = f64::from(output[q_base + d]);
                                assert!(
                                    got.is_finite() && (got - expected).abs() < 0.003,
                                    "stripes={stripes} window={window} queries={query_len} row={row} head={head} d={d}: {got} != {expected}"
                                );
                            }
                        }
                    }
                }
                assert_eq!(adapter.current_token_count(), N);
            }
        }
    }

    /// K2-Horizon geometry (32q/8kv, head_size 128, GQA 4) opts into the
    /// grouped striped kernel via `ForceD128`. Both the generic V2 route and
    /// the grouped route (adapter-resolved stripes) must match an
    /// independent FP64 softmax reference; the grouped output must also
    /// differ bitwise from generic, proving the dispatch actually left the
    /// generic path (stripe partitioning changes accumulation order).
    #[cfg(target_os = "macos")]
    #[test]
    fn k2_geometry_grouped_d128_matches_dense_reference() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        const N: u32 = 2579;
        const HQ: usize = 32;
        const HKV: usize = 8;
        const D: usize = 128;
        let data = |len: usize, stride: usize, period: usize| {
            (0..len)
                .map(|i| ((i * stride % period) as f32 - (period / 2) as f32) / 64.0)
                .collect::<Vec<_>>()
        };
        // These binary fractions are exactly representable in BF16.
        let k_data = data(N as usize * HKV * D, 13, 113);
        let v_data = data(N as usize * HKV * D, 17, 127);
        let k = MxArray::from_float32(&k_data, &[N as i64, HKV as i64, D as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let v = MxArray::from_float32(&v_data, &[N as i64, HKV as i64, D as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let scale = 1.0 / (D as f32).sqrt();
        let config = mlx_paged_attn::PagedAttentionConfig {
            block_size: 16,
            num_kv_heads: HKV as u32,
            head_size: D as u32,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some(8192),
            max_batch_size: Some(1),
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new(
                config,
                512,
                512,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            )
            .unwrap(),
        );
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(512, 512, 16)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 16).unwrap();
        adapter.reset_for_new_request(7).unwrap();
        adapter.record_tokens(&(0..N).collect::<Vec<_>>()).unwrap();
        adapter.update_keys_values_native(0, &k, &v, 0).unwrap();

        let q_data = data(HQ * D, 19, 109);
        let q = MxArray::from_float32(&q_data, &[1, HQ as i64, D as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // Generic route (Auto cannot select grouped for K2's shape) and the
        // opt-in grouped route with adapter-resolved stripes.
        let generic = adapter
            .gather_kv_for_decode_graph_batched(0, &q, &[7], scale, 0.0)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let grouped = adapter
            .gather_kv_for_decode_graph_batched_with_plan(
                0,
                &q,
                &[7],
                scale,
                0.0,
                PagedDecodeRouteHint::ForceD128,
                0,
            )
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();

        // FP64 softmax reference over the full [0, N) window.
        for head in 0..HQ {
            let kv_head = head / (HQ / HKV);
            let q_base = head * D;
            let scores: Vec<f64> = (0..N as usize)
                .map(|pos| {
                    let k_base = (pos * HKV + kv_head) * D;
                    (0..D)
                        .map(|d| f64::from(q_data[q_base + d]) * f64::from(k_data[k_base + d]))
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let probs: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
            let total: f64 = probs.iter().sum();
            for d in 0..D {
                let expected = probs
                    .iter()
                    .enumerate()
                    .map(|(i, p)| p * f64::from(v_data[(i * HKV + kv_head) * D + d]))
                    .sum::<f64>()
                    / total;
                for (route, output) in [("generic", &generic), ("grouped", &grouped)] {
                    let got = f64::from(output[q_base + d]);
                    assert!(
                        got.is_finite() && (got - expected).abs() < 0.003,
                        "route={route} head={head} d={d}: {got} != {expected}"
                    );
                }
            }
        }

        // Route evidence: grouped stripe partitioning rounds differently.
        let identical = generic.iter().zip(&grouped).all(|(a, b)| a == b);
        assert!(
            !identical,
            "ForceD128 output is bit-identical to generic V2; the grouped \
             kernel did not run"
        );
        assert_eq!(adapter.current_token_count(), N);
    }

    /// Qwen3-30B-A3B (32q/4kv, GQA 8) and Qwen3-235B-A22B (64q/4kv, GQA 16)
    /// D=128 geometries opt into the grouped striped kernel via `ForceD128`.
    /// Both routes must match an independent FP64 softmax reference and differ
    /// bitwise from generic V2 (proving the grouped striped kernel ran).
    #[cfg(target_os = "macos")]
    #[test]
    fn qwen3_moe_geometries_grouped_d128_match_dense_reference() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        const N: u32 = 2579;
        const D: usize = 128;
        let data = |len: usize, stride: usize, period: usize| {
            (0..len)
                .map(|i| ((i * stride % period) as f32 - (period / 2) as f32) / 64.0)
                .collect::<Vec<_>>()
        };
        let scale = 1.0 / (D as f32).sqrt();

        for (label, hq, hkv) in [
            ("qwen3-30b-a3b", 32usize, 4usize),
            ("qwen3-235b-a22b", 64usize, 4usize),
        ] {
            let k_data = data(N as usize * hkv * D, 13, 113);
            let v_data = data(N as usize * hkv * D, 17, 127);
            let k = MxArray::from_float32(&k_data, &[N as i64, hkv as i64, D as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let v = MxArray::from_float32(&v_data, &[N as i64, hkv as i64, D as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let config = mlx_paged_attn::PagedAttentionConfig {
                block_size: 16,
                num_kv_heads: hkv as u32,
                head_size: D as u32,
                num_layers: 1,
                gpu_memory_mb: 256,
                max_seq_len: Some(8192),
                max_batch_size: Some(1),
            };
            let pool = Arc::new(
                mlx_paged_attn::LayerKVPool::new(
                    config,
                    512,
                    512,
                    mlx_paged_attn::metal::MetalDtype::BFloat16,
                )
                .unwrap(),
            );
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(512, 512, 16)));
            let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 16).unwrap();
            adapter.reset_for_new_request(7).unwrap();
            adapter.record_tokens(&(0..N).collect::<Vec<_>>()).unwrap();
            adapter.update_keys_values_native(0, &k, &v, 0).unwrap();

            let q_data = data(hq * D, 19, 109);
            let q = MxArray::from_float32(&q_data, &[1, hq as i64, D as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let generic = adapter
                .gather_kv_for_decode_graph_batched(0, &q, &[7], scale, 0.0)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let grouped = adapter
                .gather_kv_for_decode_graph_batched_with_plan(
                    0,
                    &q,
                    &[7],
                    scale,
                    0.0,
                    PagedDecodeRouteHint::ForceD128,
                    0,
                )
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();

            for head in 0..hq {
                let kv_head = head / (hq / hkv);
                let q_base = head * D;
                let scores: Vec<f64> = (0..N as usize)
                    .map(|pos| {
                        let k_base = (pos * hkv + kv_head) * D;
                        (0..D)
                            .map(|d| f64::from(q_data[q_base + d]) * f64::from(k_data[k_base + d]))
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let probs: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
                let total: f64 = probs.iter().sum();
                for d in 0..D {
                    let expected = probs
                        .iter()
                        .enumerate()
                        .map(|(i, p)| p * f64::from(v_data[(i * hkv + kv_head) * D + d]))
                        .sum::<f64>()
                        / total;
                    for (route, output) in [("generic", &generic), ("grouped", &grouped)] {
                        let got = f64::from(output[q_base + d]);
                        assert!(
                            got.is_finite() && (got - expected).abs() < 0.003,
                            "{label} route={route} head={head} d={d}: {got} != {expected}"
                        );
                    }
                }
            }

            let identical = generic.iter().zip(&grouped).all(|(a, b)| a == b);
            assert!(
                !identical,
                "{label}: ForceD128 output is bit-identical to generic V2; the grouped \
                 kernel did not run"
            );
            assert_eq!(adapter.current_token_count(), N);
        }
    }

    /// Qwen3 Dense D=128 geometries opt into the grouped striped kernel via
    /// `ForceD128`:
    ///   - `(16, 8)` (Qwen3-0.6B/1.7B, GQA 2, 64 threads/TG)
    ///   - `(40, 8)` (Qwen3-14B, GQA 5, 160 threads/TG — non-power-of-two GQA & Q heads)
    ///   - `(64, 8)` (Qwen3-32B, GQA 8, 256 threads/TG)
    ///
    /// Each geometry must match an independent FP64 softmax reference and differ
    /// bitwise from generic V2 (proving the grouped striped kernel ran).
    #[cfg(target_os = "macos")]
    #[test]
    fn qwen3_dense_geometries_grouped_d128_match_dense_reference() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        const N: u32 = 2579;
        const D: usize = 128;
        let data = |len: usize, stride: usize, period: usize| {
            (0..len)
                .map(|i| ((i * stride % period) as f32 - (period / 2) as f32) / 64.0)
                .collect::<Vec<_>>()
        };
        let scale = 1.0 / (D as f32).sqrt();

        for (label, hq, hkv) in [
            ("qwen3-0.6b-1.7b", 16usize, 8usize),
            ("qwen3-14b-gqa5", 40usize, 8usize),
            ("qwen3-32b", 64usize, 8usize),
        ] {
            let k_data = data(N as usize * hkv * D, 13, 113);
            let v_data = data(N as usize * hkv * D, 17, 127);
            let k = MxArray::from_float32(&k_data, &[N as i64, hkv as i64, D as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let v = MxArray::from_float32(&v_data, &[N as i64, hkv as i64, D as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let config = mlx_paged_attn::PagedAttentionConfig {
                block_size: 16,
                num_kv_heads: hkv as u32,
                head_size: D as u32,
                num_layers: 1,
                gpu_memory_mb: 256,
                max_seq_len: Some(8192),
                max_batch_size: Some(1),
            };
            let pool = Arc::new(
                mlx_paged_attn::LayerKVPool::new(
                    config,
                    512,
                    512,
                    mlx_paged_attn::metal::MetalDtype::BFloat16,
                )
                .unwrap(),
            );
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(512, 512, 16)));
            let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 16).unwrap();
            adapter.reset_for_new_request(7).unwrap();
            adapter.record_tokens(&(0..N).collect::<Vec<_>>()).unwrap();
            adapter.update_keys_values_native(0, &k, &v, 0).unwrap();

            let q_data = data(hq * D, 19, 109);
            let q = MxArray::from_float32(&q_data, &[1, hq as i64, D as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let generic = adapter
                .gather_kv_for_decode_graph_batched(0, &q, &[7], scale, 0.0)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let grouped = adapter
                .gather_kv_for_decode_graph_batched_with_plan(
                    0,
                    &q,
                    &[7],
                    scale,
                    0.0,
                    PagedDecodeRouteHint::ForceD128,
                    0,
                )
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();

            // Also verify explicit stripe counts (below 32 reducer SIMDs and
            // above ceil(N/16)=162 so trailing empty stripes are exercised) on
            // the non-power-of-two GQA=5 geometry.
            let mut extra_routes: Vec<(String, Vec<f32>)> = Vec::new();
            if hq == 40 && hkv == 8 {
                for stripes in [4u32, 16, 128, 256] {
                    let out = adapter
                        .gather_kv_for_decode_graph_batched_with_plan(
                            0,
                            &q,
                            &[7],
                            scale,
                            0.0,
                            PagedDecodeRouteHint::ForceD128,
                            stripes,
                        )
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .to_vec();
                    extra_routes.push((format!("stripes={stripes}"), out));
                }
            }

            for head in 0..hq {
                let kv_head = head / (hq / hkv);
                let q_base = head * D;
                let scores: Vec<f64> = (0..N as usize)
                    .map(|pos| {
                        let k_base = (pos * hkv + kv_head) * D;
                        (0..D)
                            .map(|d| f64::from(q_data[q_base + d]) * f64::from(k_data[k_base + d]))
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let probs: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
                let total: f64 = probs.iter().sum();
                for d in 0..D {
                    let expected = probs
                        .iter()
                        .enumerate()
                        .map(|(i, p)| p * f64::from(v_data[(i * hkv + kv_head) * D + d]))
                        .sum::<f64>()
                        / total;
                    for (route, output) in [("generic", &generic), ("grouped", &grouped)] {
                        let got = f64::from(output[q_base + d]);
                        assert!(
                            got.is_finite() && (got - expected).abs() < 0.003,
                            "{label} route={route} head={head} d={d}: {got} != {expected}"
                        );
                    }
                    for (route, output) in &extra_routes {
                        let got = f64::from(output[q_base + d]);
                        assert!(
                            got.is_finite() && (got - expected).abs() < 0.003,
                            "{label} route={route} head={head} d={d}: {got} != {expected}"
                        );
                    }
                }
            }

            let identical = generic.iter().zip(&grouped).all(|(a, b)| a == b);
            assert!(
                !identical,
                "{label}: ForceD128 output is bit-identical to generic V2; the grouped \
                 kernel did not run"
            );
            assert_eq!(adapter.current_token_count(), N);
        }
    }

    /// `mlx_paged_grouped_d128_max_stripes` gates on the concrete
    /// `(num_q_heads, num_kv_heads)` geometry and scales scratch-byte headroom
    /// linearly with `num_q_heads` (so 64-head models like Qwen3-235B-A22B and
    /// Qwen3-32B never under-count scratch bytes by 2x).
    #[cfg(target_os = "macos")]
    #[test]
    fn grouped_d128_max_stripes_respects_head_geometry_and_scratch_budget() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        for (hq, hkv) in [
            (16u32, 8u32),
            (32, 2),
            (32, 4),
            (32, 8),
            (40, 8),
            (64, 4),
            (64, 8),
        ] {
            let cap = unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(2579, 1, hq, hkv) };
            assert!(
                cap >= 4 && cap.is_power_of_two(),
                "expected nonzero power-of-two cap for supported D128 geometry ({hq}, {hkv}), got {cap}"
            );
        }
        for (hq, hkv) in [(32u32, 16u32), (24, 4), (16, 4), (0, 8), (32, 0)] {
            let cap = unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(2579, 1, hq, hkv) };
            assert_eq!(
                cap, 0,
                "unsupported D128 geometry ({hq}, {hkv}) must return 0"
            );
        }
        assert_eq!(
            unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(512, 1, 32, 4) },
            0
        );
        assert_eq!(
            unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(2579, 0, 32, 4) },
            0
        );

        // Find a layer count where memory_stripes is the active constraint for
        // 32 query heads (strictly inside [16, 256] < 1024 tiles), then verify
        // exact linear head scaling: 64 heads gets half the stripes of 32 heads,
        // and 16 heads gets twice as many.
        let mut layers = 1u32;
        let mut s32 = unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(16384, layers, 32, 2) };
        while s32 > 256 && layers <= (1u32 << 30) {
            layers *= 2;
            s32 = unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(16384, layers, 32, 2) };
        }
        assert!(
            (16..=256).contains(&s32),
            "failed to bracket memory-bound stripe count for 32 heads (layers={layers}, s32={s32})"
        );
        let s64_kv4 = unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(16384, layers, 64, 4) };
        let s64_kv8 = unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(16384, layers, 64, 8) };
        let s16_kv8 = unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(16384, layers, 16, 8) };
        let s40_kv8 = unsafe { mlx_sys::mlx_paged_grouped_d128_max_stripes(16384, layers, 40, 8) };
        assert_eq!(
            s64_kv4,
            s32 / 2,
            "64q/4kv must budget 2x scratch per stripe relative to 32q/2kv (layers={layers})"
        );
        assert_eq!(
            s64_kv8, s64_kv4,
            "64q/8kv and 64q/4kv share 64-head scratch budget"
        );
        assert_eq!(
            s16_kv8,
            s32 * 2,
            "16q/8kv must budget 0.5x scratch per stripe relative to 32q/2kv (layers={layers})"
        );
        assert!(
            s40_kv8 >= s64_kv8 && s40_kv8 <= s32,
            "40q/8kv cap ({s40_kv8}) must lie between 64-head ({s64_kv8}) and 32-head ({s32}) caps"
        );
    }

    /// The first verifier query must retain its whole window, even when a
    /// later query or another owner starts on a different physical page.
    #[cfg(target_os = "macos")]
    #[test]
    fn compact_ragged_reads_preserve_each_owners_first_query_window() {
        for window in [0, 1, 16, 17, 64] {
            let Some(fixture) = build_sliding_prefill_fixture(window).unwrap() else {
                return;
            };
            let mut adapter = fixture.adapter;
            adapter.begin_request(8).unwrap();
            adapter.record_tokens(&(0..19).collect::<Vec<_>>()).unwrap();
            let k = MxArray::zeros(&[19, 1, FIX_HEAD_SIZE], Some(DType::Float16)).unwrap();
            let bits = (0..19)
                .flat_map(|p| {
                    std::iter::repeat_n(
                        f16::from_f32(101.0 + p as f32).to_bits(),
                        FIX_HEAD_SIZE as usize,
                    )
                })
                .collect::<Vec<_>>();
            let v = MxArray::from_float16(&bits, &[19, 1, FIX_HEAD_SIZE]).unwrap();
            adapter.update_keys_values_native(0, &k, &v, 0).unwrap();
            let rows = [
                PagedRaggedRow {
                    seq_id: 7,
                    first_logical_position: FIX_PREFIX_LEN,
                    query_len: FIX_CHUNK_LEN,
                },
                PagedRaggedRow {
                    seq_id: 8,
                    first_logical_position: 16,
                    query_len: 3,
                },
            ];
            let (_, lens, cu, max_context, queries) =
                adapter.ragged_attention_inputs(&rows).unwrap();
            let visible = rows.map(|row| {
                let first = if window == 0 {
                    0
                } else {
                    (row.first_logical_position + 1).saturating_sub(window) / FIX_BLOCK_SIZE
                        * FIX_BLOCK_SIZE
                };
                (row.first_logical_position + row.query_len - first) as i32
            });
            assert_eq!(lens.to_int32().unwrap().as_ref(), &visible);
            assert_eq!(cu.to_int32().unwrap().as_ref(), &[0, 16, 19]);
            assert_eq!(max_context, *visible.iter().max().unwrap() as u32);
            assert_eq!(queries, 19);
            let q = MxArray::zeros(&[19, FIX_NUM_Q_HEADS, FIX_HEAD_SIZE], Some(DType::Float16))
                .unwrap();
            let out = adapter
                .gather_kv_for_ragged_graph(0, &q, &rows, 1.0, 0.0)
                .unwrap();
            let mut expected = windowed_reference(window);
            expected.extend((17u32..=19).map(|end| {
                let start = if window == 0 {
                    0
                } else {
                    end.saturating_sub(window)
                };
                100.0 + (start + 1 + end) as f32 / 2.0
            }));
            let values = out.to_float32().unwrap();
            for (row, expected) in expected.into_iter().enumerate() {
                for &value in &values[row * 128..(row + 1) * 128] {
                    assert!(
                        (value - expected).abs() < 0.1,
                        "window {window}, query {row}: {value} != {expected}"
                    );
                }
            }
            assert_eq!(adapter.block_table_for(7).unwrap().num_tokens(), FIX_TOTAL);
            assert_eq!(adapter.block_table_for(8).unwrap().num_tokens(), 19);
            let mut stale = rows;
            stale[1].first_logical_position -= 1;
            assert!(adapter.ragged_attention_inputs(&stale).is_err());
        }
    }

    /// The two DENSE cache-hit prefill routes must respect the window.
    ///
    /// This is the cell no test occupied, and it is the one that mattered
    /// most: the paged-pool SDPA route is what production Auto actually
    /// selects on an ample-memory machine, and the host-read route runs
    /// whenever no earlier route produced an output. Neither has a
    /// kernel-side window, so both dense-gather the pool -- materializing the
    /// placeholders `prune_sliding_all` installed -- and then rely entirely
    /// on the explicit keep-mask that `forward_paged_cache_hit_prefill` now
    /// builds. This reproduces that composition exactly: the same gather, the
    /// same `create_causal_mask(seq_len, Some(cached_prefix_len),
    /// Some(window))`, the same masked SDPA.
    ///
    /// Reverting the mask to `None` (the pre-fix host-read call, and the
    /// pre-fix SDPA route's unmasked `_causal`) makes this fail on every
    /// query token.
    #[cfg(target_os = "macos")]
    #[test]
    fn sliding_window_masks_retired_positions_on_dense_prefill_routes() {
        const WINDOW: u32 = 16;
        let Some(fixture) = build_sliding_prefill_fixture(WINDOW).expect("sliding fixture") else {
            eprintln!("skipping dense-route sliding test: Metal GPU not available");
            return;
        };
        let mut adapter = fixture.adapter;

        // The dense gather hands back the retired placeholders -- that is
        // precisely why the mask is mandatory on this route.
        let (keys, values, window) = adapter
            .gather_kv_for_dense_cache_hit_prefill(0, FIX_TOTAL)
            .expect("dense gather of a sliding group's context");
        assert_eq!(
            window.tokens(),
            WINDOW,
            "the windowed dense reader must report the group's own window"
        );

        let q = MxArray::zeros(
            &[1, FIX_NUM_Q_HEADS, FIX_CHUNK_LEN as i64, FIX_HEAD_SIZE],
            Some(DType::Float16),
        )
        .expect("q zeros");
        q.eval();

        let reference = windowed_reference(WINDOW);

        // Exactly the mask the fixed dense arms build, from the window the
        // gather handed back rather than from the local constant.
        let mask = mlx_core::array::mask::create_causal_mask(
            FIX_CHUNK_LEN as i32,
            Some(FIX_PREFIX_LEN as i32),
            Some(window.tokens() as i32),
        )
        .expect("windowed keep-mask");
        let masked = mlx_core::array::attention::scaled_dot_product_attention(
            &q,
            &keys,
            &values,
            1.0,
            Some(&mask),
        )
        .expect("masked dense SDPA");
        let masked = read_bhtd_head0(&masked);

        // Control within the same test: the pre-fix behaviour of both dense
        // routes. Kept so the test states what it is protecting against, and
        // so a mask that silently degenerates to "keep everything" cannot
        // pass by matching the reference.
        let unmasked = mlx_core::array::attention::scaled_dot_product_attention_causal(
            &q, &keys, &values, 1.0,
        )
        .expect("unmasked dense SDPA");
        let unmasked = read_bhtd_head0(&unmasked);

        eprintln!("token abs_pos  reference    masked   unmasked");
        for i in 0..FIX_CHUNK_LEN as usize {
            eprintln!(
                "{i:>5} {:>7}  {:>9.4} {:>9.4} {:>9.4}",
                FIX_PREFIX_LEN as usize + i,
                reference[i],
                masked[i],
                unmasked[i]
            );
        }

        for i in 0..FIX_CHUNK_LEN as usize {
            assert!(
                masked[i].is_finite(),
                "dense token {i}: non-finite output {}",
                masked[i]
            );
            assert!(
                (masked[i] - reference[i]).abs() < 0.05,
                "dense token {i} (abs pos {}): got {}, window-masked reference {}. \
                 The dense cache-hit prefill route attended positions the window \
                 retired (including the never-written null block).",
                FIX_PREFIX_LEN as usize + i,
                masked[i],
                reference[i]
            );
            // The window must actually bite here, or the assertion above
            // would be satisfied by a no-op mask and prove nothing.
            assert!(
                (unmasked[i] - reference[i]).abs() > 4.0,
                "dense token {i}: unmasked and windowed references are too close \
                 ({} vs {}) for this test to discriminate -- fix the geometry",
                unmasked[i],
                reference[i]
            );
        }
    }

    /// DEFAULT-DENY: the window-blind dense readers refuse a sliding group.
    ///
    /// This is the model-independent half of the fix, and the reason it is
    /// here rather than in gemma4: `transformer/block.rs:423`,
    /// `qwen3_5/attention.rs:1129`/`:1323` and `lfm2/attention.rs:391` all
    /// consume these two readers window-blind. None is reachable today because
    /// `new_sliding` has exactly one production caller, so nothing but this
    /// refusal stops the next family that wires a sliding adapter from
    /// re-deriving the same defect in a shared file. It mirrors vLLM's
    /// `AttentionBackend.supports_sliding_window()` defaulting to `False`
    /// (`vllm/v1/attention/backend.py:260-262`): a route that cannot express a
    /// window is not selectable.
    ///
    /// Mutations caught: deleting either `sliding_window != 0` refusal (the
    /// windowed group would be served window-blind again); returning
    /// `DenseAttentionWindow(0)` from either windowed reader (the reported
    /// window would stop tracking the group).
    #[cfg(target_os = "macos")]
    #[test]
    fn window_blind_dense_readers_refuse_a_sliding_group() {
        const WINDOW: u32 = 16;
        let Some(fixture) = build_sliding_prefill_fixture(WINDOW).expect("sliding fixture") else {
            eprintln!("skipping dense-reader refusal test: Metal GPU not available");
            return;
        };
        let mut adapter = fixture.adapter;

        let refused = match adapter.gather_kv_for_prefill_sdpa(0, FIX_TOTAL) {
            Ok(_) => panic!("the window-blind dense gather must refuse a sliding group"),
            Err(e) => e,
        };
        assert!(
            refused.contains("gather_kv_for_dense_cache_hit_prefill"),
            "the refusal must name the windowed reader, got: {refused}"
        );

        // Wider than the window: the host read would hand back out-of-window
        // and null-block positions with no way to report the window.
        let refused = match adapter.read_kv_range(0, 0, FIX_TOTAL) {
            Ok(_) => panic!("a sliding read wider than the window must be refused"),
            Err(e) => e,
        };
        assert!(
            refused.contains("read_kv_range_for_dense_attention"),
            "the refusal must name the windowed reader, got: {refused}"
        );

        // Within the window it is still legal -- this is the shape cold-tier
        // sliding capture uses (`min(boundary, sliding_window)` tokens), and
        // refusing it would break a working path.
        adapter
            .read_kv_range(0, FIX_TOTAL - WINDOW, WINDOW)
            .expect("a sliding read inside the live window stays legal");

        // Both windowed readers serve the group AND report its window.
        let (_k, _v, window) = adapter
            .gather_kv_for_dense_cache_hit_prefill(0, FIX_TOTAL)
            .expect("the windowed dense gather serves a sliding group");
        assert_eq!(window.tokens(), WINDOW);
        assert!(window.is_windowed());
        let (_k, _v, window) = adapter
            .read_kv_range_for_dense_attention(0, FIX_TOTAL)
            .expect("the windowed host read serves a sliding group");
        assert_eq!(window.tokens(), WINDOW);
    }

    /// CONTROL: a full-attention group is served by every reader, window 0.
    ///
    /// The refusal above must not become over-strictness. A global group has
    /// no window to lose, and both window-blind readers are its historical
    /// path -- refusing it would break every non-sliding paged model.
    #[cfg(target_os = "macos")]
    #[test]
    fn dense_readers_serve_a_full_attention_group_and_report_window_zero() {
        let Some(fixture) = build_sliding_prefill_fixture(0).expect("full fixture") else {
            eprintln!("skipping full-attention dense-reader test: Metal GPU not available");
            return;
        };
        let mut adapter = fixture.adapter;

        adapter
            .gather_kv_for_prefill_sdpa(0, FIX_TOTAL)
            .expect("a full group keeps the window-blind dense gather");
        adapter
            .read_kv_range(0, 0, FIX_TOTAL)
            .expect("a full group keeps the window-blind host read");

        let (_k, _v, window) = adapter
            .gather_kv_for_dense_cache_hit_prefill(0, FIX_TOTAL)
            .expect("windowed gather on a full group");
        assert_eq!(window.tokens(), 0, "a full group has no window");
        assert!(!window.is_windowed());
        let (_k, _v, window) = adapter
            .read_kv_range_for_dense_attention(0, FIX_TOTAL)
            .expect("windowed host read on a full group");
        assert_eq!(window.tokens(), 0);
    }

    /// A sliding read must be refused for being OLD, not merely for being WIDE.
    ///
    /// The width refusal (`num_tokens > sliding_window`) is offset-blind, so a
    /// range whose length exactly equals the window slips through no matter
    /// how far below the live floor it starts. Measured on this fixture before
    /// the offset arm existed: the block table after prune is
    /// `[null, null, null, null, 5, 6]`, and `read_kv_range(0, 0, 16)`
    /// returned `Ok` with K/V reading back as all zeros where 1001..1016 /
    /// 1..16 were demonstrably written -- i.e. the reserved null block, which
    /// `LayerKVPool` allocates `StorageModePrivate` and never zeroes, so those
    /// bytes are formally UNDEFINED. The same read returns the written values
    /// before the prune, and the live tail still does after it, which is how
    /// we know the zeros are the null block and not the data.
    ///
    /// The floor is `block_table.num_tokens() - sliding_window`, the exact
    /// quantity `prune_sliding_window_for` derives its cutoff from. It is
    /// token-granular while the prune is block-granular, so this is strictly
    /// stricter than "touches the null block": it also refuses out-of-window
    /// positions still physically resident. That is deliberate -- those are
    /// the positions whose over-attention measured max|delta| 0.1245 against
    /// a windowed reference whose own RMS is 0.0356.
    ///
    /// Mutation caught: deleting the `start_pos < live_floor` arm makes this
    /// `Ok` and hands back null-block bytes.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_retired_sliding_range_is_refused_even_when_its_width_fits_the_window() {
        const WINDOW: u32 = 16;
        let Some(fixture) = build_sliding_prefill_fixture(WINDOW).expect("sliding fixture") else {
            eprintln!("skipping retired-range refusal test: Metal GPU not available");
            return;
        };
        let mut adapter = fixture.adapter;
        assert_eq!(
            adapter.current_token_count(),
            FIX_TOTAL,
            "the fixture must have recorded the whole prefix plus chunk"
        );

        let refused = match adapter.read_kv_range(0, 0, WINDOW) {
            Ok(_) => panic!(
                "a retired sliding range must be refused: [0, {WINDOW}) is entirely below the \
                 live floor {} and sits on the never-written null block",
                FIX_TOTAL - WINDOW
            ),
            Err(e) => e,
        };
        assert!(
            refused.contains("read_kv_range_for_dense_attention"),
            "the refusal must name the windowed reader, got: {refused}"
        );
        assert!(
            refused.contains("out of window"),
            "the refusal must say the positions are out of window, got: {refused}"
        );

        // NON-REGRESSION, in the same test so the guard cannot silently become
        // over-strictness. The live tail starts exactly AT the floor, so the
        // comparison must be `<` and not `<=`.
        let (_k, values) = adapter
            .read_kv_range(0, FIX_TOTAL - WINDOW, WINDOW)
            .expect("a read starting exactly at the live floor stays legal");
        let first = values.to_float32().expect("live tail to_float32")[0];
        assert!(
            (first - (FIX_TOTAL - WINDOW + 1) as f32).abs() < 1e-3,
            "the live tail must return the written V[{}] = {}, got {first}",
            FIX_TOTAL - WINDOW,
            FIX_TOTAL - WINDOW + 1
        );
    }

    /// CONTROL for the live-tail guard: the two shapes it must never refuse.
    ///
    /// (1) A full-attention group. `sliding_window == 0` has no floor at all
    /// and the outer `if` must short-circuit, or every non-sliding paged model
    /// loses its host read.
    ///
    /// (2) gemma4 cold-tier sliding capture, which reads for PERSISTENCE and
    /// legitimately starts at position 0: `read_sliding_groups_at` computes
    /// `live_tokens = min(boundary, sliding_window)` then
    /// `start = boundary - live_tokens`, so `start == 0` whenever
    /// `boundary <= sliding_window`. It is not refused because it never asks
    /// for a retired range -- its own decline,
    /// `recorded.saturating_sub(start) > sliding_window -> Ok(None)`, is
    /// algebraically the same rule as `start < recorded - sliding_window`.
    /// Replaying its arithmetic over 729 (window, recorded, boundary) triples
    /// accepted 79 ranges and 0 of them violate the live-tail rule. Reading a
    /// retired range to persist it would be a legitimate intent, but no caller
    /// has it: the only candidate declines instead. So the refusal is blanket,
    /// and a persistence reader -- which must check block ids against the
    /// reserved null id rather than hand back undefined bytes -- stays unbuilt
    /// until something needs it.
    ///
    /// Window `FIX_TOTAL` reproduces (2): prune's cutoff saturates to 0 so
    /// nothing is retired, and the floor is 0, so the position-0 read lands on
    /// real data.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_live_tail_guard_spares_full_groups_and_the_cold_capture_shape() {
        const WINDOW: u32 = 16;

        let Some(fixture) = build_sliding_prefill_fixture(0).expect("full fixture") else {
            eprintln!("skipping live-tail control test: Metal GPU not available");
            return;
        };
        let mut full = fixture.adapter;
        full.read_kv_range(0, 0, WINDOW)
            .expect("a full group has no live floor: a position-0 read stays legal");
        full.read_kv_range(0, 0, FIX_TOTAL)
            .expect("a full group keeps the whole-context host read");

        // Cold-capture shape: recorded <= window, so nothing was retired and
        // `start = 0` is inside the live window by construction.
        let Some(fixture) = build_sliding_prefill_fixture(FIX_TOTAL).expect("wide-window fixture")
        else {
            eprintln!("skipping live-tail control test: Metal GPU not available");
            return;
        };
        let mut unpruned = fixture.adapter;
        assert_eq!(
            unpruned.current_token_count().saturating_sub(FIX_TOTAL),
            0,
            "with window == recorded the live floor must be 0"
        );
        let (_k, values) = unpruned
            .read_kv_range(0, 0, FIX_TOTAL)
            .expect("the cold-capture shape reads from position 0 by design");
        let first = values.to_float32().expect("cold capture to_float32")[0];
        assert!(
            (first - 1.0).abs() < 1e-3,
            "position 0 must return the written V[0] = 1, not null-block bytes, got {first}"
        );
    }

    /// `new_sliding` must refuse a window it cannot carry to the kernel.
    ///
    /// Six paged dispatch sites pass `self.sliding_window as i32`, and
    /// `mlx_paged_ops.cpp` rejects a negative window
    /// ("must be >= 0 (use 0 to disable the sliding mask)"). A window in
    /// `[2^31, 2^32-1]` survives every u32-shaped guard upstream and wraps to
    /// a negative i32 at the FFI boundary; on the kernel route that is a clean
    /// native error, but on a `create_causal_mask` route a negative width
    /// masks EVERY key (measured against real MLX: 0 of 96 cells kept vs 68
    /// causal) and the fused SDPA then returns the finite, plausible-looking
    /// uniform mean of all V rows -- no NaN, no error. Refusing at
    /// construction makes the six casts provably non-negative instead.
    ///
    /// Mutation caught: deleting the `i32::try_from` arm accepts 2^31 and
    /// 2^32-1.
    #[test]
    fn new_sliding_refuses_a_window_that_cannot_reach_the_kernels_i32_slot() {
        const BLOCK: u32 = 16;
        const NUM_BLOCKS: u32 = 16;
        // Same pool geometry as `build_sliding_prefill_fixture`, which is known
        // to construct on this machine -- a config that failed to build a pool
        // would make this test skip and pass for the wrong reason.
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: BLOCK,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            NUM_BLOCKS,
            NUM_BLOCKS,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(p) => Arc::new(p),
            // Skip only for an absent GPU, the same specific string the rest of
            // this module matches on. The comment above says a pool failure
            // would make this test "pass for the wrong reason" -- a blanket skip
            // is exactly how that happens, so match the reason rather than
            // trusting the geometry.
            Err(e) if e.to_string().contains("Metal GPU not available") => {
                eprintln!("skipping new_sliding i32-window test: {e}");
                return;
            }
            Err(e) => panic!("pool construction failed for a non-GPU reason: {e}"),
        };
        let new_sliding = |window: u32| {
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(
                NUM_BLOCKS, NUM_BLOCKS, BLOCK,
            )));
            PagedKVCacheAdapter::new_sliding(allocator, Arc::clone(&pool), BLOCK, window, 128)
        };

        for window in [1u32 << 31, u32::MAX] {
            let refused = match new_sliding(window) {
                Ok(_) => {
                    panic!("sliding_window {window} wraps to a negative i32 and must be refused")
                }
                Err(e) => e,
            };
            assert!(
                refused.contains("i32") && refused.contains(&window.to_string()),
                "the refusal must name i32 and the offending value, got: {refused}"
            );
        }

        // CONTROL: every window a real checkpoint can carry stays accepted,
        // including the exact i32 boundary. Tightening this to a
        // context-derived bound would be wrong -- a window larger than the
        // context is legal and must stay representable.
        for window in [1u32, 512, 1024, 2048, i32::MAX as u32] {
            new_sliding(window)
                .unwrap_or_else(|e| panic!("sliding_window {window} must stay accepted, got: {e}"));
        }
        // And the pre-existing zero refusal keeps its own wording.
        let refused = match new_sliding(0) {
            Ok(_) => panic!("a zero window is not a sliding group"),
            Err(e) => e,
        };
        assert!(
            refused.contains("must be positive"),
            "the zero refusal must keep its wording, got: {refused}"
        );
    }

    /// After pruning, no route may read a position backed by the null block.
    ///
    /// `prune_sliding_window_for` documents that it relies on the attention
    /// mask to "mask every placeholder position before dereferencing its
    /// K/V", and `null_block` documents that "the paged attention mask
    /// guarantees placeholder positions are outside the live window". Window
    /// 0 broke that stated invariant. This pins it as a property of the mask
    /// rather than of the driver: every position whose block is the null
    /// block must be masked out for every query row.
    ///
    /// The pool is `StorageModePrivate` and explicitly not zeroed, so a
    /// dereference there is formally undefined. This test deliberately does
    /// NOT assert on the bytes -- they happen to read back as zeros on this
    /// machine, which would make a value-based test pass for the wrong
    /// reason. It asserts the placeholders are never reached at all.
    #[cfg(target_os = "macos")]
    #[test]
    fn pruned_null_block_positions_are_masked_out_for_every_query_row() {
        const WINDOW: u32 = 16;
        let Some(fixture) = build_sliding_prefill_fixture(WINDOW).expect("sliding fixture") else {
            eprintln!("skipping null-block masking test: Metal GPU not available");
            return;
        };
        let adapter = fixture.adapter;
        let null_id = fixture.null_block_id;
        assert_ne!(null_id, u32::MAX, "a sliding adapter reserves a null block");

        // Which logical positions are backed by the null placeholder.
        let table = adapter.block_table_for(7).expect("request table");
        let mut placeholder_positions = Vec::new();
        for (logical_block, entry) in table.blocks().iter().enumerate() {
            if entry.block_id == null_id {
                let base = logical_block as u32 * FIX_BLOCK_SIZE;
                for off in 0..FIX_BLOCK_SIZE {
                    let pos = base + off;
                    if pos < FIX_TOTAL {
                        placeholder_positions.push(pos);
                    }
                }
            }
        }
        assert!(
            !placeholder_positions.is_empty(),
            "prune must have retired at least one block onto the null placeholder, \
             or this test proves nothing"
        );

        // The keep-mask the fixed dense routes build, read back as bools.
        let mask = mlx_core::array::mask::create_causal_mask(
            FIX_CHUNK_LEN as i32,
            Some(FIX_PREFIX_LEN as i32),
            Some(WINDOW as i32),
        )
        .expect("windowed keep-mask");
        let keep = mask.to_float32().expect("mask to_float32");
        let total = FIX_TOTAL as usize;

        for row in 0..FIX_CHUNK_LEN as usize {
            for &pos in &placeholder_positions {
                let kept = keep[row * total + pos as usize] != 0.0;
                assert!(
                    !kept,
                    "query row {row} (abs pos {}) keeps position {pos}, which is backed \
                     by the never-written null block {null_id}. Reading it is undefined: \
                     the pool is StorageModePrivate and not zeroed.",
                    FIX_PREFIX_LEN as usize + row
                );
            }
        }
    }

    /// CONTROL: a FULL (non-windowed) adapter must be untouched.
    ///
    /// Regressing full attention to fix sliding would be a far worse trade
    /// than the bug. A global group's window is 0, which must mean "full
    /// causal" everywhere: the kernel routes pass 0 to the Metal kernel as
    /// the no-mask sentinel, and the dense routes must keep the fused causal
    /// kernel with NO explicit mask -- MLX dispatches a different kernel when
    /// a mask is present, with a different BF16 reduction order, and
    /// paged-vs-flat parity depends on that kernel not moving.
    #[cfg(target_os = "macos")]
    #[test]
    fn full_attention_prefill_routes_are_unaffected_by_the_window_plumbing() {
        let Some(fixture) = build_sliding_prefill_fixture(0).expect("full fixture") else {
            eprintln!("skipping full-attention control: Metal GPU not available");
            return;
        };
        let mut adapter = fixture.adapter;
        assert_eq!(
            adapter.sliding_window(),
            0,
            "the control fixture must be a full-attention adapter"
        );

        let reference = windowed_reference(0);
        let scale = 1.0_f32 / (FIX_HEAD_SIZE as f32).sqrt();

        let q3 = MxArray::zeros(
            &[FIX_CHUNK_LEN as i64, FIX_NUM_Q_HEADS, FIX_HEAD_SIZE],
            Some(DType::Float16),
        )
        .expect("q zeros");
        q3.eval();
        let read_thd_head0 = |out: &MxArray| -> Vec<f32> {
            let values = out.to_float32().expect("output to_float32");
            (0..FIX_CHUNK_LEN as usize)
                .map(|t| values[t * FIX_NUM_Q_HEADS as usize * FIX_HEAD_SIZE as usize])
                .collect()
        };

        let varlen = adapter
            .gather_kv_for_prefill_chunk_varlen(0, &q3, FIX_PREFIX_LEN, scale)
            .map(|o| read_thd_head0(&o))
            .expect("full-attention varlen prefill");
        let legacy = adapter
            .gather_kv_for_prefill_chunk(0, &q3, FIX_PREFIX_LEN, scale)
            .map(|o| read_thd_head0(&o))
            .expect("full-attention legacy prefill");

        // Dense route: window 0 => no explicit mask, fused causal kernel.
        let (keys, values) = adapter
            .gather_kv_for_prefill_sdpa(0, FIX_TOTAL)
            .expect("dense gather");
        let q4 = MxArray::zeros(
            &[1, FIX_NUM_Q_HEADS, FIX_CHUNK_LEN as i64, FIX_HEAD_SIZE],
            Some(DType::Float16),
        )
        .expect("q zeros");
        q4.eval();
        let dense = mlx_core::array::attention::scaled_dot_product_attention_causal(
            &q4, &keys, &values, 1.0,
        )
        .map(|o| read_bhtd_head0(&o))
        .expect("full-attention dense SDPA");

        for i in 0..FIX_CHUNK_LEN as usize {
            for (label, got) in [
                ("varlen", varlen[i]),
                ("legacy", legacy[i]),
                ("dense", dense[i]),
            ] {
                assert!(
                    (got - reference[i]).abs() < 0.05,
                    "full-attention {label} token {i} (abs pos {}): got {got}, \
                     full-causal reference {}. A non-windowed group must attend its \
                     entire causal context.",
                    FIX_PREFIX_LEN as usize + i,
                    reference[i]
                );
            }
        }
    }

    /// A turn that fails after `paged_prefill_attention` built its graph
    /// leaves the held workspace lazy on that graph; every reset must drop it
    /// so the next launch does not evaluate the abandoned turn. Mutation WS1:
    /// `release_request` keeps the workspace -> red.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_reset_drops_the_held_prefill_workspace() {
        if mlx_core::test_support::paged_prefill_unsupported(
            "a_reset_drops_the_held_prefill_workspace",
        ) {
            return;
        }
        const ROWS: usize = 16;
        const KV_HEADS: usize = 2;
        const QUERY_HEADS: usize = 8;
        const DIM: usize = 128;
        let new_adapter = || {
            let cfg = mlx_paged_attn::PagedAttentionConfig {
                block_size: 16,
                num_kv_heads: KV_HEADS as u32,
                head_size: DIM as u32,
                num_layers: 1,
                gpu_memory_mb: 256,
                max_seq_len: Some(64),
                max_batch_size: Some(1),
            };
            match mlx_paged_attn::LayerKVPool::new(
                cfg,
                4,
                4,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            ) {
                Ok(pool) => {
                    let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 16)));
                    Some(PagedKVCacheAdapter::new(allocator, Arc::new(pool), 16).unwrap())
                }
                Err(error) => {
                    eprintln!("skipping prefill workspace reset: {error}");
                    None
                }
            }
        };
        let bf16 = |salt: usize, heads: usize| {
            let data = (0..ROWS * heads * DIM)
                .map(|i| ((i * 7 + salt * 31) % 23) as f32 / 16.0 - 0.7)
                .collect::<Vec<_>>();
            MxArray::from_float32(&data, &[ROWS as i64, heads as i64, DIM as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };
        let launch = |adapter: &mut PagedKVCacheAdapter, seq_id: u32, salt: usize| {
            adapter.reset_for_new_request(seq_id).unwrap();
            adapter.allocate_suffix_blocks(ROWS as u32).unwrap();
            adapter
                .record_tokens(&(0..ROWS as u32).collect::<Vec<_>>())
                .unwrap();
            adapter
                .update_keys_values_native(0, &bf16(salt, KV_HEADS), &bf16(salt + 1, KV_HEADS), 0)
                .unwrap();
            let attention = adapter
                .paged_prefill_attention(
                    0,
                    &bf16(salt + 2, QUERY_HEADS),
                    0,
                    mlx_paged_attn::prefill_plan::Pass::Prefill,
                    1.0 / (DIM as f32).sqrt(),
                )
                .unwrap();
            assert!(adapter.has_prefill_workspace_for_test());
            attention
        };
        let Some(mut fresh) = new_adapter() else {
            return;
        };
        let reference = launch(&mut fresh, 1, 5).to_float32().unwrap().to_vec();
        let Some(mut adapter) = new_adapter() else {
            return;
        };

        drop(launch(&mut adapter, 1, 40));
        adapter.release_request().unwrap();
        assert!(
            !adapter.has_prefill_workspace_for_test(),
            "release_request kept the workspace of the abandoned launch"
        );

        drop(launch(&mut adapter, 2, 40));
        adapter.release_request_and_purge_prefix_cache().unwrap();
        assert!(
            !adapter.has_prefill_workspace_for_test(),
            "release_request_and_purge_prefix_cache kept the workspace"
        );

        drop(launch(&mut adapter, 3, 40));
        adapter.clear_native_graph_state();
        assert!(
            !adapter.has_prefill_workspace_for_test(),
            "clear_native_graph_state kept the workspace"
        );

        let reused = launch(&mut adapter, 4, 5).to_float32().unwrap().to_vec();
        assert_eq!(reused, reference, "a launch on reused blocks drifted");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_k2_bf16_prefill_gather_matches_host_with_lazy_suffix() {
        const TOKENS: usize = 33;
        const HEADS: usize = 8;
        const DIM: usize = 128;
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 16,
            num_kv_heads: HEADS as u32,
            head_size: DIM as u32,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) => {
                eprintln!("skipping K2 BF16 prefill gather: {error}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 16)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 16).unwrap();
        adapter.reset_for_new_request(11).unwrap();
        adapter.allocate_suffix_blocks(TOKENS as u32).unwrap();
        let token_ids: Vec<u32> = (0..TOKENS as u32).collect();
        let key_at = |token: usize, head: usize, dim: usize| {
            ((token * 17 + head * 3 + dim % 7) % 64) as f32 / 8.0
        };
        let value_at = |token: usize, head: usize, dim: usize| {
            ((token * 7 + head * 13 + dim) % 61) as f32 / 8.0
        };
        for (start, end) in [(0usize, 17usize), (17, TOKENS)] {
            adapter.record_tokens(&token_ids[start..end]).unwrap();
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for token in start..end {
                for head in 0..HEADS {
                    for dim in 0..DIM {
                        keys.push(key_at(token, head, dim));
                        values.push(value_at(token, head, dim));
                    }
                }
            }
            let shape = [(end - start) as i64, HEADS as i64, DIM as i64];
            let keys = MxArray::from_float32(&keys, &shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let values = MxArray::from_float32(&values, &shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            adapter
                .update_keys_values_native(0, &keys, &values, start as u32)
                .unwrap();
        }
        let (graph_k, graph_v) = adapter
            .gather_kv_for_prefill_sdpa(0, TOKENS as u32)
            .unwrap();
        for array in [&graph_k, &graph_v] {
            assert_eq!(
                array.shape().unwrap().as_ref(),
                &[1, HEADS as i64, TOKENS as i64, DIM as i64]
            );
            assert_eq!(array.dtype().unwrap(), DType::BFloat16);
        }
        let graph_k = graph_k.to_float32().unwrap();
        let graph_v = graph_v.to_float32().unwrap();
        let (host_k, host_v) = adapter.read_kv_range(0, 0, TOKENS as u32).unwrap();
        let host_k = host_k.to_float32().unwrap();
        let host_v = host_v.to_float32().unwrap();
        assert_eq!(graph_k.as_ref(), host_k.as_ref());
        assert_eq!(graph_v.as_ref(), host_v.as_ref());
        for head in 0..HEADS {
            for token in 0..TOKENS {
                for dim in 0..DIM {
                    let index = (head * TOKENS + token) * DIM + dim;
                    assert_eq!(graph_k[index], key_at(token, head, dim));
                    assert_eq!(graph_v[index], value_at(token, head, dim));
                }
            }
        }
        assert_eq!(adapter.current_token_count(), TOKENS as u32);
    }

    /// The strict entry takes only the most recently recorded suffix; the
    /// recorded entry takes any chunk inside `floor..recorded`, never below
    /// the floor or past the recorded tokens (a layer-major prefill records
    /// every window first and writes each at its own base).
    #[cfg(target_os = "macos")]
    #[test]
    fn recorded_write_entry_takes_inner_chunks_above_the_floor() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(e) => {
                eprintln!("skipping recorded_write_entry_takes_inner_chunks_above_the_floor: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(11).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let rows = |seed: f32| {
            let bits: Vec<u16> = (0..4 * 64)
                .map(|i| f16::from_f32(seed + (i / 64) as f32).to_bits())
                .collect();
            MxArray::from_float16(&bits, &[4, 1, 64]).expect("rows")
        };
        let (k, v) = (rows(1.), rows(11.));
        match adapter.update_keys_values_native_recorded(0, &k, &v, 0, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping recorded_write_entry_takes_inner_chunks_above_the_floor: {e}");
                return;
            }
            Err(e) => panic!("the first window of a recorded prompt: {e}"),
        }
        let strict = adapter.update_keys_values_native(0, &k, &v, 0).unwrap_err();
        assert!(
            strict.contains("most recently recorded"),
            "the strict entry refuses a chunk below the suffix: {strict}"
        );
        adapter.update_keys_values_native(0, &k, &v, 4).unwrap();
        adapter
            .update_keys_values_native_recorded(1, &k, &v, 4, 0)
            .unwrap();
        let below = adapter
            .update_keys_values_native_recorded(1, &k, &v, 2, 4)
            .unwrap_err();
        assert!(
            below.contains("outside the recorded range 4..8"),
            "a chunk below the floor reaches the committed prefix: {below}"
        );
        let past = adapter
            .update_keys_values_native_recorded(1, &k, &v, 6, 0)
            .unwrap_err();
        assert!(
            past.contains("outside the recorded range 0..8"),
            "a chunk past the recorded tokens: {past}"
        );
        adapter.eval_pending_pool_writes().unwrap();
        adapter
            .update_keys_values_native_recorded(1, &k, &v, 0, 0)
            .unwrap();
        adapter.eval_pending_pool_writes().unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_prefill_sdpa_preserves_layout_and_native_dependency() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(e) => {
                eprintln!(
                    "skipping test_gather_kv_for_prefill_sdpa_preserves_layout_and_native_dependency: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(11).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();

        let mut k_bits = Vec::with_capacity(4 * 64);
        let mut v_bits = Vec::with_capacity(4 * 64);
        for token_idx in 0..4 {
            k_bits.extend(std::iter::repeat_n(
                f16::from_f32((token_idx + 1) as f32).to_bits(),
                64,
            ));
            v_bits.extend(std::iter::repeat_n(
                f16::from_f32((token_idx + 11) as f32).to_bits(),
                64,
            ));
        }
        let k = MxArray::from_float16(&k_bits, &[4, 1, 64]).expect("K input");
        let v = MxArray::from_float16(&v_bits, &[4, 1, 64]).expect("V input");
        // Keep the write lazy. The gather must consume the dependency-carrying
        // native pool arrays rather than wrapping raw physical buffers.
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_gather_kv_for_prefill_sdpa_preserves_layout_and_native_dependency: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected native write failure: {e}"),
        }

        let (gathered_k, gathered_v) = adapter
            .gather_kv_for_prefill_sdpa(0, 4)
            .expect("graph-native SDPA gather");
        for array in [&gathered_k, &gathered_v] {
            assert_eq!(array.ndim().unwrap(), 4);
            assert_eq!(array.shape_at(0).unwrap(), 1);
            assert_eq!(array.shape_at(1).unwrap(), 1);
            assert_eq!(array.shape_at(2).unwrap(), 4);
            assert_eq!(array.shape_at(3).unwrap(), 64);
            assert_eq!(array.dtype().unwrap(), DType::Float16);
        }

        let gathered_k = gathered_k.to_float32().expect("gathered K values");
        let gathered_v = gathered_v.to_float32().expect("gathered V values");
        for token_idx in 0..4 {
            let base = token_idx * 64;
            assert!((gathered_k[base] - (token_idx + 1) as f32).abs() < 0.01);
            assert!((gathered_v[base] - (token_idx + 11) as f32).abs() < 0.01);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_compute_routes_preserve_cached_prefix_authority_and_failed_gather_is_neutral() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(e) => {
                eprintln!(
                    "skipping test_compute_routes_preserve_cached_prefix_authority_and_failed_gather_is_neutral: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter =
            PagedKVCacheAdapter::new(Arc::clone(&allocator), pool, 8).expect("adapter");

        // Publish one fully initialized block, then attach it as an actual
        // cross-request cache hit. The second request adds one token in a
        // fresh suffix block so both cached and request-owned authority are
        // represented in the snapshot below.
        let cached_tokens: Vec<u32> = (1..=8).collect();
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&cached_tokens).unwrap();
        let k = MxArray::zeros(&[8, 1, 64], Some(DType::Float16)).expect("K zeros");
        let v = MxArray::ones(&[8, 1, 64], Some(DType::Float16)).expect("V ones");
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_compute_routes_preserve_cached_prefix_authority_and_failed_gather_is_neutral: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected initial native write failure: {e}"),
        }
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 1);
        adapter.release_request().unwrap();

        let prompt_tokens: Vec<u32> = (1..=9).collect();
        adapter.reset_for_new_request(2).unwrap();
        let hit = adapter
            .find_cached_prefix(&prompt_tokens, &[], 0, false)
            .expect("cached prefix lookup");
        assert_eq!(hit.cached_token_count, 8);
        assert_eq!(hit.blocks.len(), 1);
        assert!(Arc::ptr_eq(
            &hit.blocks[0],
            &adapter.block_table().unwrap().blocks()[0]
        ));
        adapter
            .allocate_suffix_blocks(prompt_tokens.len() as u32)
            .unwrap();
        adapter.record_tokens(&prompt_tokens[8..]).unwrap();
        let tail_k = MxArray::zeros(&[1, 1, 64], Some(DType::Float16)).expect("tail K zeros");
        let tail_v = MxArray::ones(&[1, 1, 64], Some(DType::Float16)).expect("tail V ones");
        adapter
            .update_keys_values_native(0, &tail_k, &tail_v, 8)
            .expect("tail native write");
        drop(hit);

        let authority_snapshot = |adapter: &PagedKVCacheAdapter| {
            let table = adapter.block_table().expect("active block table");
            (
                adapter.cached_token_count(),
                adapter.current_token_count(),
                adapter.request_tokens().to_vec(),
                table
                    .blocks()
                    .iter()
                    .map(|block| {
                        (
                            block.block_id,
                            Arc::as_ptr(block) as usize,
                            block.get_ref_count(),
                        )
                    })
                    .collect::<Vec<_>>(),
                allocator.lock().unwrap().num_free_blocks(),
            )
        };
        let authority_before = authority_snapshot(&adapter);
        assert_eq!(authority_before.0, 8, "cached boundary must be one block");
        assert_eq!(authority_before.1, 9);

        // This is the deterministic pre-graph failure seam: the route asks
        // for one more context token than the adapter has recorded. A router
        // may recover by selecting paged attention, so the failed gather must
        // not change logical cache ownership, block identity, or boundaries.
        let gather_error = adapter
            .gather_kv_for_prefill_sdpa(0, 10)
            .err()
            .expect("over-recorded gather must fail");
        assert!(
            gather_error.contains("recorded token count 9"),
            "{gather_error}"
        );
        assert_eq!(authority_snapshot(&adapter), authority_before);

        let (gathered_k, gathered_v) = adapter
            .gather_kv_for_prefill_sdpa(0, 9)
            .expect("graph-native SDPA gather after rejected attempt");
        let gathered_k = gathered_k.to_float32().expect("gathered K values");
        let gathered_v = gathered_v.to_float32().expect("gathered V values");
        assert!(gathered_k.iter().all(|value| value.abs() < 0.01));
        assert!(gathered_v.iter().all(|value| (*value - 1.0).abs() < 0.01));
        assert_eq!(authority_snapshot(&adapter), authority_before);

        let q = MxArray::zeros(&[1, 2, 64], Some(DType::Float16)).expect("Q zeros");
        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let paged = adapter
            .gather_kv_for_decode_graph(0, &q, scale, 1.0)
            .expect("paged graph fallback after rejected gather");
        let paged = paged.to_float32().expect("paged output values");
        assert!(paged.iter().all(|value| (*value - 1.0).abs() < 0.05));
        assert_eq!(authority_snapshot(&adapter), authority_before);

        adapter.release_request().unwrap();
    }

    /// **BF16 numerical correctness on Metal.** Production Qwen3.5 runs in
    /// BF16, so the gather path must route through the
    /// `paged_attention_bfloat16_t_cache_bfloat16_t_*` kernel rather than
    /// silently reinterpreting BF16 cache bytes through `(half, half)`.
    ///
    /// Setup: Q = zeros (BF16), K = zeros (BF16), V = ones (BF16). With
    /// scores = Q·K = 0 and softcap = 1 (no-op), softmax over a uniform
    /// score vector gives weights `1/N` for each of the `N = num_tokens`
    /// context positions. The attention output reduces to
    /// `sum_i (1/N) * V[i] = 1.0` — exact for any N within numeric BF16
    /// precision. The misrouted path (BF16 cache bytes read through `half`
    /// instantiation) would instead read BF16 1.0 (`0x3F80`) as half ≈
    /// `1.875`, so the test distinguishes correct routing from misroute by
    /// a wide margin.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_gather_kv_for_decode_bf16_numerical_correctness() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_gather_kv_for_decode_bf16_numerical_correctness: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(99).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[10, 20, 30, 40]).unwrap();

        // K = zeros, V = ones — both BF16. The gather kernel attends over
        // 4 context positions; with Q · K = 0 and softcap = 1, the softmax
        // is uniform and the output is the mean of V along the context
        // dimension == 1.0.
        let k = MxArray::zeros(&[4, 1, 64], Some(DType::BFloat16)).expect("k zeros");
        let v = MxArray::ones(&[4, 1, 64], Some(DType::BFloat16)).expect("v ones");
        k.eval();
        v.eval();
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_decode_bf16_numerical_correctness: {e}");
                return;
            }
            Err(e) => {
                panic!("unexpected error from update_keys_values_native (BF16): {e}");
            }
        }

        // BF16 query of zeros — io_dtype must equal cache_dtype (BF16).
        let q = MxArray::zeros(&[1, 1, 64], Some(DType::BFloat16)).expect("q zeros");
        q.eval();

        let scale = 1.0_f32 / (64.0_f32).sqrt();
        let out = match adapter.gather_kv_for_decode_graph(0, &q, scale, 1.0) {
            Ok(arr) => arr,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_gather_kv_for_decode_bf16_numerical_correctness: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from gather_kv_for_decode_graph (BF16): {e}"),
        };

        // The zero-copy output view preserves the BF16 io dtype.
        assert_eq!(out.ndim().unwrap(), 3, "output must be 3-D");
        assert_eq!(out.shape_at(0).unwrap(), 1);
        assert_eq!(out.shape_at(1).unwrap(), 1);
        assert_eq!(out.shape_at(2).unwrap(), 64);
        assert_eq!(out.dtype().unwrap(), DType::BFloat16);

        // The misrouted path (BF16 cache → half kernel) would produce
        // ~1.875 per element (half(0x3F80) = 1.875). Correct routing
        // produces 1.0 exactly. Any value below 1.5 is unambiguously the
        // correct route.
        let mut max_diff = 0.0_f32;
        let out_f32 = out.astype(DType::Float32).expect("astype f32");
        out_f32.eval();
        for i in 0..64 {
            let v = out_f32
                .item_at_float32(i)
                .unwrap_or_else(|e| panic!("item_at_float32({i}): {e}"));
            // 1.0 with BF16 round-trip + accumulator noise is ≤ 0.05 off.
            let diff = (v - 1.0_f32).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            // Hard upper bound that still rejects the misroute (1.875).
            assert!(
                v < 1.5,
                "output[{i}] = {v} suggests misrouted (half, half) kernel — \
                 BF16 cache bytes were reinterpreted as half. Expected ~1.0."
            );
        }
        assert!(
            max_diff < 0.05,
            "max diff vs 1.0 = {max_diff} exceeds BF16 rounding tolerance — \
             possible kernel misroute"
        );
    }

    // ------------------------ read_kv_range ------------------------
    //
    // CPU-only error-path tests use `maybe_adapter` which gracefully skips on
    // no-Metal hosts. The Metal happy-path test below allocates a real
    // `LayerKVPool` and skips when Metal is unavailable.

    /// `read_kv_range` must reject calls before any request is active.
    #[test]
    fn test_read_kv_range_no_active_request() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_read_kv_range_no_active_request: Metal unavailable");
            return;
        };
        let res = adapter.read_kv_range(0, 0, 1);
        assert!(res.is_err(), "expected error before reset_for_new_request");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("reset_for_new_request"),
            "error must mention missing request, got: {msg}"
        );
    }

    /// Out-of-range layer index must error.
    #[test]
    fn test_read_kv_range_layer_out_of_bounds() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_read_kv_range_layer_out_of_bounds: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4]).unwrap();
        // Pool has num_layers = 2 (validation_test_config); 99 is far out of range.
        let res = adapter.read_kv_range(99, 0, 1);
        assert!(res.is_err(), "expected layer_idx OOB error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("layer_idx") || msg.contains("out of range"),
            "error must mention layer_idx, got: {msg}"
        );
    }

    /// Range exceeding recorded token count must error rather than reading
    /// uninitialized cache slots.
    #[test]
    fn test_read_kv_range_exceeds_recorded() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_read_kv_range_exceeds_recorded: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3]).unwrap();
        // Try to read 4 tokens [0, 4); only 3 recorded.
        let res = adapter.read_kv_range(0, 0, 4);
        assert!(res.is_err(), "expected out-of-range error");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("exceeds") || msg.contains("recorded"),
            "error must mention recorded token count, got: {msg}"
        );
    }

    /// `read_kv_range` with `num_tokens == 0` must reject — calling the
    /// kernel-free path with an empty range is still a programming bug.
    #[test]
    fn test_read_kv_range_zero_tokens() {
        let Some(mut adapter) = maybe_adapter(new_allocator(8, 4), 4) else {
            eprintln!("skipping test_read_kv_range_zero_tokens: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();
        adapter.allocate_suffix_blocks(4).unwrap();
        adapter.record_tokens(&[1, 2]).unwrap();
        let res = adapter.read_kv_range(0, 0, 0);
        assert!(res.is_err(), "expected num_tokens == 0 rejection");
    }

    /// **Metal happy path**: write 8 tokens via `update_keys_values`, then
    /// read positions [0, 4) via `read_kv_range`. Asserts shape and (since
    /// V was filled with ones) that the readback also returns ones for the
    /// V tensor — round-trip correctness check on the host-side gather
    /// math. Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_read_kv_range_round_trip_bf16() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            4,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_read_kv_range_round_trip_bf16: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();

        // Write 8 tokens: K = zeros, V = ones (BFloat16). The cache layout
        // is identical for K and V at the byte level for V (no x split), so
        // round-tripping `1.0` through V is a tight regression on the host
        // gather math. K = zeros also round-trips trivially; the goal is
        // shape + finite-value sanity for K and value-correctness for V.
        let k = MxArray::zeros(&[8, 1, 64], Some(DType::BFloat16)).expect("k zeros");
        let v = MxArray::ones(&[8, 1, 64], Some(DType::BFloat16)).expect("v ones");
        k.eval();
        v.eval();
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_read_kv_range_round_trip_bf16: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }

        let (k_out, v_out) = match adapter.read_kv_range(0, 0, 4) {
            Ok(t) => t,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_read_kv_range_round_trip_bf16: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from read_kv_range: {e}"),
        };

        // Shape: [1, num_kv_heads=1, num_tokens=4, head_size=64].
        assert_eq!(k_out.ndim().unwrap(), 4);
        assert_eq!(k_out.shape_at(0).unwrap(), 1);
        assert_eq!(k_out.shape_at(1).unwrap(), 1);
        assert_eq!(k_out.shape_at(2).unwrap(), 4);
        assert_eq!(k_out.shape_at(3).unwrap(), 64);
        assert_eq!(k_out.dtype().unwrap(), DType::BFloat16);
        assert_eq!(v_out.ndim().unwrap(), 4);
        assert_eq!(v_out.shape_at(2).unwrap(), 4);
        assert_eq!(v_out.shape_at(3).unwrap(), 64);
        assert_eq!(v_out.dtype().unwrap(), DType::BFloat16);

        // V correctness: every element must be 1.0 (BF16 round-trip exact).
        // Materialize via astype(Float32) for elementwise inspection.
        let v_f32 = v_out
            .astype(DType::Float32)
            .expect("astype f32 on V")
            .reshape(&[4 * 64])
            .expect("flatten V");
        v_f32.eval();
        for i in 0..(4 * 64) {
            let elem = v_f32
                .item_at_float32(i)
                .unwrap_or_else(|e| panic!("item_at_float32({i}): {e}"));
            assert!(
                (elem - 1.0_f32).abs() < 0.01,
                "V[{i}] = {elem}, expected 1.0 (BF16 round-trip; failure indicates host \
                 gather math bug)"
            );
        }

        // K correctness: every element must be 0.0.
        let k_f32 = k_out
            .astype(DType::Float32)
            .expect("astype f32 on K")
            .reshape(&[4 * 64])
            .expect("flatten K");
        k_f32.eval();
        for i in 0..(4 * 64) {
            let elem = k_f32
                .item_at_float32(i)
                .unwrap_or_else(|e| panic!("item_at_float32({i}): {e}"));
            assert!(
                elem.abs() < 0.01,
                "K[{i}] = {elem}, expected 0.0 (initial K was zeros)"
            );
        }
    }

    /// **Growth happy path**: an adapter over a 4-block pool with a 16-block
    /// max grows on allocation exhaustion. Asserts the target arithmetic
    /// (`min(max, max(2*current, current+needed))`), that growth precedes
    /// eviction (a cache-only prefix block survives both grows), that
    /// post-grow writes land in the new buffers (round-trip via
    /// `read_kv_range`), and that the growth notifier fires once per grow
    /// with the new total bytes. Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_pool_grows_on_allocator_exhaustion_and_kv_roundtrips() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping test_pool_grows_on_allocator_exhaustion_and_kv_roundtrips: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        let notifications: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let notifications = Arc::clone(&notifications);
            adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notifications.lock().unwrap().push(bytes);
            })));
        }

        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.generation(), 0);

        // Request A writes 8 tokens (1 block), registers the full block in
        // the prefix cache, and releases — leaving exactly one evictable
        // cache-only block (refcount 1) plus 3 free blocks.
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let k = MxArray::from_bfloat16(&vec![0u16; 8 * 64], &[8, 1, 64]).expect("k zeros");
        let v = MxArray::from_bfloat16(&vec![0x3f80u16; 8 * 64], &[8, 1, 64]).expect("v ones");
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_pool_grows_on_allocator_exhaustion_and_kv_roundtrips: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 1);
        adapter.release_request().unwrap();
        {
            let allocator = allocator.lock().unwrap();
            assert_eq!(allocator.num_free_blocks(), 3);
            assert_eq!(allocator.num_evictable_blocks(), 1);
        }

        // Request B needs 5 blocks with 3 free + 1 evictable = 4 available:
        // growth must engage BEFORE any eviction, so request A's cached
        // block survives. The grow is sized by the shortfall (5 - 4 = 1), so
        // the doubling floor dominates: min(16, max(2*4, 4+1)) = 8 blocks.
        adapter.reset_for_new_request(8).unwrap();
        let allocated = adapter.allocate_suffix_blocks(40).unwrap();
        assert_eq!(allocated, 5);
        assert_eq!(pool.num_blocks(), 8, "pool must grow to 8 blocks");
        assert_eq!(pool.generation(), 1);
        {
            let allocator = allocator.lock().unwrap();
            assert_eq!(
                allocator.num_blocks(),
                8,
                "allocator must track the grown pool"
            );
            assert_eq!(
                allocator.num_evictable_blocks(),
                1,
                "grow must precede eviction: request A's cached block must survive"
            );
        }
        let notified = notifications.lock().unwrap().clone();
        assert_eq!(notified.len(), 1, "notifier must fire once per grow");
        assert_eq!(
            notified[0],
            pool.total_bytes(),
            "notifier receives the pool's new total bytes"
        );

        // Write all 40 tokens: V = 2.0. Round-trip: every element must read
        // back 2.0, proving the writes landed in the grown buffers.
        adapter
            .record_tokens(&(11..=50).collect::<Vec<u32>>())
            .unwrap();
        let k2 = MxArray::from_bfloat16(&vec![0u16; 40 * 64], &[40, 1, 64]).expect("k2 zeros");
        let v2 = MxArray::from_bfloat16(&vec![0x4000u16; 40 * 64], &[40, 1, 64]).expect("v2 twos");
        match adapter.update_keys_values_native(0, &k2, &v2, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_pool_grows_on_allocator_exhaustion_and_kv_roundtrips: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from second update_keys_values_native: {e}"),
        }

        let (_k_out, v_out) = match adapter.read_kv_range(0, 0, 40) {
            Ok(t) => t,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping test_pool_grows_on_allocator_exhaustion_and_kv_roundtrips: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from read_kv_range: {e}"),
        };
        let v_f32 = v_out
            .astype(DType::Float32)
            .expect("astype f32 on V")
            .reshape(&[40 * 64])
            .expect("flatten V");
        v_f32.eval();
        for i in 0..(40 * 64) {
            let elem = v_f32
                .item_at_float32(i)
                .unwrap_or_else(|e| panic!("item_at_float32({i}): {e}"));
            assert!(
                (elem - 2.0).abs() < 0.01,
                "V[{i}] = {elem}, expected 2.0 (post-grow write must land in the new buffers)"
            );
        }

        // Second exhaustion: current=8, needed=8, free+evictable=3 ->
        // shortfall 5, min(16, max(2*8, 8+5)) = 16, capped at the pool max.
        // The evictable cached block still survives.
        let allocated = adapter.allocate_suffix_blocks(64).unwrap();
        assert_eq!(allocated, 8);
        assert_eq!(pool.num_blocks(), 16, "second grow reaches the pool max");
        assert_eq!(pool.generation(), 2);
        {
            let allocator = allocator.lock().unwrap();
            assert_eq!(
                allocator.num_evictable_blocks(),
                1,
                "grow must still precede eviction after the second grow"
            );
        }
        let notified = notifications.lock().unwrap().clone();
        assert_eq!(notified.len(), 2, "notifier must fire once per grow");
        assert_eq!(notified[1], pool.total_bytes());
    }

    /// A runway pool with extent growth grows by whole extents of the
    /// shortfall over its FREE blocks, before `allocate` may evict a cached
    /// block, at prompt allocation and at decode: 4 blocks + one 3-block
    /// extent = 7, then 10. Mutations: count evictable blocks as available
    /// in `grow_shortfall` → red (pool 4, the cached block evicted); ignore
    /// `extent_growth_blocks` in `try_grow_pool` → red (pool 8, doubled).
    #[cfg(target_os = "macos")]
    #[test]
    fn extent_pool_grows_one_extent_before_evicting_cached_blocks() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping extent_pool_grows_one_extent_before_evicting_cached_blocks: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));

        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let k = MxArray::from_bfloat16(&vec![0u16; 8 * 64], &[8, 1, 64]).expect("k zeros");
        let v = MxArray::from_bfloat16(&vec![0x3f80u16; 8 * 64], &[8, 1, 64]).expect("v ones");
        match adapter.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!(
                    "skipping extent_pool_grows_one_extent_before_evicting_cached_blocks: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 1);
        adapter.release_request().unwrap();
        let evictable = || allocator.lock().unwrap().num_evictable_blocks();
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), 3);
        assert_eq!(evictable(), 1);

        adapter.reset_for_new_request(8).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(32).unwrap(), 4);
        assert_eq!(pool.num_blocks(), 7, "one extent past the free blocks");
        assert_eq!(evictable(), 1, "the cached block survives the grow");

        adapter
            .record_tokens(&(11..43).collect::<Vec<u32>>())
            .unwrap();
        assert_eq!(adapter.reserve_rows(24).unwrap(), 3);
        assert_eq!(pool.num_blocks(), 10, "decode grows one more extent");
        assert_eq!(evictable(), 1, "the cached block survives the decode grow");
    }

    /// Multi-extent jumps (`needed - free > extent`) reclaim dead evictable
    /// cache leaves before growing instead of jumping multiple extents;
    /// `pool_allocated_bytes()` includes the QSA index plane; and
    /// `native_path_commit_pool_arrays` selects `kv_mode == 4` for INT8 VT.
    #[cfg(target_os = "macos")]
    #[test]
    fn grow_shortfall_evicts_before_multi_extent_and_pool_bytes_include_index() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 2,
            head_size: 256,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(1024),
            max_batch_size: Some(2),
        };
        let layout = mlx_paged_attn::PageLayout {
            values_token_major: true,
            index_rows: 8,
            index_dimension: 128,
            ..mlx_paged_attn::PageLayout::default()
        };
        let pool = match mlx_paged_attn::LayerKVPool::new_with_layout(
            cfg,
            8,
            32,
            mlx_paged_attn::metal::MetalDtype::Int8,
            layout,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping grow_shortfall_evicts_before_multi_extent_and_pool_bytes_include_index: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(8, 32, 32)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 32)
            .expect("adapter");
        adapter.set_extent_growth(2);

        // `pool_allocated_bytes()` includes the QSA index plane (`pool.total_bytes()`).
        let kv_only = mlx_paged_attn::profile::bytes_per_block(
            2,
            2,
            256,
            32,
            mlx_paged_attn::metal::MetalDtype::Int8,
        )
        .unwrap()
            * 8;
        let allocated = adapter.pool_allocated_bytes().unwrap();
        assert_eq!(allocated, pool.total_bytes());
        assert!(
            allocated > kv_only,
            "pool_allocated_bytes ({allocated}) must include QSA index plane above kv_only ({kv_only})"
        );

        // `native_path_commit_pool_arrays` returns kv_mode == 4 for INT8 + values_token_major.
        let (_, _, _, _, kv_mode) = adapter.native_path_commit_pool_arrays(0).unwrap();
        assert_eq!(kv_mode, 4u32);
        assert!(
            adapter.native_fused_write_pool_arrays(0).is_err(),
            "native_fused_write_pool_arrays must stay restricted to KTM"
        );

        // Seed 6 evictable cached blocks + 2 free blocks (total 8, extent = 2).
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(6 * 32).unwrap();
        adapter
            .record_tokens(&(0..6 * 32u32).collect::<Vec<u32>>())
            .unwrap();
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 6);
        adapter.release_request().unwrap();
        {
            let guard = allocator.lock().unwrap();
            assert_eq!(guard.num_free_blocks(), 2);
            assert_eq!(guard.num_evictable_blocks(), 6);
            // Single-extent request (needed=4 -> free_shortfall=2 <= extent=2): preserves cache leaves.
            assert_eq!(adapter.grow_shortfall(&guard, 4), 2);
            // Multi-extent request (needed=9 -> free_shortfall=7 > extent=2): subtracts 6 evictable -> 1!
            assert_eq!(adapter.grow_shortfall(&guard, 9), 1);
            // Multi-extent request fitting free+evictable (needed=8): 0 growth needed!
            assert_eq!(adapter.grow_shortfall(&guard, 8), 0);
        }
    }

    /// Geometric extent growth authorizes pre-evict growth up to
    /// `extent_growth_max_step_blocks` so multi-extent bursts preserve warm
    /// cached prefix leaves, while jumps above `max_step_blocks` (or once at
    /// `max_num_blocks`) still subtract evictable leaves first.
    #[cfg(target_os = "macos")]
    #[test]
    fn geometric_pre_evict_growth_limit_preserves_cache_up_to_max_step_and_evicts_above() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 2,
            head_size: 256,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(2048),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            8,
            64,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping geometric_pre_evict_growth_limit_preserves_cache_up_to_max_step_and_evicts_above: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(8, 64, 32)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 32)
            .expect("adapter");
        assert_eq!(adapter.pre_evict_growth_limit_blocks(), None);
        adapter.set_extent_growth(2);
        assert_eq!(adapter.pre_evict_growth_limit_blocks(), Some(2));
        adapter.set_extent_growth_geometric(2, 16);
        assert_eq!(adapter.extent_growth_blocks(), Some(2));
        assert_eq!(adapter.pre_evict_growth_limit_blocks(), Some(16));

        // Seed 6 evictable cached blocks + 2 free blocks (total 8, max 64).
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(6 * 32).unwrap();
        adapter
            .record_tokens(&(0..6 * 32u32).collect::<Vec<u32>>())
            .unwrap();
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 6);
        adapter.release_request().unwrap();

        let guard = allocator.lock().unwrap();
        assert_eq!(guard.num_free_blocks(), 2);
        assert_eq!(guard.num_evictable_blocks(), 6);
        // Multi-extent burst within max_step (needed=9 -> free_shortfall=7 <= 16): preserves all 6 cached blocks.
        assert_eq!(adapter.grow_shortfall(&guard, 9), 7);
        // Exact max_step boundary (needed=18 -> free_shortfall=16 <= 16): still preserves cached blocks.
        assert_eq!(adapter.grow_shortfall(&guard, 18), 16);
        // Burst above max_step (needed=19 -> free_shortfall=17 > 16): subtracts 6 evictable -> 11.
        assert_eq!(adapter.grow_shortfall(&guard, 19), 11);
    }

    /// Geometric extent growth doubles in extent-aligned jumps (`4 -> 8 -> 16 -> 24`
    /// with `min_extent = 4, max_step_blocks = 8`), preserves `extent`-aligned shrink
    /// granularity, and steps down by halves to the linear extent when either the
    /// headroom probe or a `PoolAdmission` governor declines the larger geometric jump.
    #[cfg(target_os = "macos")]
    #[test]
    fn geometric_extent_growth_doubles_aligned_and_steps_down_on_decline() {
        let make_adapter = |initial: u32,
                            max_blocks: u32|
         -> Option<(
            Arc<Mutex<BlockAllocator>>,
            Arc<mlx_paged_attn::LayerKVPool>,
            PagedKVCacheAdapter,
        )> {
            let cfg = mlx_paged_attn::PagedAttentionConfig {
                block_size: 8,
                num_kv_heads: 1,
                head_size: 64,
                num_layers: 2,
                gpu_memory_mb: 256,
                max_seq_len: Some(max_blocks * 8),
                max_batch_size: Some(2),
            };
            let pool = match mlx_paged_attn::LayerKVPool::new(
                cfg,
                initial,
                max_blocks,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            ) {
                Ok(p) => Arc::new(p),
                Err(e) => {
                    eprintln!(
                        "skipping geometric_extent_growth_doubles_aligned_and_steps_down_on_decline: {e}"
                    );
                    return None;
                }
            };
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(initial, max_blocks, 8)));
            let adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
                .expect("adapter");
            Some((allocator, pool, adapter))
        };

        // 1. Unconstrained geometric progression with `min_extent = 4, max_step = 8`:
        //    4 -> +4 = 8 -> +8 = 16 -> +8 (capped by max_step) = 24.
        let Some((_alloc, pool, mut adapter)) = make_adapter(4, 32) else {
            return;
        };
        adapter.set_extent_growth_geometric(4, 8);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        assert!(adapter.try_grow_pool(1));
        assert_eq!(pool.num_blocks(), 8, "4 + 4 = 8");
        assert!(adapter.try_grow_pool(1));
        assert_eq!(pool.num_blocks(), 16, "8 + 8 = 16");
        assert!(adapter.try_grow_pool(1));
        assert_eq!(pool.num_blocks(), 24, "16 + min(16, max_step=8) = 24");

        // 2. macOS headroom probe declines the geometric jump (16 -> 32) and the half-step
        //    (16 -> 24), admitting only the linear extent (16 -> 20).
        let Some((_alloc2, pool2, mut adapter2)) = make_adapter(16, 48) else {
            return;
        };
        adapter2.set_extent_growth_geometric(4, 16);
        let probed = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let probed = Arc::clone(&probed);
            adapter2.set_grow_headroom_probe_override(Some(Arc::new(move |target| {
                probed.lock().unwrap().push(target);
                Ok(target.min(20))
            })));
        }
        assert!(adapter2.try_grow_pool(1));
        assert_eq!(
            pool2.num_blocks(),
            20,
            "stepped down to linear extent 16 + 4"
        );
        assert_eq!(*probed.lock().unwrap(), vec![32, 24, 20]);

        // 3. Governor `PoolAdmission` declines the geometric jump (16 -> 32) and admits the
        //    half-step (16 -> 24), then on the next grow admits only the linear extent (24 -> 28).
        struct CapAdmission {
            max_bytes: Arc<Mutex<u64>>,
            asked: Arc<Mutex<Vec<u64>>>,
        }
        impl PoolAdmission for CapAdmission {
            fn admit_grow(
                &self,
                bytes: u64,
                grow: &mut dyn FnMut() -> Result<bool, String>,
            ) -> bool {
                self.asked.lock().unwrap().push(bytes);
                if bytes > *self.max_bytes.lock().unwrap() {
                    return false;
                }
                grow().unwrap_or(false)
            }
            fn held_blocks(&self) -> u32 {
                0
            }
        }
        let Some((_alloc3, pool3, mut adapter3)) = make_adapter(16, 64) else {
            return;
        };
        adapter3.set_extent_growth_geometric(4, 16);
        let asked = Arc::new(Mutex::new(Vec::<u64>::new()));
        let allow_24 = adapter3.grow_admission_bytes(24).expect("bytes for 24");
        let max_bytes = Arc::new(Mutex::new(allow_24));
        adapter3.set_admission(Arc::new(CapAdmission {
            max_bytes: Arc::clone(&max_bytes),
            asked: Arc::clone(&asked),
        }));
        assert!(adapter3.try_grow_pool(1));
        assert_eq!(pool3.num_blocks(), 24, "governor stepped down 32 -> 24");
        assert_eq!(asked.lock().unwrap().len(), 2, "probed 32 then admitted 24");

        // Next grow from 24: geometric wants 24+16=40, half=32, linear=28; allow only 28!
        asked.lock().unwrap().clear();
        *max_bytes.lock().unwrap() = adapter3.grow_admission_bytes(28).expect("bytes for 28");
        assert!(adapter3.try_grow_pool(1));
        assert_eq!(
            pool3.num_blocks(),
            28,
            "governor stepped down 40 -> 32 -> 28"
        );
        assert_eq!(
            asked.lock().unwrap().len(),
            3,
            "probed 40, 32, then admitted 28"
        );
    }

    /// Finding 2 regression: when Metal rejects the larger geometric extent
    /// AFTER governor admission (or headroom probe approval), `try_grow_pool`
    /// must distinguish an untouched failure from a partial grow, step down
    /// through halves to the smaller linear extent on untouched failure, and
    /// reconcile partial-grow layers cleanly via `finish_pending_shrink`.
    #[cfg(target_os = "macos")]
    #[test]
    fn geometric_extent_growth_falls_back_to_linear_after_driver_rejection() {
        let make_adapter = |initial: u32,
                            max_blocks: u32,
                            num_layers: usize|
         -> Option<(
            Arc<Mutex<BlockAllocator>>,
            Arc<mlx_paged_attn::LayerKVPool>,
            PagedKVCacheAdapter,
        )> {
            let cfg = mlx_paged_attn::PagedAttentionConfig {
                block_size: 8,
                num_kv_heads: 1,
                head_size: 64,
                num_layers: num_layers as u32,
                gpu_memory_mb: 256,
                max_seq_len: Some(max_blocks * 8),
                max_batch_size: Some(2),
            };
            let pool = match mlx_paged_attn::LayerKVPool::new(
                cfg,
                initial,
                max_blocks,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            ) {
                Ok(p) => Arc::new(p),
                Err(e) => {
                    eprintln!(
                        "skipping geometric_extent_growth_falls_back_to_linear_after_driver_rejection: {e}"
                    );
                    return None;
                }
            };
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(initial, max_blocks, 8)));
            let adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
                .expect("adapter");
            Some((allocator, pool, adapter))
        };

        struct AdmitAll {
            asked: Arc<Mutex<Vec<u64>>>,
            driver_rejects: Arc<Mutex<Vec<u64>>>,
        }
        impl PoolAdmission for AdmitAll {
            fn admit_grow(
                &self,
                bytes: u64,
                grow: &mut dyn FnMut() -> Result<bool, String>,
            ) -> bool {
                self.asked.lock().unwrap().push(bytes);
                match grow() {
                    Ok(grew) => grew,
                    Err(_) => {
                        self.driver_rejects.lock().unwrap().push(bytes);
                        false
                    }
                }
            }
            fn held_blocks(&self) -> u32 {
                0
            }
        }

        // 1. Governor admits geometric 16 -> 32; Metal rejects > 20 untouched ->
        //    steps down 32 -> 24 -> 20 (linear fallback) and succeeds.
        let Some((alloc1, pool1, mut adapter1)) = make_adapter(16, 64, 2) else {
            return;
        };
        adapter1.set_extent_growth_geometric(4, 16);
        let asked1 = Arc::new(Mutex::new(Vec::<u64>::new()));
        let rejects1 = Arc::new(Mutex::new(Vec::<u64>::new()));
        adapter1.set_admission(Arc::new(AdmitAll {
            asked: Arc::clone(&asked1),
            driver_rejects: Arc::clone(&rejects1),
        }));
        let attempted1 = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let attempted1 = Arc::clone(&attempted1);
            adapter1.set_grow_to_override(Some(Arc::new(move |pool, target| {
                attempted1.lock().unwrap().push(target);
                if target > 20 {
                    return Err(format!("Metal driver rejected {target}-block buffer"));
                }
                pool.grow_to(target)
            })));
        }
        let notified1 = Arc::new(Mutex::new(Vec::<u64>::new()));
        {
            let notified1 = Arc::clone(&notified1);
            adapter1.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notified1.lock().unwrap().push(bytes);
            })));
        }
        let block_bytes1 = adapter1.bytes_per_block().expect("bytes per block");
        assert!(
            adapter1.try_grow_pool(1),
            "untouched driver rejection on geometric target must fall back to linear extent"
        );
        assert_eq!(*attempted1.lock().unwrap(), vec![32, 24, 20]);
        assert_eq!(asked1.lock().unwrap().len(), 3);
        assert_eq!(rejects1.lock().unwrap().len(), 2);
        assert_eq!(pool1.num_blocks(), 20);
        assert_eq!(alloc1.lock().unwrap().num_blocks(), 20);
        assert_eq!(*notified1.lock().unwrap(), vec![20 * block_bytes1]);

        // 2. Non-admission macOS headroom probe approves 32; Metal rejects > 20 untouched ->
        //    steps down 32 -> 24 -> 20 and succeeds.
        let Some((alloc2, pool2, mut adapter2)) = make_adapter(16, 64, 2) else {
            return;
        };
        adapter2.set_extent_growth_geometric(4, 16);
        adapter2.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let attempted2 = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let attempted2 = Arc::clone(&attempted2);
            adapter2.set_grow_to_override(Some(Arc::new(move |pool, target| {
                attempted2.lock().unwrap().push(target);
                if target > 20 {
                    return Err(format!("Metal driver rejected {target}-block buffer"));
                }
                pool.grow_to(target)
            })));
        }
        assert!(
            adapter2.try_grow_pool(1),
            "headroom-probe path must also fall back to linear extent after untouched failure"
        );
        assert_eq!(*attempted2.lock().unwrap(), vec![32, 24, 20]);
        assert_eq!(pool2.num_blocks(), 20);
        assert_eq!(alloc2.lock().unwrap().num_blocks(), 20);

        // 3. Partial grow failure: layers 2..4 already grew to 32 before failing ->
        //    reconciles oversized layers back to 16 via `finish_pending_shrink`, then
        //    succeeds on linear fallback 20 with uniform layer sizes (`!shrink_pending`).
        let Some((alloc3, pool3, mut adapter3)) = make_adapter(16, 64, 4) else {
            return;
        };
        adapter3.set_extent_growth_geometric(4, 16);
        adapter3.set_admission(Arc::new(AdmitAll {
            asked: Arc::new(Mutex::new(Vec::new())),
            driver_rejects: Arc::new(Mutex::new(Vec::new())),
        }));
        let attempted3 = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let attempted3 = Arc::clone(&attempted3);
            adapter3.set_grow_to_override(Some(Arc::new(move |pool, target| {
                attempted3.lock().unwrap().push(target);
                if target > 20 {
                    // Simulate a partial grow leaving layers 2..4 at `target` while
                    // `num_blocks()` remains 16 (`shrink_pending() == true`).
                    pool.grow_to(target)?;
                    mlx_paged_attn::set_shrink_fail_at_layer(Some(2));
                    let _ = pool.shrink_to(16);
                    mlx_paged_attn::set_shrink_fail_at_layer(None);
                    return Err(format!("Metal partial grow failure at {target} blocks"));
                }
                pool.grow_to(target)
            })));
        }
        let block_bytes3 = adapter3.bytes_per_block().expect("bytes per block");
        assert!(
            adapter3.try_grow_pool(1),
            "reconciled partial grow should safely step down and succeed on linear extent"
        );
        assert_eq!(*attempted3.lock().unwrap(), vec![32, 24, 20]);
        assert_eq!(pool3.num_blocks(), 20);
        assert_eq!(alloc3.lock().unwrap().num_blocks(), 20);
        assert!(!pool3.shrink_pending());
        assert_eq!(pool3.total_bytes(), 20 * block_bytes3);

        // 4. Unreconcilable partial grow: when `finish_pending_shrink` cannot restore
        //    uniform layer sizes, `try_grow_pool` must abort immediately without retrying
        //    smaller targets and must notify the exact actual layer bytes.
        let Some((alloc4, pool4, mut adapter4)) = make_adapter(16, 64, 4) else {
            return;
        };
        adapter4.set_extent_growth_geometric(4, 16);
        adapter4.set_admission(Arc::new(AdmitAll {
            asked: Arc::new(Mutex::new(Vec::new())),
            driver_rejects: Arc::new(Mutex::new(Vec::new())),
        }));
        let notified4 = Arc::new(Mutex::new(Vec::<u64>::new()));
        {
            let notified4 = Arc::clone(&notified4);
            adapter4.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notified4.lock().unwrap().push(bytes);
            })));
        }
        let attempted4 = Arc::new(Mutex::new(Vec::<u32>::new()));
        {
            let attempted4 = Arc::clone(&attempted4);
            adapter4.set_grow_to_override(Some(Arc::new(move |pool, target| {
                attempted4.lock().unwrap().push(target);
                pool.grow_to(target)?;
                mlx_paged_attn::set_shrink_fail_at_layer(Some(2));
                let _ = pool.shrink_to(16);
                // Keep SHRINK_FAIL_AT_LAYER armed so `finish_pending_shrink` also stops at layer 2.
                Err(format!("Metal partial grow failure at {target} blocks"))
            })));
        }
        let grew4 = adapter4.try_grow_pool(1);
        mlx_paged_attn::set_shrink_fail_at_layer(None);
        assert!(
            !grew4,
            "unreconcilable partial grow must abort instead of retrying smaller targets"
        );
        assert_eq!(*attempted4.lock().unwrap(), vec![32]);
        assert_eq!(pool4.num_blocks(), 16);
        assert_eq!(alloc4.lock().unwrap().num_blocks(), 16);
        assert!(pool4.shrink_pending());
        assert_eq!(
            notified4.lock().unwrap().last().copied(),
            Some(pool4.total_bytes()),
            "notifier must hold exact actual pool bytes after partial grow"
        );
    }

    /// A runway pool of 4 blocks grown by two 3-block extents to 10, then
    /// released with 7 blocks cached: a cut that evicts nothing frees only
    /// the free tail extent (10 -> 7); a cut that may evict takes the
    /// chain's tail blocks and stops at the runway (4), the chain head still
    /// hits, the notifier sees every total, and the pool grows again.
    /// Mutations: record a 1-block floor in `set_extent_growth` → red (pool
    /// 1 ≠ 4); drop the notifier call in `try_release_pool_extents` → red
    /// (stale bytes).
    #[cfg(target_os = "macos")]
    #[test]
    fn runway_pool_releases_free_extents_down_to_the_runway() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping runway_pool_releases_free_extents_down_to_the_runway: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let notifications: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let notifications = Arc::clone(&notifications);
            adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notifications.lock().unwrap().push(bytes);
            })));
        }
        let block_bytes = adapter.bytes_per_block().expect("bytes per block");
        let extent_bytes = 3 * block_bytes;
        let tokens: Vec<u32> = (1..=56).collect();

        adapter.reset_for_new_request(7).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(80).unwrap(), 10);
        assert_eq!(pool.num_blocks(), 10);
        adapter.record_tokens(&tokens).unwrap();
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 7);
        adapter.release_request().unwrap();
        assert_eq!(allocator.lock().unwrap().num_evictable_blocks(), 7);

        assert_eq!(
            adapter.try_release_pool_extents(2 * extent_bytes, false),
            3 * block_bytes
        );
        assert_eq!(pool.num_blocks(), 7);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 7);
        assert_eq!(allocator.lock().unwrap().num_evictable_blocks(), 7);
        assert_eq!(adapter.try_release_pool_extents(extent_bytes, false), 0);

        assert_eq!(
            adapter.try_release_pool_extents(3 * extent_bytes, true),
            3 * block_bytes
        );
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 4);
        assert_eq!(adapter.try_release_pool_extents(extent_bytes, true), 0);
        {
            let mut allocator = allocator.lock().unwrap();
            let (hit, cached) = allocator.find_longest_cache_hit(&tokens, 8, &[], 0);
            assert_eq!(cached, 32, "the chain head survives");
            for block in hit {
                allocator.free(block);
            }
        }
        // Regression for Codex Finding 2: a pool pre-allocated above its minimum
        // runway (`initial_blocks > runway_blocks`) can still shrink idle extents
        // down to the minimum `runway_blocks` floor once `set_extent_runway_blocks`
        // records that floor.
        let pool2 = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            10,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(_) => return,
        };
        let alloc2 = Arc::new(Mutex::new(BlockAllocator::new(10, 16, 8)));
        let mut adapter2 =
            PagedKVCacheAdapter::new(Arc::clone(&alloc2), Arc::clone(&pool2), 8).expect("adapter2");
        adapter2.set_extent_growth_geometric(3, 6);
        // Without lowering the floor, the pre-allocated 10-block pool refuses shrink.
        assert_eq!(adapter2.release_free_extents(u64::MAX / 2, false), 0);
        // Lowering the floor to the plan's minimum runway (4 blocks) allows
        // shrinking 10 -> 4 (2 extents = 6 blocks) under pressure while keeping
        // the 4-block minimum runway intact.
        adapter2.set_extent_runway_blocks(4);
        assert_eq!(
            adapter2.release_free_extents(u64::MAX / 2, false),
            6 * block_bytes
        );
        assert_eq!(pool2.num_blocks(), 4);
        assert_eq!(alloc2.lock().unwrap().num_blocks(), 4);
        assert_eq!(adapter2.release_free_extents(u64::MAX / 2, false), 0);
        let totals: Vec<u64> = [10u64, 7, 4]
            .iter()
            .map(|blocks| blocks * block_bytes)
            .collect();
        assert_eq!(*notifications.lock().unwrap(), totals);
        assert_eq!(pool.total_bytes(), 4 * block_bytes);

        adapter.reset_for_new_request(8).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(80).unwrap(), 10);
        // Multi-extent allocation (10 blocks > extent=3) reclaims the 4 dead
        // cached runway blocks first and grows 2 extents (4 -> 10) instead of
        // jumping 4 extents (4 -> 16) while unused cache blocks sit idle.
        assert_eq!(
            pool.num_blocks(),
            10,
            "the pool grows again from the runway"
        );
    }

    /// A 4-layer runway pool grown to 10 whose 10 -> 4 cut fails at layer 2:
    /// the allocator and pool report 4 blocks while layers 2 and 3 still hold
    /// 10. The next reclaim, with no new cut left at the runway, gives them
    /// back and notifies the measured total; the cached chain head still hits, a third reclaim frees
    /// nothing, and the pool grows again.
    /// Mutations: drop `&& !pending` from the guard in
    /// `try_release_pool_extents` → red (retry returns 0); drop the notifier
    /// call in `finish_pending_shrink` → red (stale last notification).
    #[cfg(target_os = "macos")]
    #[test]
    fn failed_pool_cut_is_finished_by_the_next_reclaim_at_the_runway() {
        const NAME: &str = "failed_pool_cut_is_finished_by_the_next_reclaim_at_the_runway";
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping {NAME}: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let notifications: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let notifications = Arc::clone(&notifications);
            adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notifications.lock().unwrap().push(bytes);
            })));
        }
        let last_notified = || {
            *notifications
                .lock()
                .unwrap()
                .last()
                .expect("a notification")
        };
        let block_bytes = adapter.bytes_per_block().expect("bytes per block");
        let layer_block_bytes = block_bytes / 4;
        let extent_bytes = 3 * block_bytes;
        let tokens: Vec<u32> = (1..=32).collect();

        adapter.reset_for_new_request(7).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(80).unwrap(), 10);
        assert_eq!(pool.num_blocks(), 10);
        adapter.record_tokens(&tokens).unwrap();
        assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 4);
        adapter.release_request().unwrap();

        mlx_paged_attn::set_shrink_fail_at_layer(Some(2));
        let released = adapter.try_release_pool_extents(2 * extent_bytes, false);
        mlx_paged_attn::set_shrink_fail_at_layer(None);
        assert_eq!(released, 2 * 6 * layer_block_bytes, "layers 0 and 1 shrank");
        assert_eq!(allocator.lock().unwrap().num_blocks(), 4);
        assert_eq!(pool.num_blocks(), 4);
        assert!(pool.shrink_pending(), "layers 2 and 3 still hold 10 blocks");
        assert_eq!(
            pool.total_bytes(),
            (2 * 4 + 2 * 10) * layer_block_bytes,
            "layers 2 and 3 keep 10 blocks"
        );
        assert_eq!(last_notified(), pool.total_bytes());

        assert_eq!(
            adapter.try_release_pool_extents(extent_bytes, false),
            2 * 6 * layer_block_bytes,
            "the next reclaim finishes layers 2 and 3"
        );
        assert!(!pool.shrink_pending());
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.total_bytes(), 4 * block_bytes);
        assert_eq!(last_notified(), 4 * block_bytes);
        {
            let mut allocator = allocator.lock().unwrap();
            assert_eq!(allocator.num_blocks(), 4);
            let (hit, cached) = allocator.find_longest_cache_hit(&tokens, 8, &[], 0);
            assert_eq!(cached, 32, "the cached chain survives");
            for block in hit {
                allocator.free(block);
            }
        }

        assert_eq!(adapter.try_release_pool_extents(extent_bytes, false), 0);
        assert_eq!(adapter.try_release_pool_extents(extent_bytes, true), 0);

        adapter.reset_for_new_request(8).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(24).unwrap(), 3);
        assert_eq!(pool.num_blocks(), 7, "the pool grows again from the runway");
        assert!(!pool.shrink_pending());
        assert_eq!(pool.total_bytes(), 7 * block_bytes);
    }

    /// A 4-layer pool whose 10 -> 4 cut fails at layer 2 holds layers
    /// [4,4,10,10] under a 4-block count. A grow to 7 with no reclaim in
    /// between peaks at 41 layer-blocks (layer 2 allocates its 7 while its
    /// 10 is alive), so it reserves 13 beside the new 28, not one average
    /// layer, and still lands every layer at 7.
    /// Mutation: average the old layers in `pool_grow_reserved_bytes`
    /// (`total.div_ceil(layers)`) → red (7 ≠ 13 layer-blocks).
    #[cfg(target_os = "macos")]
    #[test]
    fn grow_after_a_failed_cut_reserves_its_real_layer_peak() {
        const NAME: &str = "grow_after_a_failed_cut_reserves_its_real_layer_peak";
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping {NAME}: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let block_bytes = adapter.bytes_per_block().expect("bytes per block");
        let layer_block_bytes = block_bytes / 4;
        let extent_bytes = 3 * block_bytes;

        adapter.reset_for_new_request(7).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(80).unwrap(), 10);
        adapter.release_request().unwrap();
        mlx_paged_attn::set_shrink_fail_at_layer(Some(2));
        adapter.try_release_pool_extents(2 * extent_bytes, false);
        mlx_paged_attn::set_shrink_fail_at_layer(None);
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(
            pool.layer_bytes(),
            [4, 4, 10, 10].map(|blocks| blocks * layer_block_bytes)
        );

        assert_eq!(
            adapter.grow_transient_bytes(7).unwrap(),
            13 * layer_block_bytes
        );
        assert!(adapter.try_grow_pool(3));
        assert_eq!(pool.num_blocks(), 7);
        assert!(!pool.shrink_pending());
        assert_eq!(pool.total_bytes(), 7 * block_bytes);
    }

    /// After a 7 -> 4 cut fails at layer 2 the layers are [4,4,7,7]. With a
    /// 30 layer-block ceiling, the probe of the extent target 7 (reserve 4)
    /// selects 6, which covers the shortfall 6; but a grow to 6 swaps every
    /// layer and peaks at 24 + 8 = 32 > 30, so its own probe selects 5 and
    /// the grow is declined with the pool untouched.
    /// Mutation: drop the `self.grow_headroom_probe(selected)` term from
    /// `reduced_fits` in `try_grow_pool` → red (grows to 6, peak 32 > 30).
    #[cfg(target_os = "macos")]
    #[test]
    fn grow_after_a_failed_cut_reprobes_a_reduced_target() {
        const NAME: &str = "grow_after_a_failed_cut_reprobes_a_reduced_target";
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping {NAME}: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let block_bytes = adapter.bytes_per_block().expect("bytes per block");
        let layer_block_bytes = block_bytes / 4;
        let extent_bytes = 3 * block_bytes;

        adapter.reset_for_new_request(7).unwrap();
        assert_eq!(adapter.allocate_suffix_blocks(56).unwrap(), 7);
        assert_eq!(pool.num_blocks(), 7);
        adapter.release_request().unwrap();
        mlx_paged_attn::set_shrink_fail_at_layer(Some(2));
        adapter.try_release_pool_extents(extent_bytes, false);
        mlx_paged_attn::set_shrink_fail_at_layer(None);
        assert_eq!(pool.num_blocks(), 4);
        let cut_layers = [4, 4, 7, 7].map(|blocks| blocks * layer_block_bytes);
        assert_eq!(pool.layer_bytes(), cut_layers);

        let ceiling = 30 * layer_block_bytes;
        let probe = {
            let pool = Arc::clone(&pool);
            move |target: u32| -> Result<u32, String> {
                let reserved =
                    pool_grow_reserved_bytes(&pool.layer_bytes(), pool.layer_bytes_for(target)?);
                let fits = ceiling.saturating_sub(reserved) / block_bytes;
                Ok(target.min(u32::try_from(fits).unwrap_or(u32::MAX)))
            }
        };
        assert_eq!(probe(7), Ok(6));
        assert_eq!(probe(6), Ok(5));
        assert_eq!(
            6 * block_bytes + adapter.grow_transient_bytes(6).unwrap(),
            32 * layer_block_bytes,
            "a grow to 6 peaks past the 30 layer-block ceiling"
        );
        adapter.set_grow_headroom_probe_override(Some(Arc::new(probe)));
        let notified = Arc::new(Mutex::new(Vec::<u64>::new()));
        {
            let notified = Arc::clone(&notified);
            adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notified.lock().unwrap().push(bytes);
            })));
        }

        assert!(
            !adapter.try_grow_pool(2),
            "a reduced target that does not fit its own peak must decline"
        );
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.layer_bytes(), cut_layers);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 4);
        assert!(notified.lock().unwrap().is_empty());
    }

    /// The reserve a pool grow holds beside the new pool is the peak of
    /// `grow_to`'s layer swaps over the real layer sizes, in layer-blocks.
    /// Mutations: average the old layers (`total.div_ceil(layers)`) → red
    /// on [4,4,10,10] (7 ≠ 13) and [10,10,10,4] (9 ≠ 13); drop the skip
    /// of a layer already at the new size → red on [4,4,7,7] (7 ≠ 4).
    #[test]
    fn grow_reserve_prices_the_real_per_layer_peak() {
        for (layers, reserved) in [
            ([4u64, 4, 10, 10], 13u64),
            ([10, 10, 10, 4], 13),
            ([4, 4, 4, 4], 4),
            ([4, 4, 7, 7], 4),
        ] {
            assert_eq!(
                pool_grow_reserved_bytes(&layers, 7),
                reserved,
                "layers {layers:?}"
            );
        }
    }

    /// **Grow decline**: a headroom probe that selects fewer blocks than the
    /// grow target must decline the grow BEFORE `grow_to` allocates; the
    /// pool, allocator, and generation all stay
    /// put and the caller's eviction/error fallback proceeds unchanged.
    /// Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_grow_declined_when_headroom_probe_selects_fewer_blocks() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!(
                    "skipping test_grow_declined_when_headroom_probe_selects_fewer_blocks: {e}"
                );
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        // Probe caps the 4 -> 8 grow at 7 blocks: try_grow_pool must decline
        // without calling grow_to.
        adapter.set_grow_headroom_probe_override(Some(Arc::new(|requested| {
            Ok(requested.saturating_sub(1))
        })));
        assert_eq!(pool.num_blocks(), 4);
        assert!(
            !adapter.try_grow_pool(4),
            "probe selecting 7 < 8 must decline the grow"
        );
        assert_eq!(
            pool.num_blocks(),
            4,
            "a declined grow must leave the pool at its current size"
        );
        assert_eq!(
            pool.generation(),
            0,
            "a declined grow must not bump the generation"
        );
        assert_eq!(allocator.lock().unwrap().num_blocks(), 4);

        // A probe that allows the target lets the grow proceed as before.
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        assert!(
            adapter.try_grow_pool(4),
            "probe selecting the full target must allow the grow"
        );
        assert_eq!(pool.num_blocks(), 8);
        assert_eq!(pool.generation(), 1);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 8);
    }

    /// **Partial headroom**: a probe selecting fewer blocks than the
    /// doubling target but at least `current + needed` must grow to the
    /// selected count — a reservation that fits the shortfall must not be
    /// rejected just because headroom cannot cover the full 2x target.
    /// Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_grow_partial_headroom_targets_selected_blocks() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_grow_partial_headroom_targets_selected_blocks: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        // A 7-block ceiling caps the 4 -> 8 doubling target at 7: above the
        // shortfall (4 + needed 2 = 6), below the target. The re-probe of 7
        // fits, so the grow must land at 7, not decline.
        adapter.set_grow_headroom_probe_override(Some(Arc::new(|requested| Ok(requested.min(7)))));
        assert!(
            adapter.try_grow_pool(2),
            "probe selecting 7 >= shortfall 6 must grow to the selected count"
        );
        assert_eq!(pool.num_blocks(), 7);
        assert_eq!(pool.generation(), 1);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 7);
    }

    /// **Shortfall-sized grow (suffix allocation)**: with free + evictable
    /// partially covering the reservation, `allocate_suffix_blocks` must pass
    /// the DELTA (needed − handout-able) to `try_grow_pool`, not the total —
    /// the probe must see `min(max, max(2*current, current+delta))` and the
    /// grow must land there. Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_allocate_suffix_grow_requests_shortfall_not_total() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_allocate_suffix_grow_requests_shortfall_not_total: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        // Request A leaves one evictable cache-only block plus 3 free, so
        // the allocator can hand out 4 blocks without growth.
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let registered = adapter.register_full_blocks_for_reuse(&[], 0).unwrap();
        assert_eq!(registered, 1);
        adapter.release_request().unwrap();
        {
            let allocator = allocator.lock().unwrap();
            assert_eq!(allocator.free_or_evictable_blocks(), 4);
        }

        let probe_requests: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let probe_requests = Arc::clone(&probe_requests);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(move |requested| {
                probe_requests.lock().unwrap().push(requested);
                Ok(requested)
            })));
        }

        // Needed 5, handout-able 4 → shortfall 1. The probe must see the
        // delta-derived target min(16, max(2*4, 4+1)) = 8, not the
        // total-derived 4+5 = 9.
        adapter.reset_for_new_request(8).unwrap();
        let allocated = adapter.allocate_suffix_blocks(40).unwrap();
        assert_eq!(allocated, 5);
        assert_eq!(
            probe_requests.lock().unwrap().as_slice(),
            &[8],
            "try_grow_pool must be sized by the shortfall, not the total reservation"
        );
        assert_eq!(pool.num_blocks(), 8);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 8);
    }

    /// **Shortfall-sized grow (decode/`ensure_blocks_for_total_tokens`)**:
    /// same delta contract as the suffix path, exercised through
    /// `reserve_rows` on a request with no evictable blocks. Skipped on
    /// no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_ensure_blocks_grow_requests_shortfall_not_total() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_ensure_blocks_grow_requests_shortfall_not_total: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        // One live block, 3 free, nothing evictable.
        adapter.reset_for_new_request(7).unwrap();
        adapter.allocate_suffix_blocks(8).unwrap();
        adapter.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        {
            let allocator = allocator.lock().unwrap();
            assert_eq!(allocator.free_or_evictable_blocks(), 3);
        }

        let probe_requests: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let probe_requests = Arc::clone(&probe_requests);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(move |requested| {
                probe_requests.lock().unwrap().push(requested);
                Ok(requested)
            })));
        }

        // 8 live tokens + 40 reserved rows = 48 tokens → 6 blocks, 1 held →
        // to_allocate 5 > 3 free → shortfall 2. The probe must see
        // min(16, max(2*4, 4+2)) = 8, not the total-derived 4+5 = 9.
        let allocated = adapter.reserve_rows(40).unwrap();
        assert_eq!(allocated, 5);
        assert_eq!(
            probe_requests.lock().unwrap().as_slice(),
            &[8],
            "try_grow_pool must be sized by the shortfall, not the total reservation"
        );
        assert_eq!(pool.num_blocks(), 8);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 8);
    }

    /// **Growth serialization**: while the process-wide growth lock is held,
    /// a concurrent `try_grow_pool` must block BEFORE its headroom probe
    /// runs — the probe's sibling accounting
    /// (`registered_pool_bytes() − own_live`) is only sound when no other
    /// grow is in flight, so parking on the lock before the probe is the
    /// property under test. The held-lock window uses a fixed sleep: the
    /// assertion can only fail if the probe runs while the lock is held,
    /// which scheduling latency alone cannot cause. Skipped on no-Metal
    /// hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_try_grow_pool_blocks_on_process_wide_growth_lock() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_try_grow_pool_blocks_on_process_wide_growth_lock: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");

        let probe_ran = Arc::new(AtomicBool::new(false));
        {
            let probe_ran = Arc::clone(&probe_ran);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(move |requested| {
                probe_ran.store(true, Ordering::SeqCst);
                Ok(requested)
            })));
        }

        let guard = pool_growth_lock().lock().unwrap_or_else(|e| e.into_inner());
        let grower = std::thread::spawn(move || adapter.try_grow_pool(1));
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            !probe_ran.load(Ordering::SeqCst),
            "probe must not run while the growth lock is held"
        );
        assert_eq!(
            pool.num_blocks(),
            4,
            "no grow may complete while the growth lock is held"
        );
        drop(guard);

        assert!(
            grower.join().expect("grow thread panicked"),
            "grow must succeed once the growth lock is released"
        );
        assert!(
            probe_ran.load(Ordering::SeqCst),
            "probe must run after the growth lock is released"
        );
        assert_eq!(pool.num_blocks(), 8, "grow 4 -> 8 must land post-lock");
        assert_eq!(allocator.lock().unwrap().num_blocks(), 8);
    }

    /// **Generation guard**: adapter B caches per-layer pool views at
    /// generation 0; adapter A (sharing the pool) exhausts and grows it.
    /// B's next native write must rebuild its views against the grown
    /// buffers — otherwise the write lands in the dead pre-grow buffers and
    /// the readback shows garbage. Also proves the blit preserved B's
    /// earlier KV. Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_shared_pool_generation_guard_rebuilds_views() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg.clone(),
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping test_shared_pool_generation_guard_rebuilds_views: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter_a = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter a");
        let mut adapter_b = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter b");

        // B writes 8 tokens (V = 1.0) through the graph-native path so its
        // per-layer views are cached at generation 0, then flushes.
        adapter_b.reset_for_new_request(1).unwrap();
        adapter_b.allocate_suffix_blocks(8).unwrap();
        adapter_b.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let k = MxArray::from_bfloat16(&vec![0u16; 8 * 64], &[8, 1, 64]).expect("k zeros");
        let v = MxArray::from_bfloat16(&vec![0x3f80u16; 8 * 64], &[8, 1, 64]).expect("v ones");
        match adapter_b.update_keys_values_native(0, &k, &v, 0) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_shared_pool_generation_guard_rebuilds_views: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from update_keys_values_native: {e}"),
        }
        adapter_b
            .eval_pending_pool_writes()
            .expect("flush B writes");
        assert_eq!(pool.generation(), 0);

        // A's 5-block reservation exceeds the 3 free blocks -> pre-allocate
        // growth (before any eviction) grows the shared pool. Shortfall
        // 5 - 3 = 2: min(16, max(2*4, 4+2)) = 8 blocks.
        adapter_a.reset_for_new_request(2).unwrap();
        let allocated = adapter_a.allocate_suffix_blocks(40).unwrap();
        assert_eq!(allocated, 5);
        assert_eq!(pool.num_blocks(), 8, "pool must grow to 8 blocks");
        assert_eq!(pool.generation(), 1);
        assert_eq!(allocator.lock().unwrap().num_blocks(), 8);

        // B writes 2 more tokens (V = 2.0). Its cached views are generation
        // 0; the guard must rebuild them against the grown buffers.
        adapter_b.record_tokens(&[11, 12]).unwrap();
        let k2 = MxArray::from_bfloat16(&vec![0u16; 2 * 64], &[2, 1, 64]).expect("k2 zeros");
        let v2 = MxArray::from_bfloat16(&vec![0x4000u16; 2 * 64], &[2, 1, 64]).expect("v2 twos");
        match adapter_b.update_keys_values_native(0, &k2, &v2, 8) {
            Ok(()) => {}
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_shared_pool_generation_guard_rebuilds_views: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from second update_keys_values_native: {e}"),
        }
        adapter_b
            .eval_pending_pool_writes()
            .expect("flush B writes");

        let (_k_out, v_out) = match adapter_b.read_kv_range(0, 0, 10) {
            Ok(t) => t,
            Err(e) if e.contains("Metal GPU not available") => {
                eprintln!("skipping test_shared_pool_generation_guard_rebuilds_views: {e}");
                return;
            }
            Err(e) => panic!("unexpected error from read_kv_range: {e}"),
        };
        let v_f32 = v_out
            .astype(DType::Float32)
            .expect("astype f32 on V")
            .reshape(&[10 * 64])
            .expect("flatten V");
        v_f32.eval();
        for i in 0..(10 * 64) {
            let token = i / 64;
            let expected = if token < 8 { 1.0 } else { 2.0 };
            let elem = v_f32
                .item_at_float32(i)
                .unwrap_or_else(|e| panic!("item_at_float32({i}): {e}"));
            assert!(
                (elem - expected).abs() < 0.01,
                "V[{i}] = {elem}, expected {expected} at token {token} (stale pre-grow \
                 views would leave post-grow tokens unwritten)"
            );
        }
    }

    /// **CPU-only** (no Metal device required): dropping a stale native-pool
    /// view entry is silent for clean entries but must take the warn path
    /// when the entry is still dirty — its unevaluated write can never
    /// land, so the discard is data loss. Uses the validation-only pool and
    /// hand-pushed entries with a mismatched generation, exactly the state
    /// a shared-pool grow leaves behind in another adapter's view cache.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_stale_native_pool_entries_are_dropped_not_evaluated() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 1,
            ..mlx_paged_attn::PagedAttentionConfig::default()
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new_for_validation_only(
                cfg,
                4,
                1,
                mlx_paged_attn::metal::MetalDtype::Float16,
            )
            .expect("validation-only pool"),
        );
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");

        // The validation-only pool reports num_layers() == 0, so push the
        // entries by hand with a generation that no longer matches the pool.
        let stale_generation = adapter.layer_kv_pool().generation() + 1;
        let push_entry = |adapter: &mut PagedKVCacheAdapter, dirty: bool| {
            let key = MxArray::from_int64(&[1], &[1]).expect("dummy key");
            let value = MxArray::from_int64(&[1], &[1]).expect("dummy value");
            adapter.push_native_pool_entry_for_test(
                key.clone(),
                value.clone(),
                key,
                value,
                dirty,
                stale_generation,
            );
        };

        // Dirty stale entries must be dropped (never evaluated) by both
        // flush paths — the warn fires on this path.
        push_entry(&mut adapter, true);
        adapter.eval_pending_pool_writes().expect("pool flush");
        assert!(
            adapter.native_pool_entry_is_none_for_test(0),
            "stale dirty entry must be dropped by the pool flush"
        );

        push_entry(&mut adapter, true);
        adapter
            .eval_pending_pool_write_for_layer(0)
            .expect("per-layer flush");
        assert!(
            adapter.native_pool_entry_is_none_for_test(0),
            "stale dirty entry must be dropped by the per-layer flush"
        );

        // Clean stale entries are also dropped, silently.
        push_entry(&mut adapter, false);
        adapter.eval_pending_pool_writes().expect("pool flush");
        assert!(
            adapter.native_pool_entry_is_none_for_test(0),
            "stale clean entry must be dropped"
        );
    }

    /// Failing `async_eval_pending_pool_writes` must return `Err` AND leave
    /// `state.dirty == true` so pending writes are never silently marked clean;
    /// once unarmed, the retry succeeds and clears `dirty`.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_async_eval_pending_pool_writes_preserves_dirty_on_error() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 1,
            ..mlx_paged_attn::PagedAttentionConfig::default()
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new_for_validation_only(
                cfg,
                4,
                1,
                mlx_paged_attn::metal::MetalDtype::Float16,
            )
            .expect("validation-only pool"),
        );
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 4, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, pool, 8).expect("adapter");

        let base = MxArray::from_int32(&[3], &[1]).expect("base");
        let lazy_key = base.add(&base).expect("lazy key");
        let lazy_val = base.mul(&base).expect("lazy val");
        assert!(!lazy_key.is_available());
        let live_generation = adapter.layer_kv_pool().generation();
        adapter.push_native_pool_entry_for_test(
            lazy_key,
            lazy_val,
            base.clone(),
            base,
            true,
            live_generation,
        );

        {
            let _armed = mlx_core::array::fail_native_call_at(
                "paged_kv_async_pool_writes",
                "synthetic metal oom",
            );
            let err = adapter
                .async_eval_pending_pool_writes()
                .expect_err("async pool flush must propagate native failure");
            assert!(err.contains("synthetic metal oom"), "{err}");
            assert!(
                adapter
                    .native_pool_entry_for_test(0)
                    .expect("entry retained")
                    .0,
                "dirty must stay true when async_eval fails"
            );
        }

        adapter
            .async_eval_pending_pool_writes()
            .expect("unarmed async pool flush succeeds");
        let (dirty, key, value) = adapter
            .native_pool_entry_for_test(0)
            .expect("entry retained");
        assert!(!dirty, "dirty must clear after successful async_eval");
        assert_eq!(key.item_at_int32(0).expect("materialized key"), 6);
        assert_eq!(value.item_at_int32(0).expect("materialized val"), 9);
    }

    /// A failed GPU stream synchronize must abort `try_grow_pool` (returning
    /// `false` without calling `grow_to`) and `release_pool_extents_above`
    /// (returning `0` without shrinking). When no lazy pending pool writes
    /// exist, the redundant post-flush synchronize is skipped and grow/shrink
    /// succeeds without latching a fault; when a lazy write IS staged, a
    /// post-flush synchronize failure still aborts and latches the fault until
    /// cache purge/reset.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_pool_grow_and_shrink_abort_on_stream_sync_failure() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 1,
            ..mlx_paged_attn::PagedAttentionConfig::default()
        };
        let Ok(pool) = mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            12,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) else {
            return;
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 12, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, Arc::new(pool), 8).expect("adapter");
        adapter.set_extent_growth(2);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));

        let stage_lazy_pool_write = |adapter: &mut PagedKVCacheAdapter| {
            let k_shape = adapter
                .layer_kv_pool()
                .key_view_shape()
                .expect("key view shape");
            let v_shape = adapter.layer_kv_pool().value_view_shape();
            let k_base = MxArray::zeros(&k_shape, Some(DType::Float16)).expect("k zeros");
            let v_base = MxArray::zeros(&v_shape, Some(DType::Float16)).expect("v zeros");
            let lazy_k = k_base.add(&k_base).expect("lazy k");
            let lazy_v = v_base.add(&v_base).expect("lazy v");
            assert!(
                !lazy_k.is_available() && !lazy_v.is_available(),
                "staged K/V arrays must be lazy"
            );
            adapter
                .commit_native_fused_kv_planes(0, lazy_k, lazy_v)
                .expect("stage lazy pool write");
            assert!(
                !adapter.pending_pool_write_arrays_for_eval().is_empty(),
                "staged lazy write must appear in pending_pool_write_arrays_for_eval"
            );
        };

        // 1. Pre-flush grow sync failure aborts `try_grow_pool` and latches `gpu_sync_faulted`.
        {
            let _armed = mlx_core::array::fail_native_call_at(
                "paged_kv_pool_grow",
                "synthetic gpu write failure",
            );
            assert!(
                !adapter.try_grow_pool(2),
                "try_grow_pool must abort when paged_kv_pool_grow fails"
            );
        }
        assert!(
            !adapter.try_grow_pool(2),
            "try_grow_pool must stay latched after paged_kv_pool_grow failure until cache reset"
        );
        assert_eq!(
            adapter.block_capacity(),
            4,
            "pool capacity must stay unchanged after paged_kv_pool_grow failure"
        );
        adapter
            .release_request_and_purge_prefix_cache()
            .expect("purge clears fault latch");

        // 2. With NO pending pool writes, the redundant post-flush grow sync is skipped
        //    so arming `paged_kv_pool_grow_post_flush` does not abort or latch a fault.
        assert!(adapter.pending_pool_write_arrays_for_eval().is_empty());
        {
            let _armed = mlx_core::array::fail_native_call_at(
                "paged_kv_pool_grow_post_flush",
                "synthetic gpu write failure",
            );
            assert!(
                adapter.try_grow_pool(2),
                "try_grow_pool must skip redundant post-flush sync when no pending writes exist"
            );
        }
        assert_eq!(adapter.block_capacity(), 6);
        assert!(
            adapter.try_grow_pool(2),
            "grow without pending writes must not latch a fault"
        );
        assert_eq!(adapter.block_capacity(), 8);

        // 3. When a lazy unevaluated pool write IS staged, arming
        //    `paged_kv_pool_grow_post_flush` still aborts `try_grow_pool` and latches
        //    `gpu_sync_faulted` until cache purge/reset.
        stage_lazy_pool_write(&mut adapter);
        {
            let _armed = mlx_core::array::fail_native_call_at(
                "paged_kv_pool_grow_post_flush",
                "synthetic gpu write failure",
            );
            assert!(
                !adapter.try_grow_pool(2),
                "try_grow_pool must abort when paged_kv_pool_grow_post_flush fails with pending writes"
            );
        }
        assert!(
            !adapter.try_grow_pool(2),
            "try_grow_pool must stay latched after paged_kv_pool_grow_post_flush failure until cache reset"
        );
        assert_eq!(
            adapter.block_capacity(),
            8,
            "pool capacity must stay unchanged after paged_kv_pool_grow_post_flush failure"
        );
        adapter
            .release_request_and_purge_prefix_cache()
            .expect("purge clears fault latch");

        // Unarmed grow succeeds after reset: 8 -> 10 blocks.
        assert!(adapter.try_grow_pool(2));
        assert_eq!(adapter.block_capacity(), 10);

        // 4. Pre-flush shrink sync failure aborts `release_pool_extents_above` and latches
        //    `gpu_sync_faulted` until cache purge/reset.
        {
            let _armed = mlx_core::array::fail_native_call_at(
                "paged_kv_pool_shrink",
                "synthetic gpu write failure",
            );
            let freed = adapter.release_free_extents(u64::MAX / 2, false);
            assert_eq!(
                freed, 0,
                "pool shrink must abort when paged_kv_pool_shrink fails"
            );
        }
        assert_eq!(
            adapter.release_free_extents(u64::MAX / 2, false),
            0,
            "pool shrink must stay latched after paged_kv_pool_shrink failure until cache reset"
        );
        assert_eq!(
            adapter.block_capacity(),
            10,
            "pool capacity must stay unchanged after paged_kv_pool_shrink failure"
        );
        adapter
            .release_request_and_purge_prefix_cache()
            .expect("purge clears fault latch");

        // 5. When a lazy unevaluated pool write IS staged, arming
        //    `paged_kv_pool_shrink_post_flush` still aborts `release_pool_extents_above`
        //    and latches `gpu_sync_faulted` until cache purge/reset.
        stage_lazy_pool_write(&mut adapter);
        {
            let _armed = mlx_core::array::fail_native_call_at(
                "paged_kv_pool_shrink_post_flush",
                "synthetic gpu write failure",
            );
            let freed = adapter.release_free_extents(u64::MAX / 2, false);
            assert_eq!(
                freed, 0,
                "pool shrink must abort when paged_kv_pool_shrink_post_flush fails with pending writes"
            );
        }
        assert_eq!(
            adapter.release_free_extents(u64::MAX / 2, false),
            0,
            "pool shrink must stay latched after paged_kv_pool_shrink_post_flush failure until cache reset"
        );
        assert_eq!(
            adapter.block_capacity(),
            10,
            "pool capacity must stay unchanged after paged_kv_pool_shrink_post_flush failure"
        );
        adapter
            .release_request_and_purge_prefix_cache()
            .expect("purge clears fault latch");

        // 6. With NO pending pool writes, the redundant post-flush shrink sync is skipped
        //    so arming `paged_kv_pool_shrink_post_flush` does not abort or latch a fault.
        assert!(adapter.pending_pool_write_arrays_for_eval().is_empty());
        {
            let _armed = mlx_core::array::fail_native_call_at(
                "paged_kv_pool_shrink_post_flush",
                "synthetic gpu write failure",
            );
            let freed = adapter.release_free_extents(u64::MAX / 2, false);
            assert!(
                freed > 0,
                "pool shrink must skip redundant post-flush sync when no pending writes exist"
            );
        }
        assert_eq!(adapter.block_capacity(), 4);
        assert!(
            adapter.try_grow_pool(2),
            "shrink without pending writes must not latch a fault"
        );
        assert_eq!(adapter.block_capacity(), 6);
    }

    /// Successful pool grows accumulate timings where the trace line logs
    /// them; a failed grow attempt adds nothing and delta snapshots saturate.
    #[cfg(target_os = "macos")]
    #[test]
    fn pool_grow_telemetry_accumulates_successes_only() {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 1,
            ..mlx_paged_attn::PagedAttentionConfig::default()
        };
        let Ok(pool) = mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            12,
            mlx_paged_attn::metal::MetalDtype::Float16,
        ) else {
            return;
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 12, 8)));
        let mut adapter = PagedKVCacheAdapter::new(allocator, Arc::new(pool), 8).expect("adapter");
        adapter.set_extent_growth(2);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));

        let baseline = adapter.pool_grow_totals();
        assert_eq!(baseline, mlx_core::profiling::PoolGrowStats::default());

        assert!(adapter.try_grow_pool(2));
        let after_first = adapter.pool_grow_totals();
        assert_eq!(after_first.count, 1);
        assert!(
            after_first.total_ms >= after_first.grow_ms
                && after_first.total_ms >= after_first.drain_ms,
            "total must cover the drain and grow phases: {after_first:?}"
        );
        assert_eq!(
            adapter.pool_grow_delta_since(baseline),
            after_first,
            "delta since load equals the cumulative total"
        );

        {
            let _armed = mlx_core::array::fail_native_call_at(
                "paged_kv_pool_grow",
                "synthetic gpu write failure",
            );
            assert!(
                !adapter.try_grow_pool(2),
                "a failed grow must still return false"
            );
        }
        assert_eq!(
            adapter.pool_grow_totals(),
            after_first,
            "a failed grow attempt must not count"
        );
        adapter
            .release_request_and_purge_prefix_cache()
            .expect("purge clears fault latch");

        assert!(adapter.try_grow_pool(2));
        let after_second = adapter.pool_grow_totals();
        assert_eq!(after_second.count, 2);
        let delta = adapter.pool_grow_delta_since(after_first);
        assert_eq!(delta.count, 1);
        assert!(
            (delta.total_ms - (after_second.total_ms - after_first.total_ms)).abs() < 1e-9,
            "second delta is the difference of the counters: {delta:?}"
        );
        assert_eq!(
            adapter.pool_grow_delta_since(after_second),
            mlx_core::profiling::PoolGrowStats::default(),
            "a fresh baseline yields an empty delta"
        );
    }

    /// A grouped sliding sidecar is decoded as `[B, H, T, D]`, while the
    /// Metal cache writer consumes contiguous `[T, H, D]`. Exercise more than
    /// one head with non-uniform BF16 bits so dropping the final materializing
    /// reshape (and passing a strided transpose view to the raw writer) swaps
    /// token/head rows and fails byte-for-byte.
    #[cfg(target_os = "macos")]
    #[test]
    fn restore_sliding_prefix_materializes_multi_head_layout() {
        let block_size = 8;
        let boundary = 16;
        let num_kv_heads = 8;
        let head_size = 64;
        let num_layers = 2;
        let num_blocks = 8;
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            num_kv_heads,
            head_size,
            num_layers,
            gpu_memory_mb: 256,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new_for_test(
            cfg,
            num_blocks,
            num_layers,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) if error.contains("No Metal device found") => {
                eprintln!(
                    "skipping restore_sliding_prefix_materializes_multi_head_layout: {error}"
                );
                return;
            }
            Err(error) => panic!("create multi-head test pool: {error}"),
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let mut adapter = PagedKVCacheAdapter::new_sliding(allocator, pool, block_size, 32, 64)
            .expect("create sliding adapter");
        let elements = num_kv_heads as usize * boundary as usize * head_size as usize;
        let shape = [1, num_kv_heads as i64, boundary as i64, head_size as i64];
        let mut expected = Vec::with_capacity(num_layers as usize);
        for layer in 0..num_layers {
            let keys = (0..elements)
                .map(|index| 0x3f00u16 + ((index + layer as usize * 17) % 0x7f) as u16)
                .collect::<Vec<_>>();
            let values = (0..elements)
                .map(|index| 0x4000u16 + ((index * 3 + layer as usize * 29) % 0x7f) as u16)
                .collect::<Vec<_>>();
            expected.push((keys, values));
        }
        let layer_kv = expected
            .iter()
            .map(|(keys, values)| {
                Ok((
                    MxArray::from_bfloat16(keys, &shape)?,
                    MxArray::from_bfloat16(values, &shape)?,
                ))
            })
            .collect::<napi::Result<Vec<_>>>()
            .expect("build sliding sidecar arrays");
        let prompt_tokens = (0..boundary).collect::<Vec<_>>();

        adapter
            .restore_sliding_prefix_for(7, &prompt_tokens, boundary, &layer_kv)
            .expect("restore multi-head sliding prefix");
        for (layer, (expected_k, expected_v)) in expected.iter().enumerate() {
            let (actual_k, actual_v) = adapter
                .read_kv_range(layer as u32, 0, boundary)
                .expect("read restored sliding layer");
            assert_eq!(
                actual_k.to_uint16_native().expect("read K bits"),
                *expected_k,
                "restored K differs at layer {layer}"
            );
            assert_eq!(
                actual_v.to_uint16_native().expect("read V bits"),
                *expected_v,
                "restored V differs at layer {layer}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_read_and_restore_sliding_raw_blocks_flat_roundtrip() {
        let block_size = 32u32;
        let sliding_window = 64u32; // 2 live blocks
        let boundary = 96u32; // 3 total blocks -> logical block 0 pruned to null, [1..3) live
        let num_layers = 3u32;
        let num_blocks = 8u32;
        let config = PagedAttentionConfig {
            block_size,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 2,
            num_layers,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let layout = mlx_paged_attn::PageLayout {
            keys_token_major: true,
            ..mlx_paged_attn::PageLayout::default()
        };
        let pool = match LayerKVPool::new_with_layout(
            config,
            num_blocks,
            num_blocks,
            mlx_paged_attn::metal::MetalDtype::Int8,
            layout,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(error) if error.contains("No Metal device found") => {
                eprintln!(
                    "skipping test_read_and_restore_sliding_raw_blocks_flat_roundtrip: {error}"
                );
                return;
            }
            Err(error) => panic!("create int8 sliding test pool: {error}"),
        };
        let (key_blob, value_blob) = pool.block_blob_bytes().expect("block_blob_bytes");
        let k_len = key_blob as usize;
        let v_len = value_blob as usize;
        let live_blocks = 2usize;
        let expected_flat_len = live_blocks * num_layers as usize * (k_len + v_len);

        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let mut adapter = PagedKVCacheAdapter::new_sliding(
            allocator,
            Arc::clone(&pool),
            block_size,
            sliding_window,
            128,
        )
        .expect("create sliding adapter");

        let mut flat_payload = Vec::with_capacity(expected_flat_len);
        for b in 0..live_blocks {
            for l in 0..num_layers as usize {
                for i in 0..k_len {
                    flat_payload.push(((i * 5 + l * 31 + b * 73 + 11) % 251) as u8);
                }
                for i in 0..v_len {
                    flat_payload.push(((i * 9 + l * 43 + b * 89 + 19) % 251) as u8);
                }
            }
        }
        let prompt_tokens: Vec<u32> = (0..boundary).collect();

        // Wrong byte length is rejected before mutating any sequence.
        assert!(
            adapter
                .restore_sliding_raw_blocks_flat_for(
                    1,
                    &prompt_tokens,
                    boundary,
                    &flat_payload[..expected_flat_len - 1]
                )
                .is_err()
        );
        assert!(adapter.block_table_for(1).is_none());

        // Restore via flat path into seq 1.
        adapter
            .restore_sliding_raw_blocks_flat_for(1, &prompt_tokens, boundary, &flat_payload)
            .expect("restore_sliding_raw_blocks_flat_for");

        let table = adapter.block_table_for(1).expect("seq 1 table");
        assert_eq!(table.num_tokens(), boundary);
        assert_eq!(table.blocks().len(), 3);
        let null_id = adapter.null_block_for_test().expect("null block").block_id;
        assert_eq!(table.blocks()[0].block_id, null_id);
        assert_ne!(table.blocks()[1].block_id, null_id);
        assert_ne!(table.blocks()[2].block_id, null_id);

        // Read back via both flat and nested paths and verify byte-for-byte equality.
        let read_flat = adapter
            .read_sliding_raw_blocks_flat_for(1, boundary)
            .expect("read_sliding_raw_blocks_flat_for");
        assert_eq!(read_flat, flat_payload);

        let read_nested = adapter
            .read_sliding_raw_blocks_for(1, boundary)
            .expect("read_sliding_raw_blocks_for");
        let mut flattened_nested = Vec::with_capacity(expected_flat_len);
        for block in &read_nested {
            for (k, v) in block {
                flattened_nested.extend_from_slice(k);
                flattened_nested.extend_from_slice(v);
            }
        }
        assert_eq!(flattened_nested, flat_payload);

        // Cross-check: nested restore followed by flat readback matches bit-for-bit.
        adapter
            .restore_sliding_raw_blocks_for(2, &prompt_tokens, boundary, &read_nested)
            .expect("restore_sliding_raw_blocks_for");
        let read_flat_seq2 = adapter
            .read_sliding_raw_blocks_flat_for(2, boundary)
            .expect("read_sliding_raw_blocks_flat_for seq 2");
        assert_eq!(read_flat_seq2, flat_payload);
    }

    /// `finalize_turn_keep_live` registers full blocks but does NOT
    /// release — the block_table, recorded tokens, and partial trailing
    /// block stay live so the next turn can build directly on top.
    /// Mirrors `register_full_blocks_for_reuse` semantics for the
    /// publication half but skips the release.
    #[test]
    fn test_finalize_turn_keep_live_preserves_block_table() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_finalize_turn_keep_live_preserves_block_table: Metal unavailable"
            );
            return;
        };

        // Turn 1: 5 tokens (1 full block + 1 partial-block token).
        let tokens_t1: [u32; 5] = [10, 20, 30, 40, 50];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();

        // Snapshot the block table BEFORE finalize.
        let blocks_before: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(
            blocks_before.len(),
            2,
            "5 tokens at block_size=4 must occupy 2 blocks (1 full + 1 partial)"
        );

        // Finalize but keep live.
        let registered = adapter.finalize_turn_keep_live(&[], 0).unwrap();
        assert_eq!(
            registered, 1,
            "exactly 1 full block (4 tokens) is eligible for cross-request registration; \
             the trailing partial block stays unregistered"
        );

        // The block_table must STILL be populated AND identical to the
        // snapshot — no release happened.
        assert!(
            adapter.block_table().is_some(),
            "block_table must remain populated after finalize_turn_keep_live"
        );
        let blocks_after: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(
            blocks_before, blocks_after,
            "block_table contents must be byte-identical before and after \
             finalize_turn_keep_live"
        );

        // Recorded tokens stay intact.
        assert_eq!(adapter.request_tokens(), &tokens_t1);
        // is_live_for_continue must report true (block_table is Some AND
        // already_registered is true).
        assert!(adapter.is_live_for_continue());

        // Cleanup.
        adapter.release_request().unwrap();
    }

    #[test]
    fn test_released_partial_tail_is_not_cross_request_reusable() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_released_partial_tail_is_not_cross_request_reusable: Metal unavailable"
            );
            return;
        };

        let tokens: Vec<u32> = (1..=7).collect();
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        let block_ids: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|block| block.block_id)
            .collect();
        assert_eq!(block_ids.len(), 2, "seven tokens require full + partial");
        let full_block_id = block_ids[0];
        let partial_block_id = block_ids[1];

        assert_eq!(
            adapter.register_full_blocks_for_reuse(&[], 0).unwrap(),
            1,
            "only the four-token full block may be published"
        );
        adapter.release_request().unwrap();

        adapter.reset_for_new_request(2).unwrap();
        let hit = adapter
            .find_cached_prefix(&tokens, &[], 0, false)
            .expect("cross-request lookup");
        assert_eq!(hit.cached_token_count, 4);
        assert_eq!(adapter.cached_token_count(), 4);
        assert_eq!(hit.blocks.len(), 1);
        assert_eq!(hit.blocks[0].block_id, full_block_id);
        assert_ne!(
            hit.blocks[0].block_id, partial_block_id,
            "the released partial tail must never be authoritative for a cache hit"
        );
        assert_eq!(adapter.request_tokens(), &tokens[..4]);
        assert_eq!(adapter.block_table().unwrap().num_tokens(), 4);
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 1);
        adapter.release_request().unwrap();
    }

    /// Idempotency: calling `finalize_turn_keep_live` twice in a row is
    /// a no-op the second time. Same contract as the underlying
    /// `register_full_blocks_for_reuse`.
    #[test]
    fn test_finalize_turn_keep_live_idempotent() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_finalize_turn_keep_live_idempotent: Metal unavailable");
            return;
        };

        let tokens: [u32; 4] = [1, 2, 3, 4];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();

        let first = adapter.finalize_turn_keep_live(&[], 0).unwrap();
        assert_eq!(first, 1);
        let second = adapter.finalize_turn_keep_live(&[], 0).unwrap();
        assert_eq!(second, 0, "second call must be a no-op");

        adapter.release_request().unwrap();
    }

    /// `continue_turn` validates the new prompt strictly extends the
    /// recorded tokens, allocates only the gap blocks beyond live
    /// capacity, and resets the registration flag.
    #[test]
    fn test_continue_turn_extends_live_state() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_continue_turn_extends_live_state: Metal unavailable");
            return;
        };

        // Turn 1: 5 tokens, 2 blocks (1 full + 1 partial holding 1 token).
        let tokens_t1: [u32; 5] = [10, 20, 30, 40, 50];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let block_ids_t1: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(block_ids_t1.len(), 2);

        // Turn 2: prompt extends turn 1 by 5 tokens (10 total).
        // Block budget: 10 prompt + 0 decode = 10 / 4 = ceil(2.5) = 3 blocks.
        // Live capacity is already 2 blocks (8 tokens), so continue_turn
        // must allocate exactly 1 more block.
        let tokens_t2: [u32; 10] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        let (prior_count, newly_allocated) = adapter
            .continue_turn(&tokens_t2, tokens_t2.len() as u32)
            .unwrap();

        assert_eq!(
            prior_count, 5,
            "prior_count must equal turn 1's recorded length"
        );
        assert_eq!(
            newly_allocated, 1,
            "live capacity = 2 blocks (8 tokens); 10-token budget needs 3; allocate 1 more"
        );

        // The first 2 block IDs must be unchanged (same blocks); a 3rd
        // block ID must have been appended.
        let block_ids_t2: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(block_ids_t2.len(), 3);
        assert_eq!(
            &block_ids_t2[..2],
            &block_ids_t1[..],
            "the first 2 blocks must be the same physical blocks (partial K/V preserved)"
        );

        // Now the model would `record_tokens` for the suffix (5 new
        // tokens) and forward — but we don't simulate that here. We can
        // assert that the `already_registered` flag was cleared so a
        // future `finalize_turn_keep_live` will run.
        assert!(
            !adapter.is_live_for_continue(),
            "continue_turn must clear already_registered so the next \
             finalize_turn_keep_live runs"
        );

        adapter.release_request().unwrap();
    }

    #[test]
    fn test_prepare_turn_uses_live_continuation_then_fresh_reset_on_divergence() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_prepare_turn_uses_live_continuation_then_fresh_reset_on_divergence: Metal unavailable"
            );
            return;
        };

        let tokens_t1: [u32; 5] = [10, 20, 30, 40, 50];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let tokens_t2: [u32; 6] = [10, 20, 30, 40, 50, 60];
        let plan = adapter
            .prepare_turn(0, &tokens_t2, tokens_t2.len() as u32, true, &[], 0, false)
            .unwrap();
        assert_eq!(plan.reason, PagedTurnPlanReason::ContinuedLivePrefix);
        assert!(plan.continued_live_prefix);
        assert_eq!(plan.cached_prefix_len, 5);
        assert_eq!(plan.suffix_len, 1);

        adapter.record_tokens(&tokens_t2[5..]).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let diverged: [u32; 6] = [10, 20, 30, 41, 50, 60];
        let plan = adapter
            .prepare_turn(0, &diverged, diverged.len() as u32, true, &[], 0, false)
            .unwrap();
        assert_eq!(plan.reason, PagedTurnPlanReason::FreshReset);
        assert!(!plan.continued_live_prefix);
        assert_eq!(plan.cached_prefix_len, 0);
        assert_eq!(plan.suffix_len, diverged.len() as u32);

        adapter.release_request().unwrap();
    }

    #[test]
    fn test_prepare_turn_never_continues_live_state_across_cache_salts() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_prepare_turn_never_continues_live_state_across_cache_salts: Metal unavailable"
            );
            return;
        };

        let tokens_t1: [u32; 5] = [10, 20, 30, 40, 50];
        adapter.reset_for_new_request(0).unwrap();
        adapter.find_cached_prefix(&[], &[], 11, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();
        adapter.finalize_turn_keep_live(&[], 11).unwrap();

        let tokens_t2: [u32; 6] = [10, 20, 30, 40, 50, 60];
        let plan = adapter
            .prepare_turn(0, &tokens_t2, tokens_t2.len() as u32, true, &[], 22, false)
            .unwrap();
        assert_eq!(plan.reason, PagedTurnPlanReason::FreshReset);
        assert!(!plan.continued_live_prefix);
        assert_eq!(plan.cached_prefix_len, 0);
        assert_eq!(plan.suffix_len, tokens_t2.len() as u32);

        adapter.release_request().unwrap();
    }

    #[test]
    fn test_prepare_turn_with_max_cache_hit_tokens_recomputes_exact_live_suffix() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_prepare_turn_with_max_cache_hit_tokens_recomputes_exact_live_suffix: Metal unavailable"
            );
            return;
        };

        let tokens: [u32; 5] = [10, 20, 30, 40, 50];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let plan = adapter
            .prepare_turn_with_max_cache_hit_tokens(
                0,
                &tokens,
                tokens.len() as u32,
                true,
                &[],
                0,
                false,
                tokens.len() as u32 - 1,
            )
            .unwrap();

        assert_eq!(plan.reason, PagedTurnPlanReason::FreshReset);
        assert!(!plan.continued_live_prefix);
        assert_eq!(plan.cached_prefix_len, 4);
        assert_eq!(plan.suffix_len, 1);
        assert_eq!(adapter.current_token_count(), 4);

        adapter.release_request().unwrap();
    }

    #[test]
    fn test_restart_prepared_turn_cold_per_block_discards_candidate_hit() {
        let allocator = new_allocator(6, 4);
        let tokens: Vec<u32> = (1..=8).collect();
        let per_block = vec![vec![0xA11C_E001], Vec::new()];
        seed_prefix_cache_per_block(&allocator, &tokens, 4, &per_block);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_restart_prepared_turn_cold_per_block_discards_candidate_hit: Metal unavailable"
            );
            return;
        };

        let candidate = adapter
            .prepare_turn_per_block_with_max_cache_hit_tokens(
                7,
                &tokens,
                tokens.len() as u32,
                true,
                &per_block,
                0,
                false,
                tokens.len() as u32 - 1,
            )
            .expect("prepare image-keyed cache candidate");
        assert_eq!(candidate.cached_prefix_len, 4);
        assert_eq!(adapter.request_tokens(), &tokens[..4]);

        let cold = adapter
            .restart_prepared_turn_cold_per_block(7, &tokens, tokens.len() as u32, &per_block, 0)
            .expect("downgrade candidate to cold prefill");
        assert_eq!(cold.cached_prefix_len, 0);
        assert_eq!(cold.cached_blocks, 0);
        assert_eq!(cold.allocated_blocks, 2);
        assert_eq!(cold.suffix_len, tokens.len() as u32);
        assert!(adapter.request_tokens().is_empty());
        assert_eq!(adapter.block_table().unwrap().num_blocks(), 2);
        adapter.release_request().unwrap();
    }

    #[test]
    fn test_prepare_turn_allocation_error_releases_attached_prefix_blocks() {
        // The candidate occupies one cached block while an unrelated cached
        // chain occupies the remaining two physical blocks. The candidate hit
        // therefore attaches successfully, but its one-block suffix cannot be
        // allocated. Preparation must detach the candidate request reference
        // before returning the error.
        let allocator = new_allocator(3, 4);
        let cached_tokens: Vec<u32> = (1..=4).collect();
        let prompt_tokens: Vec<u32> = (1..=8).collect();
        let cached_keys = vec![vec![0xA11C_E001]];
        let prompt_keys = vec![vec![0xA11C_E001], Vec::new()];
        seed_prefix_cache_per_block(&allocator, &cached_tokens, 4, &cached_keys);
        let unrelated_tokens: Vec<u32> = (101..=108).collect();
        let unrelated_keys = vec![vec![0xDEAD_BEEF], Vec::new()];
        seed_prefix_cache_per_block(&allocator, &unrelated_tokens, 4, &unrelated_keys);
        let held_unrelated = {
            let mut guard = allocator.lock().unwrap();
            let (blocks, cached) =
                guard.find_longest_cache_hit_per_block(&unrelated_tokens, 4, &unrelated_keys, 0);
            assert_eq!(cached, unrelated_tokens.len());
            blocks
        };
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_prepare_turn_allocation_error_releases_attached_prefix_blocks: Metal unavailable"
            );
            return;
        };

        let error = adapter
            .prepare_turn_per_block_with_max_cache_hit_tokens(
                9,
                &prompt_tokens,
                prompt_tokens.len() as u32,
                true,
                &prompt_keys,
                0,
                false,
                prompt_tokens.len() as u32 - 1,
            )
            .expect_err("one-block suffix must exhaust the fully cached pool");
        assert!(error.contains("could not reserve 1 block(s)"), "{error}");
        assert!(adapter.block_table().is_none());
        assert!(adapter.request_tokens().is_empty());
        assert_eq!(adapter.cached_token_count(), 0);
        assert_eq!(adapter.release_request().unwrap(), 0);

        // The prefix-cache's logical reference remains valid; only the failed
        // request reference was removed.
        let retry = adapter
            .prepare_turn_per_block_with_max_cache_hit_tokens(
                10,
                &cached_tokens,
                cached_tokens.len() as u32,
                true,
                &cached_keys,
                0,
                false,
                cached_tokens.len() as u32,
            )
            .expect("cached prefix remains reusable after failed request cleanup");
        assert_eq!(retry.cached_prefix_len, cached_tokens.len() as u32);
        adapter.release_request().unwrap();
        let mut guard = allocator.lock().unwrap();
        for block in held_unrelated {
            guard.free(block);
        }
    }

    /// `continue_turn` rejects a prompt that does NOT strictly extend
    /// the recorded tokens. The caller must `release_request` and start
    /// over (the flat path's "verify_cache_prefix == 0" miss case).
    #[test]
    fn test_continue_turn_rejects_diverged_prompt() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_continue_turn_rejects_diverged_prompt: Metal unavailable");
            return;
        };

        let tokens_t1: [u32; 4] = [10, 20, 30, 40];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        // Diverged prompt — token at index 2 differs.
        let diverged: [u32; 5] = [10, 20, 99, 40, 50];
        let err = adapter.continue_turn(&diverged, diverged.len() as u32);
        assert!(
            err.is_err(),
            "continue_turn must reject a prompt that does not extend request_tokens"
        );

        // Shorter prompt that's a prefix is also rejected (no extension).
        let shorter: [u32; 3] = [10, 20, 30];
        let err = adapter.continue_turn(&shorter, shorter.len() as u32);
        assert!(err.is_err(), "shorter-than-live prompt must be rejected");

        adapter.release_request().unwrap();
    }

    /// `continue_turn` rejects calls before `finalize_turn_keep_live` —
    /// the partial block K/V we want to preserve isn't "live for continue"
    /// until the prior turn has been finalized.
    #[test]
    fn test_continue_turn_requires_prior_finalize() {
        let allocator = new_allocator(8, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!("skipping test_continue_turn_requires_prior_finalize: Metal unavailable");
            return;
        };

        let tokens_t1: [u32; 4] = [1, 2, 3, 4];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter
            .allocate_suffix_blocks(tokens_t1.len() as u32)
            .unwrap();
        adapter.record_tokens(&tokens_t1).unwrap();
        // NOTE: no finalize_turn_keep_live.

        let extended: [u32; 5] = [1, 2, 3, 4, 5];
        let err = adapter.continue_turn(&extended, extended.len() as u32);
        assert!(
            err.is_err(),
            "continue_turn before finalize_turn_keep_live must error"
        );

        adapter.release_request().unwrap();
    }

    /// Multi-turn scenario: live blocks across turns must remain stable
    /// (same physical block IDs for the full and partial blocks of the
    /// prior turn). This is the regression test that captures the bug
    /// the new finalize/continue pair fixes.
    #[test]
    fn test_finalize_continue_keeps_partial_block_alive_across_turns() {
        let allocator = new_allocator(16, 4);
        let Some(mut adapter) = maybe_adapter(Arc::clone(&allocator), 4) else {
            eprintln!(
                "skipping test_finalize_continue_keeps_partial_block_alive_across_turns: \
                 Metal unavailable"
            );
            return;
        };

        // Turn 1: 7 tokens → 1 full block (4) + 1 partial block (3 tokens).
        let t1: [u32; 7] = [1, 2, 3, 4, 5, 6, 7];
        adapter.reset_for_new_request(0).unwrap();
        let _ = adapter.find_cached_prefix(&[], &[], 0, false).unwrap();
        adapter.allocate_suffix_blocks(t1.len() as u32).unwrap();
        adapter.record_tokens(&t1).unwrap();
        adapter.finalize_turn_keep_live(&[], 0).unwrap();

        let t1_block_ids: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(t1_block_ids.len(), 2);
        let partial_block_id_t1 = t1_block_ids[1];

        // Turn 2: extend prompt by 5 more → 12 tokens, 3 blocks.
        let t2: [u32; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let (prior, newly) = adapter.continue_turn(&t2, t2.len() as u32).unwrap();
        assert_eq!(prior, 7);
        assert!(
            newly >= 1,
            "must allocate at least 1 more block for the extension"
        );

        let t2_block_ids: Vec<u32> = adapter
            .block_table()
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert!(t2_block_ids.len() >= 3);

        // CRITICAL: the partial block from turn 1 must still be in the
        // table at the same index with the same physical block_id.
        // Without `finalize_turn_keep_live`, the prior implementation
        // would `release_request` here, dropping that block (its K/V
        // would be re-prefilled via parallel SDPA on turn 2 → BF16
        // reduction-order mismatch with sequential decode → token
        // divergence vs. the flat path).
        assert_eq!(
            t2_block_ids[1], partial_block_id_t1,
            "turn 1's partial block must be preserved across turns; got block_id {} \
             expected {}",
            t2_block_ids[1], partial_block_id_t1,
        );
        assert_eq!(
            t2_block_ids[0], t1_block_ids[0],
            "turn 1's full block must also be preserved across turns"
        );

        adapter.release_request().unwrap();
    }

    /// `build_paged_attention_inputs` returns the 6 MxArrays with FIXED
    /// compile-time shapes. Verifies the sentinel-padding contract for
    /// `block_table` (-1) and `slot_mapping` (-1). Skipped on no-Metal
    /// hosts (the underlying `LayerKVPool::new_for_test` needs Metal,
    /// per `maybe_test_pool`).
    #[test]
    fn test_build_paged_attention_inputs_basic() {
        let block_size = 8u32;
        let num_blocks = 8u32;
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let Some(mut adapter) = maybe_adapter(allocator, block_size) else {
            eprintln!("skipping test_build_paged_attention_inputs_basic: Metal unavailable");
            return;
        };

        adapter.reset_for_new_request(0).unwrap();
        let prompt: Vec<u32> = (0..18).collect();
        adapter
            .find_cached_prefix(&prompt, &[], 0, false)
            .expect("prefix lookup");
        adapter.allocate_suffix_blocks(prompt.len() as u32).unwrap();
        adapter.record_tokens(&prompt).unwrap();

        // Shape parameters that the model wrapper picks for the compiled
        // forward graph: 64 max_blocks_per_seq, 32 chunk_size_max.
        let inputs = adapter
            .build_paged_attention_inputs(
                /*num_new_tokens=*/ 18, /*chunk_size_max=*/ 32,
                /*max_blocks_per_seq=*/ 64,
            )
            .expect("build inputs");

        // 1. offset_arr: [1] int32, value = 0 (this is the only chunk, so
        //    first new token starts at position 0).
        assert_eq!(inputs.offset_arr.ndim().unwrap(), 1);
        assert_eq!(inputs.offset_arr.shape_at(0).unwrap(), 1);
        assert_eq!(
            inputs.offset_arr.dtype().unwrap(),
            mlx_core::array::DType::Int32
        );

        // 2. block_table: [1, 64] int32. n_blocks = ceil(18/8) = 3.
        assert_eq!(inputs.block_table.ndim().unwrap(), 2);
        assert_eq!(inputs.block_table.shape_at(0).unwrap(), 1);
        assert_eq!(inputs.block_table.shape_at(1).unwrap(), 64);
        assert_eq!(
            inputs.block_table.dtype().unwrap(),
            mlx_core::array::DType::Int32
        );

        // 3. slot_mapping: [32] int64. (DType enum exposes only the
        //    inference-relevant codes; int64 is intentionally absent so we
        //    don't read it back here. The kernel-side input contract is
        //    `paged_kv_write(slot_mapping, ..., dtype=int64)` enforced in
        //    the factory validation.)
        assert_eq!(inputs.slot_mapping.ndim().unwrap(), 1);
        assert_eq!(inputs.slot_mapping.shape_at(0).unwrap(), 32);

        // 4. num_valid_tokens / num_valid_blocks / seq_lens — all [1] int32.
        for arr in [
            &inputs.num_valid_tokens,
            &inputs.num_valid_blocks,
            &inputs.seq_lens,
        ] {
            assert_eq!(arr.ndim().unwrap(), 1);
            assert_eq!(arr.shape_at(0).unwrap(), 1);
            assert_eq!(arr.dtype().unwrap(), mlx_core::array::DType::Int32);
        }

        adapter.release_request().unwrap();
    }

    /// Rejects compile-time bound violations: `num_new_tokens` exceeding
    /// `chunk_size_max` (model needs to recompile for a larger chunk),
    /// `block_table.num_blocks()` exceeding `max_blocks_per_seq` (model
    /// needs to recompile for a longer max_seq_len), and
    /// `num_new_tokens` exceeding the recorded count (caller missed
    /// record_tokens). All three are caller bugs that must surface as
    /// errors rather than corrupt the compiled graph's input shape.
    #[test]
    fn test_build_paged_attention_inputs_rejects_bound_violations() {
        let block_size = 8u32;
        let num_blocks = 8u32;
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let Some(mut adapter) = maybe_adapter(allocator, block_size) else {
            eprintln!(
                "skipping test_build_paged_attention_inputs_rejects_bound_violations: Metal \
                 unavailable"
            );
            return;
        };

        adapter.reset_for_new_request(0).unwrap();
        let prompt: Vec<u32> = (0..16).collect();
        adapter.find_cached_prefix(&prompt, &[], 0, false).unwrap();
        adapter.allocate_suffix_blocks(prompt.len() as u32).unwrap();
        adapter.record_tokens(&prompt).unwrap();

        // chunk_size_max smaller than the requested chunk → reject.
        let err = match adapter.build_paged_attention_inputs(16, 8, 64) {
            Err(e) => e,
            Ok(_) => panic!("must reject chunk overflow"),
        };
        assert!(
            err.contains("chunk_size_max"),
            "expected chunk error, got: {err}"
        );

        // num_new_tokens > recorded → reject.
        let err = match adapter.build_paged_attention_inputs(20, 32, 64) {
            Err(e) => e,
            Ok(_) => panic!("must reject token overflow"),
        };
        assert!(
            err.contains("recorded token count"),
            "expected recorded-count error, got: {err}"
        );

        // max_blocks_per_seq too small for current request (n_blocks=2,
        // we ask for 1) → reject.
        let err = match adapter.build_paged_attention_inputs(16, 32, 1) {
            Err(e) => e,
            Ok(_) => panic!("must reject max_blocks_per_seq overflow"),
        };
        assert!(
            err.contains("max_blocks_per_seq"),
            "expected blocks-per-seq error, got: {err}"
        );

        adapter.release_request().unwrap();
    }

    /// No active request → reject. Callers must `reset_for_new_request`
    /// before building inputs (the bundle has no meaning without an
    /// active block_table).
    #[test]
    fn test_build_paged_attention_inputs_no_active_request() {
        let block_size = 8u32;
        let num_blocks = 4u32;
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let Some(adapter) = maybe_adapter(allocator, block_size) else {
            eprintln!(
                "skipping test_build_paged_attention_inputs_no_active_request: Metal unavailable"
            );
            return;
        };

        let err = match adapter.build_paged_attention_inputs(1, 32, 64) {
            Err(e) => e,
            Ok(_) => panic!("must reject without active request"),
        };
        assert!(
            err.contains("reset_for_new_request"),
            "expected lifecycle error, got: {err}"
        );
    }

    /// Zero-token chunk produces a fully-sentinel slot_mapping. This is
    /// the entry-point shape every model can use to bootstrap an empty
    /// dispatch (e.g. the trivial first call before any prefill data
    /// arrives).
    #[test]
    fn test_build_paged_attention_inputs_zero_chunk() {
        let block_size = 8u32;
        let num_blocks = 4u32;
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let Some(mut adapter) = maybe_adapter(allocator, block_size) else {
            eprintln!("skipping test_build_paged_attention_inputs_zero_chunk: Metal unavailable");
            return;
        };
        adapter.reset_for_new_request(0).unwrap();

        // No prefix, no suffix, no recorded tokens → zero chunk should
        // succeed (every model's first-step path).
        let inputs = adapter
            .build_paged_attention_inputs(0, 16, 32)
            .expect("zero-chunk inputs");
        // num_valid_tokens = 0
        assert_eq!(inputs.num_valid_tokens.ndim().unwrap(), 1);
        assert_eq!(
            inputs.num_valid_tokens.shape_at(0).unwrap(),
            1,
            "num_valid_tokens shape is [1]"
        );
        // slot_mapping shape stays at chunk_size_max regardless of chunk.
        assert_eq!(inputs.slot_mapping.shape_at(0).unwrap(), 16);

        adapter.release_request().unwrap();
    }

    /// `k_scale_array` / `v_scale_array` return a `[1]` fp32 array
    /// containing `1.0`.
    /// The unit test pins:
    /// - shape `[1]` and dtype `Float32` (the strict factory contract;
    ///   wrong shape/dtype throws at the C++ paged-ops validator),
    /// - **scalar value `1.0`** (the no-op contract; a regression returning
    ///   `[2.0]` would silently scale every paged write by 2x without
    ///   any other test catching it),
    /// - **cross-layer consistency** (layer 0 must equal layer 1; every
    ///   layer must hand out the same `1.0` scalar).
    ///
    /// The accessor body builds a CPU-side fp32 array via `from_float32`,
    /// which routes through `allocator::malloc` and on macOS goes through
    /// `metal::allocator()`. On a no-Metal host that constructor throws —
    /// so we can't exercise the accessor at all without Metal. We keep
    /// the early-return pattern but ALSO emit an explicit skip message
    /// so a regression on a no-Metal CI runner is not silently masked.
    #[test]
    fn k_v_scale_arrays_default_to_one_when_no_manager() {
        let allocator = new_allocator(8, 16);
        let Some(mut adapter) = maybe_adapter(allocator, 16) else {
            // No-Metal host: the accessor body itself would fail at
            // `MxArray::from_float32` because allocator::malloc routes
            // through metal::allocator(). Skip cleanly.
            eprintln!(
                "skipping k_v_scale_arrays_default_to_one_when_no_manager: Metal unavailable"
            );
            return;
        };

        // Collect both layers' scales so we can also assert layer-pair
        // consistency at the end.
        let k0 = adapter
            .k_scale_array(0)
            .expect("k_scale_array(0) must succeed");
        let k1 = adapter
            .k_scale_array(1)
            .expect("k_scale_array(1) must succeed");
        let v0 = adapter
            .v_scale_array(0)
            .expect("v_scale_array(0) must succeed");
        let v1 = adapter
            .v_scale_array(1)
            .expect("v_scale_array(1) must succeed");

        for (label, arr) in [("k0", &k0), ("k1", &k1), ("v0", &v0), ("v1", &v1)] {
            let ndim = arr.ndim().unwrap_or_else(|e| panic!("{label} ndim: {e:?}"));
            assert_eq!(ndim, 1, "{label} must be rank 1");
            let dim0 = arr
                .shape_at(0)
                .unwrap_or_else(|e| panic!("{label} shape_at(0): {e:?}"));
            assert_eq!(dim0, 1, "{label} must have shape [1]");
            let dtype = arr
                .dtype()
                .unwrap_or_else(|e| panic!("{label} dtype: {e:?}"));
            assert_eq!(dtype, DType::Float32, "{label} must be float32");
            // Scalar VALUE check. The factory contract says these are
            // no-op placeholders = 1.0.
            // A regression returning [2.0f32] would still pass shape+dtype
            // but break paged kernels by silently scaling K/V writes.
            // `item_at_float32(0)` reads the CPU buffer directly (no GPU
            // eval needed because `from_float32` initializes the data
            // inline).
            let val = arr
                .item_at_float32(0)
                .unwrap_or_else(|e| panic!("{label} item_at_float32(0): {e:?}"));
            assert_eq!(val, 1.0_f32, "{label} must be exactly 1.0 (got {val})");
        }

        // Cross-layer consistency: every layer must hand out `1.0`, so
        // layer 0 must equal layer 1.
        let k0_val = k0.item_at_float32(0).unwrap();
        let k1_val = k1.item_at_float32(0).unwrap();
        let v0_val = v0.item_at_float32(0).unwrap();
        let v1_val = v1.item_at_float32(0).unwrap();
        assert_eq!(
            k0_val, k1_val,
            "k_scale must be identical across layers (both 1.0)"
        );
        assert_eq!(
            v0_val, v1_val,
            "v_scale must be identical across layers (both 1.0)"
        );
    }

    /// Under the governor a pool growth is an allocation of the scope's
    /// claim: refused, the pool stays and the claim's refusal holds the
    /// extent's bytes and the grow's transient; outside any scope it is
    /// refused too.
    /// Mutation G1: bypass the governor (the probe decides) → red (grows).
    #[cfg(target_os = "macos")]
    #[test]
    fn pool_grow_asks_the_governor() {
        use mlx_core::engine::governor::governor::{
            Failure, Governor, GovernorIo, HostSample, MemoryStats, ModelRegistration, Scope,
            whole_turn_spec,
        };
        use mlx_core::engine::governor::host::{HostMemory, Pressure, spare_reserve_bytes};

        const G: u64 = 1 << 30;
        const PHYSICAL: u64 = 32 * G;

        struct FakeState {
            stats: MemoryStats,
            host: HostSample,
            now: f64,
            sleeps: u32,
            mlx_limit: u64,
            limits: Vec<u64>,
            physical: u64,
        }

        struct FakeIo {
            state: Mutex<FakeState>,
        }

        impl FakeIo {
            fn new(stats: MemoryStats, host: HostSample) -> Arc<Self> {
                Arc::new(Self {
                    state: Mutex::new(FakeState {
                        stats,
                        host,
                        now: 0.0,
                        sleeps: 0,
                        mlx_limit: 50 * G,
                        limits: Vec::new(),
                        physical: PHYSICAL,
                    }),
                })
            }

            fn with<R>(&self, f: impl FnOnce(&mut FakeState) -> R) -> R {
                f(&mut self.state.lock().unwrap())
            }
        }

        impl GovernorIo for FakeIo {
            fn stats(&self) -> MemoryStats {
                self.with(|state| state.stats)
            }

            fn host(&self) -> HostSample {
                self.with(|state| state.host)
            }

            fn now(&self) -> f64 {
                self.with(|state| state.now)
            }

            fn sleep(&self, seconds: f64) {
                self.with(|state| {
                    state.sleeps += 1;
                    state.now += seconds;
                });
            }

            fn clear_cache(&self) {
                self.with(|state| state.stats.cache = 0);
            }

            fn set_memory_limit(&self, bytes: u64) -> u64 {
                self.with(|state| {
                    state.limits.push(bytes);
                    std::mem::replace(&mut state.mlx_limit, bytes)
                })
            }

            fn physical_memory(&self) -> u64 {
                self.with(|state| state.physical)
            }
        }

        fn host(headroom: u64, pressure: Pressure) -> HostSample {
            let spare = spare_reserve_bytes(PHYSICAL) + headroom;
            HostSample {
                memory: Some(HostMemory {
                    available: spare,
                    spare,
                }),
                pressure: Some(pressure),
            }
        }

        fn stats(active: u64) -> MemoryStats {
            MemoryStats {
                active,
                pools: 0,
                cache: 0,
            }
        }

        fn model(hard_budget: u64, untracked: u64) -> ModelRegistration {
            ModelRegistration {
                model_id: 7,
                hard_budget,
                untracked,
                page_bytes: G / 4,
            }
        }

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 8,
            num_kv_heads: 1,
            head_size: 64,
            num_layers: 2,
            gpu_memory_mb: 256,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            cfg,
            4,
            16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                eprintln!("skipping pool_grow_asks_the_governor: {e}");
                return;
            }
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(4, 16, 8)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 8)
            .expect("adapter");
        adapter.set_extent_growth(3);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        let io = FakeIo::new(stats(G), host(32 * G, Pressure::Normal));
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
        let _model = governor.register_model(model(G + 1, 0)).expect("register");
        adapter.set_admission(Arc::new(governor));
        let layers = pool.layer_bytes();
        let new_layer = pool.layer_bytes_for(7).expect("layer bytes");
        let want = (new_layer * layers.len() as u64 - pool.total_bytes())
            + pool_grow_reserved_bytes(&layers, new_layer);

        let claim = governor.open(whole_turn_spec(1), 7);
        {
            let _scope = Scope::enter(claim.claim());
            assert!(!adapter.try_grow_pool(3));
        }
        assert_eq!(pool.num_blocks(), 4);
        let refusal = governor
            .ledger(|ledger| ledger.claim(claim.id()).map(|state| state.refusal))
            .expect("claim");
        assert_eq!(refusal.bytes, want);
        assert_eq!(governor.failure(claim.id()), Some(Failure::EngineBudget));

        assert!(!adapter.try_grow_pool(3), "no scope");
        assert_eq!(pool.num_blocks(), 4);
    }
}

mod compute_per_block_image_extra_keys_tests {
    //! Coverage for the multimodal extra_keys helper.
    //!
    //! Pure-CPU: no Metal, no MLX runtime, no allocator. These tests
    //! pin the algorithm so an image-aware model integration (Qwen3.5
    //! VLM, PaddleOCR-VL) can rely on a stable per-block construction
    //! contract. The integration tests for end-to-end
    //! `find_cached_prefix(extra_keys=non_empty)` round-trips live
    //! alongside the model wiring; this module validates the helper
    //! itself.

    use super::compute_per_block_image_extra_keys;
    use mlx_paged_attn::hash_tokens;

    /// Zero blocks requested → empty output regardless of input.
    #[test]
    fn zero_blocks_produces_empty_output() {
        let per_block = compute_per_block_image_extra_keys(&[(0, 0xABCD)], 0, 16);
        assert!(per_block.is_empty());
    }

    /// Zero block_size is rejected with an empty output (defensive).
    #[test]
    fn zero_block_size_returns_empty() {
        let per_block = compute_per_block_image_extra_keys(&[(0, 0xABCD)], 4, 0);
        assert!(per_block.is_empty());
    }

    /// One image entirely within a single block — the output for that
    /// block has 2*N entries (N = number of image-token positions),
    /// every other block is empty.
    #[test]
    fn single_image_within_one_block() {
        // 32 tokens, block_size = 16 → 2 blocks.
        // Image at positions 5..10 (5 tokens), all within block 0.
        let positions: Vec<(u32, u64)> = (5u32..10).map(|p| (p, 0xABCD)).collect();
        let per_block = compute_per_block_image_extra_keys(&positions, 2, 16);
        assert_eq!(per_block.len(), 2);
        // Block 0: 5 image tokens × 2 entries each = 10 u64s.
        assert_eq!(per_block[0].len(), 10);
        // Block 1: no image tokens → empty.
        assert!(per_block[1].is_empty());
        // Verify pair structure: alternating (hash, pos_within_block).
        for (i, pair) in per_block[0].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0], 0xABCD, "image hash at pair {i}");
            assert_eq!(pair[1], (5 + i) as u64, "pos_within_block at pair {i}");
        }
    }

    /// One image spanning multiple blocks — entries distribute correctly,
    /// each block gets only the entries whose absolute position falls
    /// within it. `pos_within_block` resets per block (modulo block_size).
    #[test]
    fn single_image_spanning_multiple_blocks() {
        // 48 tokens, block_size = 16 → 3 blocks.
        // Image spans positions 10..40 (30 tokens).
        // Block 0 (pos 0..16): tokens 10..16 (6 entries → 12 u64s).
        // Block 1 (pos 16..32): tokens 16..32 (16 entries → 32 u64s).
        // Block 2 (pos 32..48): tokens 32..40 (8 entries → 16 u64s).
        let positions: Vec<(u32, u64)> = (10u32..40).map(|p| (p, 0xCAFE)).collect();
        let per_block = compute_per_block_image_extra_keys(&positions, 3, 16);
        assert_eq!(per_block.len(), 3);
        assert_eq!(per_block[0].len(), 6 * 2);
        assert_eq!(per_block[1].len(), 16 * 2);
        assert_eq!(per_block[2].len(), 8 * 2);
        // Block 0: pos_within_block runs 10..16.
        for (i, pair) in per_block[0].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0], 0xCAFE);
            assert_eq!(pair[1], (10 + i) as u64);
        }
        // Block 1: pos_within_block runs 0..16 (modulo block_size).
        for (i, pair) in per_block[1].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0], 0xCAFE);
            assert_eq!(pair[1], i as u64);
        }
        // Block 2: pos_within_block runs 0..8 (token 32 → pos 0; token 39 → pos 7).
        for (i, pair) in per_block[2].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0], 0xCAFE);
            assert_eq!(pair[1], i as u64);
        }
    }

    /// Multiple images in the same block produce concatenated entries —
    /// preserving input order. Reordering the input image positions can
    /// produce different outputs (extra_keys is order-sensitive — see
    /// the `hash_tokens` doc), so production callers should sort by
    /// `token_pos` upstream.
    #[test]
    fn multiple_images_within_one_block_concat_in_input_order() {
        // 16 tokens, block_size = 16 → 1 block.
        // Image A at positions 1, 3 (hash 0xAA).
        // Image B at positions 5, 7 (hash 0xBB).
        let positions: Vec<(u32, u64)> = vec![(1, 0xAA), (3, 0xAA), (5, 0xBB), (7, 0xBB)];
        let per_block = compute_per_block_image_extra_keys(&positions, 1, 16);
        assert_eq!(per_block.len(), 1);
        assert_eq!(per_block[0], vec![0xAA, 1, 0xAA, 3, 0xBB, 5, 0xBB, 7]);
    }

    /// Out-of-range positions (>= num_blocks * block_size) are silently
    /// skipped. Defensive guard — production callers should validate
    /// upstream.
    #[test]
    fn out_of_range_positions_are_skipped() {
        // 2 blocks × block_size 16 = 32 valid positions [0, 32).
        let positions: Vec<(u32, u64)> = vec![
            (0, 0xAA),  // block 0 — kept
            (31, 0xBB), // block 1 — kept
            (32, 0xCC), // out of range — dropped
            (1000, 0xDD),
        ];
        let per_block = compute_per_block_image_extra_keys(&positions, 2, 16);
        assert_eq!(per_block.len(), 2);
        assert_eq!(per_block[0], vec![0xAA, 0]);
        assert_eq!(per_block[1], vec![0xBB, 15]);
    }

    /// Identical text + identical images → identical per-block extra_keys.
    /// Cache-reuse property: two requests with the same prefix and same
    /// image set must hit the same block hashes.
    #[test]
    fn identical_text_and_images_produce_identical_extra_keys() {
        let positions_a: Vec<(u32, u64)> = (5u32..10).map(|p| (p, 0xABCD)).collect();
        let positions_b: Vec<(u32, u64)> = (5u32..10).map(|p| (p, 0xABCD)).collect();
        let a = compute_per_block_image_extra_keys(&positions_a, 2, 16);
        let b = compute_per_block_image_extra_keys(&positions_b, 2, 16);
        assert_eq!(a, b);
    }

    /// Identical text + DIFFERENT images → different per-block extra_keys
    /// for blocks containing image positions. The cache-isolation property:
    /// a stale image's KV state must not be reused for a request with a
    /// different image at the same positions.
    #[test]
    fn identical_text_with_different_images_produces_different_extra_keys() {
        let positions_image_a: Vec<(u32, u64)> = (5u32..10).map(|p| (p, 0xAAAA)).collect();
        let positions_image_b: Vec<(u32, u64)> = (5u32..10).map(|p| (p, 0xBBBB)).collect();
        let a = compute_per_block_image_extra_keys(&positions_image_a, 2, 16);
        let b = compute_per_block_image_extra_keys(&positions_image_b, 2, 16);

        // Block 0 contains the images — must differ.
        assert_ne!(
            a[0], b[0],
            "block 0 carries image positions; different image hashes must produce different keys"
        );
        // Block 1 contains no image positions — both empty (equal).
        assert_eq!(a[1], b[1]);
        assert!(a[1].is_empty());
    }

    /// End-to-end with `hash_tokens`: per-block extra_keys must produce
    /// distinct block hashes when only the image hash differs. This is
    /// the load-bearing property the helper exists for — pinning it
    /// alongside the helper itself catches API drift in either direction.
    #[test]
    fn extra_keys_change_block_hash_under_image_swap() {
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

        // Both requests have the same text but different image hashes
        // pointing at the same token positions inside this block.
        let pos_image_a: Vec<(u32, u64)> = vec![(2, 0xAAAA), (3, 0xAAAA)];
        let pos_image_b: Vec<(u32, u64)> = vec![(2, 0xBBBB), (3, 0xBBBB)];

        let extra_a = compute_per_block_image_extra_keys(&pos_image_a, 1, 16);
        let extra_b = compute_per_block_image_extra_keys(&pos_image_b, 1, 16);

        // The block hash must differ even though the tokens match exactly.
        let hash_a = hash_tokens(&tokens, 0, &extra_a[0]);
        let hash_b = hash_tokens(&tokens, 0, &extra_b[0]);
        assert_ne!(
            hash_a, hash_b,
            "block hash MUST differ when image hash differs at the same positions; \
             otherwise paged-prefix-cache would reuse stale image KV state"
        );

        // And same-image requests MUST produce the same hash (the cache-
        // reuse half of the contract).
        let pos_image_a_again: Vec<(u32, u64)> = vec![(2, 0xAAAA), (3, 0xAAAA)];
        let extra_a_again = compute_per_block_image_extra_keys(&pos_image_a_again, 1, 16);
        let hash_a_again = hash_tokens(&tokens, 0, &extra_a_again[0]);
        assert_eq!(
            hash_a, hash_a_again,
            "block hash must be stable for identical text + identical images"
        );
    }

    /// Text-only baseline: an empty extra_keys helper output must produce
    /// the same `hash_tokens` result as passing `&[]` directly. Guards
    /// against API drift that would silently change text-only hashes
    /// (which would invalidate every existing prefix-cache entry).
    #[test]
    fn text_only_helper_matches_empty_extra_keys() {
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let per_block = compute_per_block_image_extra_keys(&[], 1, 16);
        let hash_via_helper = hash_tokens(&tokens, 0, &per_block[0]);
        let hash_via_empty = hash_tokens(&tokens, 0, &[]);
        assert_eq!(
            hash_via_helper, hash_via_empty,
            "text-only path must hash identically whether extra_keys came from this \
             helper or was passed as &[] directly"
        );
    }
}

mod gpu_paged_parity_tests {
    use super::*;
    use mlx_paged_attn::PageLayout;
    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::prefill_plan::Pass;

    fn gpu_available() -> bool {
        mlx_core::accelerator::host_has_metal() || mlx_core::accelerator::cuda_ops_available()
    }

    fn splitmix_values(count: usize, seed: u64, amplitude: f32) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) / ((1u64 << 24) as f32);
                (u * 2.0 - 1.0) * amplitude
            })
            .collect()
    }

    fn read_f32(array: &MxArray) -> Vec<f32> {
        array
            .astype(DType::Float32)
            .and_then(|a| a.to_float32())
            .expect("read_f32")
            .to_vec()
    }

    fn to_io_array_and_host(values: &[f32], shape: &[i64], io_dtype: DType) -> (MxArray, Vec<f32>) {
        let arr = MxArray::from_float32(values, shape)
            .and_then(|a| a.astype(io_dtype))
            .expect("to_io_array");
        let host = read_f32(&arr);
        (arr, host)
    }

    fn quantize_row_sym_int8(row: &[f32]) -> (Vec<f32>, f32) {
        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if max_abs <= f32::from_bits(0x0d80_0000) {
            return (vec![0.0f32; row.len()], 0.0f32);
        }
        let scale = max_abs / 127.0f32;
        let codes = row
            .iter()
            .map(|&v| (v / scale).round_ties_even().clamp(-127.0f32, 127.0f32))
            .collect();
        (codes, scale)
    }

    fn quantize_dequantize_int8_rows(rows: &[f32], num_rows: usize, head_size: usize) -> Vec<f32> {
        assert_eq!(rows.len(), num_rows * head_size);
        let mut out = vec![0.0f32; rows.len()];
        for r in 0..num_rows {
            let base = r * head_size;
            let (codes, scale) = quantize_row_sym_int8(&rows[base..base + head_size]);
            for d in 0..head_size {
                out[base + d] = codes[d] * scale;
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn reference_attention_row(
        q_row: &[f32],
        k_data: &[f32],
        v_data: &[f32],
        kv_head: usize,
        num_kv_heads: usize,
        head_size: usize,
        start_pos: usize,
        end_pos_exclusive: usize,
        scale: f32,
        softcap: f32,
    ) -> Vec<f32> {
        assert!(start_pos < end_pos_exclusive);
        let mut scores = Vec::with_capacity(end_pos_exclusive - start_pos);
        for pos in start_pos..end_pos_exclusive {
            let k_base = (pos * num_kv_heads + kv_head) * head_size;
            let mut dot = 0.0f64;
            for d in 0..head_size {
                dot += f64::from(q_row[d]) * f64::from(k_data[k_base + d]);
            }
            let mut s = dot * f64::from(scale);
            if softcap > 0.0 {
                let cap = f64::from(softcap);
                s = cap * (s / cap).tanh();
            }
            scores.push(s);
        }
        let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let denom: f64 = weights.iter().sum();
        let mut out = vec![0.0f32; head_size];
        for (idx, &w) in weights.iter().enumerate() {
            let p = w / denom;
            let v_base = ((start_pos + idx) * num_kv_heads + kv_head) * head_size;
            for d in 0..head_size {
                out[d] += (p * f64::from(v_data[v_base + d])) as f32;
            }
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, usize) {
        assert_eq!(a.len(), b.len());
        let mut worst = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(x.is_finite(), "non-finite GPU output at index {i}: {x}");
            let diff = (x - y).abs();
            if diff > worst {
                worst = diff;
                worst_idx = i;
            }
        }
        (worst, worst_idx)
    }

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        let (worst, idx) = max_abs_diff(got, expected);
        assert!(
            worst <= tol,
            "{label}: max_abs_diff {worst:.6} > tol {tol:.6} at idx {idx} (got={}, expected={})",
            got[idx],
            expected[idx]
        );
    }

    fn make_gpu_adapter(
        block_size: u32,
        num_kv_heads: u32,
        head_size: u32,
        num_blocks: u32,
        dtype: MetalDtype,
        layout: PageLayout,
        sliding_window: u32,
    ) -> PagedKVCacheAdapter {
        let cfg = PagedAttentionConfig {
            block_size,
            num_kv_heads,
            head_size,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some(num_blocks * block_size),
            max_batch_size: Some(4),
        };
        let pool = Arc::new(
            LayerKVPool::new_with_layout(cfg, num_blocks, num_blocks, dtype, layout)
                .expect("LayerKVPool::new_with_layout"),
        );
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        if sliding_window == 0 {
            PagedKVCacheAdapter::new(allocator, pool, block_size).expect("PagedKVCacheAdapter::new")
        } else {
            PagedKVCacheAdapter::new_sliding(
                allocator,
                pool,
                block_size,
                sliding_window,
                num_blocks * block_size * 2,
            )
            .expect("PagedKVCacheAdapter::new_sliding")
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decode_case(
        label: &str,
        dtype: MetalDtype,
        layout: PageLayout,
        block_size: u32,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_size: usize,
        ctx_len: u32,
        seed: u64,
    ) {
        let io_dtype = metal_io_dtype(dtype).expect("io_dtype");
        let num_blocks = ctx_len.div_ceil(block_size) + 4;
        let mut adapter = make_gpu_adapter(
            block_size,
            num_kv_heads as u32,
            head_size as u32,
            num_blocks,
            dtype,
            layout,
            0,
        );
        adapter.reset_for_new_request(1).unwrap();
        let tokens: Vec<u32> = (0..ctx_len).map(|t| t + 10).collect();
        adapter.allocate_suffix_blocks(ctx_len).unwrap();
        adapter.record_tokens(&tokens).unwrap();

        let k_raw = splitmix_values(ctx_len as usize * num_kv_heads * head_size, seed + 1, 1.0);
        let v_raw = splitmix_values(ctx_len as usize * num_kv_heads * head_size, seed + 2, 1.0);
        let q_raw = splitmix_values(num_q_heads * head_size, seed + 3, 1.0);

        let (k_arr, k_host) = to_io_array_and_host(
            &k_raw,
            &[ctx_len as i64, num_kv_heads as i64, head_size as i64],
            io_dtype,
        );
        let (v_arr, v_host) = to_io_array_and_host(
            &v_raw,
            &[ctx_len as i64, num_kv_heads as i64, head_size as i64],
            io_dtype,
        );
        let (q_arr, q_host) =
            to_io_array_and_host(&q_raw, &[1, num_q_heads as i64, head_size as i64], io_dtype);

        adapter
            .update_keys_values_native(0, &k_arr, &v_arr, 0)
            .unwrap();
        let scale = 1.0f32 / (head_size as f32).sqrt();
        let out = adapter
            .gather_kv_for_decode_graph(0, &q_arr, scale, 0.0)
            .unwrap();
        assert_eq!(out.dtype().unwrap(), io_dtype);
        let got = read_f32(&out);

        let (k_ref, v_ref) = if dtype == MetalDtype::Int8 {
            (
                quantize_dequantize_int8_rows(&k_host, ctx_len as usize * num_kv_heads, head_size),
                quantize_dequantize_int8_rows(&v_host, ctx_len as usize * num_kv_heads, head_size),
            )
        } else {
            (k_host.clone(), v_host.clone())
        };

        let group = num_q_heads / num_kv_heads;
        let mut expected = Vec::with_capacity(num_q_heads * head_size);
        let mut expected_raw = Vec::with_capacity(num_q_heads * head_size);
        for h in 0..num_q_heads {
            let kv_h = h / group;
            let q_slice = &q_host[h * head_size..(h + 1) * head_size];
            expected.extend(reference_attention_row(
                q_slice,
                &k_ref,
                &v_ref,
                kv_h,
                num_kv_heads,
                head_size,
                0,
                ctx_len as usize,
                scale,
                0.0,
            ));
            if dtype == MetalDtype::Int8 {
                expected_raw.extend(reference_attention_row(
                    q_slice,
                    &k_host,
                    &v_host,
                    kv_h,
                    num_kv_heads,
                    head_size,
                    0,
                    ctx_len as usize,
                    scale,
                    0.0,
                ));
            }
        }
        let tol = match dtype {
            MetalDtype::Float16 => 2.5e-3,
            MetalDtype::BFloat16 => 4.0e-3,
            MetalDtype::Int8 => 8.0e-3,
            MetalDtype::Float32
            | MetalDtype::Nvfp4
            | MetalDtype::Fp8E4M3
            | MetalDtype::Fp8E4M3Ue8m0 => unreachable!(),
        };
        assert_close(label, &got, &expected, tol);
        if dtype == MetalDtype::Int8 {
            assert_close(
                &format!("{label} (vs raw fp32)"),
                &got,
                &expected_raw,
                3.5e-2,
            );
        }
    }

    #[test]
    fn gpu_paged_decode_v1_and_v2_all_formats_and_geometries_match_fp32_reference() {
        if !gpu_available() {
            return;
        }
        // V1 (ctx <= 512) and V2 split-K (ctx > 512) across BF16, FP16, INT8 vLLM, and INT8 KTM.
        for &ctx_len in &[97u32, 640u32] {
            for &head_size in &[64usize, 128, 256, 512] {
                run_decode_case(
                    &format!("bf16_vllm_d{head_size}_ctx{ctx_len}"),
                    MetalDtype::BFloat16,
                    PageLayout::default(),
                    16,
                    8,
                    2,
                    head_size,
                    ctx_len,
                    100 + head_size as u64 + u64::from(ctx_len),
                );
                run_decode_case(
                    &format!("fp16_vllm_d{head_size}_ctx{ctx_len}"),
                    MetalDtype::Float16,
                    PageLayout::default(),
                    16,
                    8,
                    2,
                    head_size,
                    ctx_len,
                    200 + head_size as u64 + u64::from(ctx_len),
                );
            }
            for &head_size in &[128usize, 256] {
                run_decode_case(
                    &format!("int8_vllm_d{head_size}_ctx{ctx_len}"),
                    MetalDtype::Int8,
                    PageLayout::default(),
                    16,
                    8,
                    2,
                    head_size,
                    ctx_len,
                    300 + head_size as u64 + u64::from(ctx_len),
                );
            }
            let ktm = PageLayout {
                keys_token_major: true,
                ..PageLayout::default()
            };
            // INT8 KTM D=256 (group=6 works on both Metal and CUDA).
            run_decode_case(
                &format!("int8_ktm_d256_ctx{ctx_len}"),
                MetalDtype::Int8,
                ktm,
                32,
                12,
                2,
                256,
                ctx_len,
                400 + u64::from(ctx_len),
            );
            // INT8 KTM D=128 is supported on CUDA (Metal KTM validator fixes group=6, D=256).
            if mlx_core::accelerator::cuda_ops_available() {
                run_decode_case(
                    &format!("int8_ktm_d128_ctx{ctx_len}"),
                    MetalDtype::Int8,
                    ktm,
                    32,
                    8,
                    2,
                    128,
                    ctx_len,
                    500 + u64::from(ctx_len),
                );
            }
        }
    }

    #[test]
    fn gpu_paged_decode_sliding_window_strict_cutoff_and_softcap_match_fp32_reference() {
        if !gpu_available() {
            return;
        }
        // 1. Sliding window = 64 with seq_len = 200: strict `<` cutoff means
        //    query at pos 199 attends [136, 200) and MUST exclude pos 135 (199 - 135 == 64).
        {
            const CTX: u32 = 200;
            const WINDOW: u32 = 64;
            const BS: u32 = 16;
            const HQ: usize = 8;
            const HKV: usize = 2;
            const D: usize = 128;
            let mut adapter = make_gpu_adapter(
                BS,
                HKV as u32,
                D as u32,
                24,
                MetalDtype::BFloat16,
                PageLayout::default(),
                WINDOW,
            );
            adapter.reset_for_new_request(1).unwrap();
            let tokens: Vec<u32> = (0..CTX).map(|t| t + 1).collect();
            adapter.allocate_suffix_blocks(CTX).unwrap();
            adapter.record_tokens(&tokens).unwrap();

            let mut k_raw = splitmix_values(CTX as usize * HKV * D, 701, 0.5);
            let mut v_raw = splitmix_values(CTX as usize * HKV * D, 702, 0.5);
            let q_raw = splitmix_values(HQ * D, 703, 0.8);
            // Plant a strong spike right at pos = 135 (just outside the strict `< 64` window)
            // and a distinct value at pos = 136 (the oldest in-window token).
            let excluded_pos = (CTX - WINDOW - 1) as usize; // 135
            let oldest_included_pos = (CTX - WINDOW) as usize; // 136
            for h in 0..HKV {
                let q_head = h * (HQ / HKV);
                let ex_base = (excluded_pos * HKV + h) * D;
                let in_base = (oldest_included_pos * HKV + h) * D;
                for d in 0..D {
                    // Align K with Q so pos 135 would dominate softmax if wrongly included.
                    k_raw[ex_base + d] = q_raw[q_head * D + d] * 6.0;
                    v_raw[ex_base + d] = 12.0;
                    k_raw[in_base + d] = q_raw[q_head * D + d] * 3.0;
                    v_raw[in_base + d] = -4.0;
                }
            }
            let (k_arr, k_host) =
                to_io_array_and_host(&k_raw, &[CTX as i64, HKV as i64, D as i64], DType::BFloat16);
            let (v_arr, v_host) =
                to_io_array_and_host(&v_raw, &[CTX as i64, HKV as i64, D as i64], DType::BFloat16);
            let (q_arr, q_host) =
                to_io_array_and_host(&q_raw, &[1, HQ as i64, D as i64], DType::BFloat16);

            adapter
                .update_keys_values_native(0, &k_arr, &v_arr, 0)
                .unwrap();
            adapter.prune_sliding_window_for(1).unwrap();

            let scale = 1.0f32 / (D as f32).sqrt();
            let out = adapter
                .gather_kv_for_decode_graph(0, &q_arr, scale, 0.0)
                .unwrap();
            let got = read_f32(&out);

            let mut expected = Vec::with_capacity(HQ * D);
            let mut wrong_inclusive = Vec::with_capacity(HQ * D);
            let mut wrong_narrow = Vec::with_capacity(HQ * D);
            for h in 0..HQ {
                let kv_h = h / (HQ / HKV);
                let q_slice = &q_host[h * D..(h + 1) * D];
                expected.extend(reference_attention_row(
                    q_slice,
                    &k_host,
                    &v_host,
                    kv_h,
                    HKV,
                    D,
                    oldest_included_pos,
                    CTX as usize,
                    scale,
                    0.0,
                ));
                wrong_inclusive.extend(reference_attention_row(
                    q_slice,
                    &k_host,
                    &v_host,
                    kv_h,
                    HKV,
                    D,
                    excluded_pos,
                    CTX as usize,
                    scale,
                    0.0,
                ));
                wrong_narrow.extend(reference_attention_row(
                    q_slice,
                    &k_host,
                    &v_host,
                    kv_h,
                    HKV,
                    D,
                    oldest_included_pos + 1,
                    CTX as usize,
                    scale,
                    0.0,
                ));
            }
            // `v = -4.0` sits in BF16 binade [2, 4) where 1 ULP is 2^-6 = 0.015625
            // (0.5 ULP = 0.0078125); 2.0e-2 (~1.3 ULP) stays >10x tighter than
            // the wrong_narrow (>0.2) and wrong_inclusive (>1.0) guards below.
            assert_close("sliding_window_strict_lt_64", &got, &expected, 2.0e-2);
            let (diff_inc, _) = max_abs_diff(&got, &wrong_inclusive);
            assert!(
                diff_inc > 1.0,
                "sliding window test did not distinguish <= from < (diff={diff_inc})"
            );
            let (diff_nar, _) = max_abs_diff(&got, &wrong_narrow);
            assert!(
                diff_nar > 0.2,
                "sliding window test did not distinguish oldest live token (diff={diff_nar})"
            );
        }

        // 2. Logit softcap = 30.0 across both V1 (ctx=97) and V2 (ctx=640).
        for &ctx_len in &[97u32, 640u32] {
            const BS: u32 = 16;
            const HQ: usize = 8;
            const HKV: usize = 2;
            const D: usize = 128;
            const SOFTCAP: f32 = 30.0;
            let num_blocks = ctx_len.div_ceil(BS) + 4;
            let mut adapter = make_gpu_adapter(
                BS,
                HKV as u32,
                D as u32,
                num_blocks,
                MetalDtype::BFloat16,
                PageLayout::default(),
                0,
            );
            adapter.reset_for_new_request(1).unwrap();
            let tokens: Vec<u32> = (0..ctx_len).map(|t| t + 1).collect();
            adapter.allocate_suffix_blocks(ctx_len).unwrap();
            adapter.record_tokens(&tokens).unwrap();

            // Large amplitudes so pre-cap scores frequently exceed +/-30.
            let k_raw = splitmix_values(ctx_len as usize * HKV * D, 801 + u64::from(ctx_len), 3.5);
            let v_raw = splitmix_values(ctx_len as usize * HKV * D, 802 + u64::from(ctx_len), 1.0);
            let q_raw = splitmix_values(HQ * D, 803 + u64::from(ctx_len), 3.5);
            let (k_arr, k_host) = to_io_array_and_host(
                &k_raw,
                &[ctx_len as i64, HKV as i64, D as i64],
                DType::BFloat16,
            );
            let (v_arr, v_host) = to_io_array_and_host(
                &v_raw,
                &[ctx_len as i64, HKV as i64, D as i64],
                DType::BFloat16,
            );
            let (q_arr, q_host) =
                to_io_array_and_host(&q_raw, &[1, HQ as i64, D as i64], DType::BFloat16);

            adapter
                .update_keys_values_native(0, &k_arr, &v_arr, 0)
                .unwrap();
            let scale = 1.0f32 / (D as f32).sqrt();
            let out = adapter
                .gather_kv_for_decode_graph(0, &q_arr, scale, SOFTCAP)
                .unwrap();
            let got = read_f32(&out);

            let mut expected = Vec::with_capacity(HQ * D);
            let mut uncapped = Vec::with_capacity(HQ * D);
            for h in 0..HQ {
                let kv_h = h / (HQ / HKV);
                let q_slice = &q_host[h * D..(h + 1) * D];
                expected.extend(reference_attention_row(
                    q_slice,
                    &k_host,
                    &v_host,
                    kv_h,
                    HKV,
                    D,
                    0,
                    ctx_len as usize,
                    scale,
                    SOFTCAP,
                ));
                uncapped.extend(reference_attention_row(
                    q_slice,
                    &k_host,
                    &v_host,
                    kv_h,
                    HKV,
                    D,
                    0,
                    ctx_len as usize,
                    scale,
                    0.0,
                ));
            }
            assert_close(&format!("softcap30_ctx{ctx_len}"), &got, &expected, 6.0e-3);
            let (diff_uncapped, _) = max_abs_diff(&got, &uncapped);
            assert!(
                diff_uncapped > 0.05,
                "softcap30_ctx{ctx_len} did not diverge from uncapped reference (diff={diff_uncapped})"
            );
        }
    }

    #[test]
    fn gpu_paged_attention_varlen_ragged_multiseq_matches_causal_fp32_reference() {
        if !gpu_available() {
            return;
        }
        const BS: u32 = 16;
        const HQ: usize = 8;
        const HKV: usize = 2;
        const D: usize = 128;
        // 3 sequences with distinct q_len and seq_len, including ctx > 512 (V2 split-K).
        let seq_specs: &[(SeqId, u32, u32)] = &[
            (11, 72, 1),  // seq_len = 73, q_len = 1
            (22, 135, 5), // seq_len = 140, q_len = 5
            (33, 596, 4), // seq_len = 600 (> 512), q_len = 4
        ];
        for &(label, dtype) in &[
            ("varlen_bf16_vllm", MetalDtype::BFloat16),
            ("varlen_int8_vllm", MetalDtype::Int8),
        ] {
            let io_dtype = metal_io_dtype(dtype).unwrap();
            let mut adapter = make_gpu_adapter(
                BS,
                HKV as u32,
                D as u32,
                96,
                dtype,
                PageLayout::default(),
                0,
            );
            let mut seq_k_all: Vec<Vec<f32>> = Vec::new();
            let mut seq_v_all: Vec<Vec<f32>> = Vec::new();
            let mut ragged_k_raw: Vec<f32> = Vec::new();
            let mut ragged_v_raw: Vec<f32> = Vec::new();
            let mut ragged_q_raw: Vec<f32> = Vec::new();
            let mut rows: Vec<PagedRaggedRow> = Vec::new();

            for (idx, &(seq_id, committed, q_len)) in seq_specs.iter().enumerate() {
                let total = committed + q_len;
                adapter.begin_request(seq_id).unwrap();
                adapter.allocate_suffix_blocks_for(seq_id, total).unwrap();
                let prefix_tokens: Vec<u32> = (0..committed).map(|t| (seq_id * 1000) + t).collect();
                adapter.record_tokens_for(seq_id, &prefix_tokens).unwrap();

                let seed_base = 1000 + (idx as u64) * 100 + u64::from(dtype as u8);
                let k_full = splitmix_values(total as usize * HKV * D, seed_base + 1, 1.0);
                let v_full = splitmix_values(total as usize * HKV * D, seed_base + 2, 1.0);
                let q_suffix = splitmix_values(q_len as usize * HQ * D, seed_base + 3, 1.0);

                let prefix_elems = committed as usize * HKV * D;
                let (k_pre_arr, k_pre_host) = to_io_array_and_host(
                    &k_full[..prefix_elems],
                    &[committed as i64, HKV as i64, D as i64],
                    io_dtype,
                );
                let (v_pre_arr, v_pre_host) = to_io_array_and_host(
                    &v_full[..prefix_elems],
                    &[committed as i64, HKV as i64, D as i64],
                    io_dtype,
                );
                adapter.activate_request(seq_id).unwrap();
                adapter
                    .update_keys_values_native(0, &k_pre_arr, &v_pre_arr, 0)
                    .unwrap();

                let suffix_tokens: Vec<u32> =
                    (committed..total).map(|t| (seq_id * 1000) + t).collect();
                adapter.record_tokens_for(seq_id, &suffix_tokens).unwrap();

                let k_suf_slice = &k_full[prefix_elems..];
                let v_suf_slice = &v_full[prefix_elems..];
                let (_, k_suf_host) = to_io_array_and_host(
                    k_suf_slice,
                    &[q_len as i64, HKV as i64, D as i64],
                    io_dtype,
                );
                let (_, v_suf_host) = to_io_array_and_host(
                    v_suf_slice,
                    &[q_len as i64, HKV as i64, D as i64],
                    io_dtype,
                );

                let mut k_combined = k_pre_host;
                k_combined.extend_from_slice(&k_suf_host);
                let mut v_combined = v_pre_host;
                v_combined.extend_from_slice(&v_suf_host);
                seq_k_all.push(k_combined);
                seq_v_all.push(v_combined);

                ragged_k_raw.extend_from_slice(k_suf_slice);
                ragged_v_raw.extend_from_slice(v_suf_slice);
                ragged_q_raw.extend_from_slice(&q_suffix);
                rows.push(PagedRaggedRow {
                    seq_id,
                    first_logical_position: committed,
                    query_len: q_len,
                });
            }

            let total_q: u32 = seq_specs.iter().map(|&(_, _, q)| q).sum();
            let (k_rag_arr, _) = to_io_array_and_host(
                &ragged_k_raw,
                &[total_q as i64, HKV as i64, D as i64],
                io_dtype,
            );
            let (v_rag_arr, _) = to_io_array_and_host(
                &ragged_v_raw,
                &[total_q as i64, HKV as i64, D as i64],
                io_dtype,
            );
            let (q_rag_arr, q_rag_host) = to_io_array_and_host(
                &ragged_q_raw,
                &[total_q as i64, HQ as i64, D as i64],
                io_dtype,
            );

            adapter
                .update_keys_values_native_ragged(0, &k_rag_arr, &v_rag_arr, &rows)
                .unwrap();
            let scale = 1.0f32 / (D as f32).sqrt();
            let out = adapter
                .gather_kv_for_ragged_graph(0, &q_rag_arr, &rows, scale, 0.0)
                .unwrap();
            let got = read_f32(&out);

            let mut expected = Vec::with_capacity(total_q as usize * HQ * D);
            let mut expected_raw = Vec::with_capacity(total_q as usize * HQ * D);
            let mut q_cursor = 0usize;
            for (idx, &(_, committed, q_len)) in seq_specs.iter().enumerate() {
                let total = (committed + q_len) as usize;
                let (k_ref, v_ref) = if dtype == MetalDtype::Int8 {
                    (
                        quantize_dequantize_int8_rows(&seq_k_all[idx], total * HKV, D),
                        quantize_dequantize_int8_rows(&seq_v_all[idx], total * HKV, D),
                    )
                } else {
                    (seq_k_all[idx].clone(), seq_v_all[idx].clone())
                };
                for r in 0..q_len as usize {
                    let causal_end = committed as usize + r + 1;
                    for h in 0..HQ {
                        let kv_h = h / (HQ / HKV);
                        let q_base = ((q_cursor + r) * HQ + h) * D;
                        let q_slice = &q_rag_host[q_base..q_base + D];
                        expected.extend(reference_attention_row(
                            q_slice, &k_ref, &v_ref, kv_h, HKV, D, 0, causal_end, scale, 0.0,
                        ));
                        if dtype == MetalDtype::Int8 {
                            expected_raw.extend(reference_attention_row(
                                q_slice,
                                &seq_k_all[idx],
                                &seq_v_all[idx],
                                kv_h,
                                HKV,
                                D,
                                0,
                                causal_end,
                                scale,
                                0.0,
                            ));
                        }
                    }
                }
                q_cursor += q_len as usize;
            }
            let tol = if dtype == MetalDtype::Int8 {
                8.0e-3
            } else {
                4.0e-3
            };
            assert_close(label, &got, &expected, tol);
            if dtype == MetalDtype::Int8 {
                assert_close(
                    &format!("{label} (vs raw fp32)"),
                    &got,
                    &expected_raw,
                    3.5e-2,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_case(
        label: &str,
        dtype: MetalDtype,
        layout: PageLayout,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_size: usize,
        enable_int8_queries: bool,
        seed: u64,
    ) {
        const BS: u32 = 32;
        const COMMITTED: u32 = 48;
        const PREFILL_ROWS: u32 = 37;
        const VERIFY_ROWS: u32 = 6;
        let total_tokens = COMMITTED + PREFILL_ROWS + VERIFY_ROWS;

        let mut adapter = make_gpu_adapter(
            BS,
            num_kv_heads as u32,
            head_size as u32,
            total_tokens.div_ceil(BS) + 4,
            dtype,
            layout,
            0,
        );
        if enable_int8_queries {
            adapter.set_activations(mlx_core::transformer::Activations::Auto);
            adapter.set_int8_query_threshold(0);
        }
        let int8_q_active = adapter.int8_queries_active();
        if enable_int8_queries && !int8_q_active {
            // Apple9 GPUs do not support INT8 query scoring; skip only that variant there.
            return;
        }

        adapter.reset_for_new_request(1).unwrap();
        let prefix_tokens: Vec<u32> = (0..COMMITTED).map(|t| t + 1).collect();
        let suffix_tokens: Vec<u32> = (COMMITTED..COMMITTED + PREFILL_ROWS)
            .map(|t| t + 1)
            .collect();
        let verify_tokens: Vec<u32> = (COMMITTED + PREFILL_ROWS..total_tokens)
            .map(|t| t + 1)
            .collect();
        adapter.allocate_suffix_blocks(total_tokens).unwrap();

        let k_raw = splitmix_values(
            total_tokens as usize * num_kv_heads * head_size,
            seed + 1,
            1.0,
        );
        let v_raw = splitmix_values(
            total_tokens as usize * num_kv_heads * head_size,
            seed + 2,
            1.0,
        );
        let q_pre_raw = splitmix_values(
            PREFILL_ROWS as usize * num_q_heads * head_size,
            seed + 3,
            1.0,
        );
        let q_ver_raw = splitmix_values(
            VERIFY_ROWS as usize * num_q_heads * head_size,
            seed + 4,
            1.0,
        );

        // 1. Seed committed prefix into KV pool (simulating a prefix cache hit).
        adapter.record_tokens(&prefix_tokens).unwrap();
        let pre_elems = COMMITTED as usize * num_kv_heads * head_size;
        let (k_pre_arr, k_pre_host) = to_io_array_and_host(
            &k_raw[..pre_elems],
            &[COMMITTED as i64, num_kv_heads as i64, head_size as i64],
            DType::BFloat16,
        );
        let (v_pre_arr, v_pre_host) = to_io_array_and_host(
            &v_raw[..pre_elems],
            &[COMMITTED as i64, num_kv_heads as i64, head_size as i64],
            DType::BFloat16,
        );
        adapter
            .update_keys_values_native(0, &k_pre_arr, &v_pre_arr, 0)
            .unwrap();
        adapter.eval_pending_pool_writes().unwrap();

        // 2. Suffix prefill (committed = 48 > 0, rows = 37).
        adapter.record_tokens(&suffix_tokens).unwrap();
        let suf_end = (COMMITTED + PREFILL_ROWS) as usize * num_kv_heads * head_size;
        let (k_suf_arr, k_suf_host) = to_io_array_and_host(
            &k_raw[pre_elems..suf_end],
            &[PREFILL_ROWS as i64, num_kv_heads as i64, head_size as i64],
            DType::BFloat16,
        );
        let (v_suf_arr, v_suf_host) = to_io_array_and_host(
            &v_raw[pre_elems..suf_end],
            &[PREFILL_ROWS as i64, num_kv_heads as i64, head_size as i64],
            DType::BFloat16,
        );
        adapter
            .update_keys_values_native(0, &k_suf_arr, &v_suf_arr, COMMITTED)
            .unwrap();
        let (q_pre_arr, q_pre_host) = to_io_array_and_host(
            &q_pre_raw,
            &[PREFILL_ROWS as i64, num_q_heads as i64, head_size as i64],
            DType::BFloat16,
        );
        let scale = 1.0f32 / (head_size as f32).sqrt();
        let out_pre = adapter
            .paged_prefill_attention(0, &q_pre_arr, COMMITTED, Pass::Prefill, scale)
            .unwrap();
        let got_pre = read_f32(&out_pre);

        // 3. Verify pass on top (committed = 85, rows = 6).
        adapter.record_tokens(&verify_tokens).unwrap();
        let (k_ver_arr, k_ver_host) = to_io_array_and_host(
            &k_raw[suf_end..],
            &[VERIFY_ROWS as i64, num_kv_heads as i64, head_size as i64],
            DType::BFloat16,
        );
        let (v_ver_arr, v_ver_host) = to_io_array_and_host(
            &v_raw[suf_end..],
            &[VERIFY_ROWS as i64, num_kv_heads as i64, head_size as i64],
            DType::BFloat16,
        );
        adapter
            .update_keys_values_native(0, &k_ver_arr, &v_ver_arr, COMMITTED + PREFILL_ROWS)
            .unwrap();
        let (q_ver_arr, q_ver_host) = to_io_array_and_host(
            &q_ver_raw,
            &[VERIFY_ROWS as i64, num_q_heads as i64, head_size as i64],
            DType::BFloat16,
        );
        let out_ver = adapter
            .paged_prefill_attention(0, &q_ver_arr, COMMITTED + PREFILL_ROWS, Pass::Verify, scale)
            .unwrap();
        let got_ver = read_f32(&out_ver);

        if device_prefill_mpp_builds() {
            let launches = adapter.tile_query_launches();
            if int8_q_active {
                assert_eq!(
                    launches[1], 2,
                    "{label}: expected 2 int8-query tile launches"
                );
            } else {
                assert_eq!(
                    launches[0], 2,
                    "{label}: expected 2 bf16-query tile launches"
                );
            }
        }

        let mut k_all = k_pre_host;
        k_all.extend_from_slice(&k_suf_host);
        k_all.extend_from_slice(&k_ver_host);
        let mut v_all = v_pre_host;
        v_all.extend_from_slice(&v_suf_host);
        v_all.extend_from_slice(&v_ver_host);

        let (k_ref, v_ref) = if dtype == MetalDtype::Int8 {
            (
                quantize_dequantize_int8_rows(
                    &k_all,
                    total_tokens as usize * num_kv_heads,
                    head_size,
                ),
                quantize_dequantize_int8_rows(
                    &v_all,
                    total_tokens as usize * num_kv_heads,
                    head_size,
                ),
            )
        } else {
            (k_all.clone(), v_all.clone())
        };
        let q_pre_ref = if int8_q_active {
            quantize_dequantize_int8_rows(
                &q_pre_host,
                PREFILL_ROWS as usize * num_q_heads,
                head_size,
            )
        } else {
            q_pre_host.clone()
        };
        let q_ver_ref = if int8_q_active {
            quantize_dequantize_int8_rows(
                &q_ver_host,
                VERIFY_ROWS as usize * num_q_heads,
                head_size,
            )
        } else {
            q_ver_host.clone()
        };

        let group = num_q_heads / num_kv_heads;
        let check_pass = |pass_label: &str,
                          got: &[f32],
                          q_ref: &[f32],
                          q_raw_host: &[f32],
                          committed: u32,
                          rows: u32| {
            let mut expected = Vec::with_capacity(rows as usize * num_q_heads * head_size);
            let mut expected_raw = Vec::with_capacity(rows as usize * num_q_heads * head_size);
            for r in 0..rows as usize {
                let causal_end = committed as usize + r + 1;
                for h in 0..num_q_heads {
                    let kv_h = h / group;
                    let base = (r * num_q_heads + h) * head_size;
                    expected.extend(reference_attention_row(
                        &q_ref[base..base + head_size],
                        &k_ref,
                        &v_ref,
                        kv_h,
                        num_kv_heads,
                        head_size,
                        0,
                        causal_end,
                        scale,
                        0.0,
                    ));
                    if dtype == MetalDtype::Int8 {
                        expected_raw.extend(reference_attention_row(
                            &q_raw_host[base..base + head_size],
                            &k_all,
                            &v_all,
                            kv_h,
                            num_kv_heads,
                            head_size,
                            0,
                            causal_end,
                            scale,
                            0.0,
                        ));
                    }
                }
            }
            let tol = match (dtype, int8_q_active) {
                (MetalDtype::BFloat16, _) => 5.0e-3,
                (MetalDtype::Int8, false) => 9.0e-3,
                (MetalDtype::Int8, true) => 1.2e-2,
                _ => unreachable!(),
            };
            assert_close(pass_label, got, &expected, tol);
            if dtype == MetalDtype::Int8 {
                assert_close(
                    &format!("{pass_label} (vs raw fp32)"),
                    got,
                    &expected_raw,
                    4.5e-2,
                );
            }
        };

        check_pass(
            &format!("{label}_prefill"),
            &got_pre,
            &q_pre_ref,
            &q_pre_host,
            COMMITTED,
            PREFILL_ROWS,
        );
        check_pass(
            &format!("{label}_verify"),
            &got_ver,
            &q_ver_ref,
            &q_ver_host,
            COMMITTED + PREFILL_ROWS,
            VERIFY_ROWS,
        );
    }

    #[test]
    fn gpu_paged_prefill_attention_formats_prefix_hit_and_int8_queries_match_causal_fp32_reference()
    {
        if !gpu_available() {
            return;
        }
        run_prefill_case(
            "prefill_bf16_vllm_d128",
            MetalDtype::BFloat16,
            PageLayout::default(),
            8,
            2,
            128,
            false,
            2000,
        );
        for &int8_q in &[false, true] {
            run_prefill_case(
                &format!("prefill_int8_vllm_d128_q8={int8_q}"),
                MetalDtype::Int8,
                PageLayout::default(),
                8,
                2,
                128,
                int8_q,
                2100 + u64::from(int8_q),
            );
            let ktm = PageLayout {
                keys_token_major: true,
                ..PageLayout::default()
            };
            // INT8 KTM D=256 requires the in-place tile prefill kernel (Metal MPP or CUDA);
            // non-MPP Metal falls back to portable varlen which only accepts rank-5 vLLM K pools.
            if device_prefill_mpp_builds() {
                run_prefill_case(
                    &format!("prefill_int8_ktm_d256_q8={int8_q}"),
                    MetalDtype::Int8,
                    ktm,
                    12,
                    2,
                    256,
                    int8_q,
                    2200 + u64::from(int8_q),
                );
            }
            if mlx_core::accelerator::cuda_ops_available() {
                run_prefill_case(
                    &format!("prefill_int8_ktm_d128_q8={int8_q}"),
                    MetalDtype::Int8,
                    ktm,
                    8,
                    2,
                    128,
                    int8_q,
                    2300 + u64::from(int8_q),
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn stale_metallib_no_swa_keeps_full_attention_metal_prefill_and_falls_back_swa_cleanly() {
        unsafe extern "C" {
            fn mlx_paged_prefill_test_set_force_no_swa(disable: bool);
        }
        struct ResetForceNoSwa;
        impl Drop for ResetForceNoSwa {
            fn drop(&mut self) {
                // SAFETY: resets thread-local test hook.
                unsafe { mlx_paged_prefill_test_set_force_no_swa(false) };
            }
        }

        if !gpu_available() || !device_prefill_mpp_builds() {
            return;
        }
        const BS: u32 = 16;
        const NUM_Q_HEADS: usize = 8;
        const NUM_KV_HEADS: usize = 2;
        const HEAD_SIZE: usize = 128;
        const COMMITTED: u32 = 48;
        const PREFILL_ROWS: u32 = 24;
        const WINDOW: u32 = 32;
        const TOTAL_TOKENS: u32 = COMMITTED + PREFILL_ROWS;

        let make_populated = |sliding_window: u32, seed: u64| {
            let mut adapter = make_gpu_adapter(
                BS,
                NUM_KV_HEADS as u32,
                HEAD_SIZE as u32,
                TOTAL_TOKENS.div_ceil(BS) + 4,
                MetalDtype::BFloat16,
                PageLayout::default(),
                sliding_window,
            );
            adapter.reset_for_new_request(1).unwrap();
            let prefix_tokens: Vec<u32> = (0..COMMITTED).map(|t| t + 1).collect();
            let suffix_tokens: Vec<u32> = (COMMITTED..TOTAL_TOKENS).map(|t| t + 1).collect();
            adapter.allocate_suffix_blocks(TOTAL_TOKENS).unwrap();
            let k_raw = splitmix_values(
                TOTAL_TOKENS as usize * NUM_KV_HEADS * HEAD_SIZE,
                seed + 1,
                1.0,
            );
            let v_raw = splitmix_values(
                TOTAL_TOKENS as usize * NUM_KV_HEADS * HEAD_SIZE,
                seed + 2,
                1.0,
            );
            let q_raw = splitmix_values(
                PREFILL_ROWS as usize * NUM_Q_HEADS * HEAD_SIZE,
                seed + 3,
                1.0,
            );

            adapter.record_tokens(&prefix_tokens).unwrap();
            let pre_elems = COMMITTED as usize * NUM_KV_HEADS * HEAD_SIZE;
            let (k_pre, k_pre_h) = to_io_array_and_host(
                &k_raw[..pre_elems],
                &[COMMITTED as i64, NUM_KV_HEADS as i64, HEAD_SIZE as i64],
                DType::BFloat16,
            );
            let (v_pre, v_pre_h) = to_io_array_and_host(
                &v_raw[..pre_elems],
                &[COMMITTED as i64, NUM_KV_HEADS as i64, HEAD_SIZE as i64],
                DType::BFloat16,
            );
            adapter
                .update_keys_values_native(0, &k_pre, &v_pre, 0)
                .unwrap();
            adapter.eval_pending_pool_writes().unwrap();

            adapter.record_tokens(&suffix_tokens).unwrap();
            let (k_suf, k_suf_h) = to_io_array_and_host(
                &k_raw[pre_elems..],
                &[PREFILL_ROWS as i64, NUM_KV_HEADS as i64, HEAD_SIZE as i64],
                DType::BFloat16,
            );
            let (v_suf, v_suf_h) = to_io_array_and_host(
                &v_raw[pre_elems..],
                &[PREFILL_ROWS as i64, NUM_KV_HEADS as i64, HEAD_SIZE as i64],
                DType::BFloat16,
            );
            adapter
                .update_keys_values_native(0, &k_suf, &v_suf, COMMITTED)
                .unwrap();
            let (q_arr, q_host) = to_io_array_and_host(
                &q_raw,
                &[PREFILL_ROWS as i64, NUM_Q_HEADS as i64, HEAD_SIZE as i64],
                DType::BFloat16,
            );
            let mut k_all = k_pre_h;
            k_all.extend_from_slice(&k_suf_h);
            let mut v_all = v_pre_h;
            v_all.extend_from_slice(&v_suf_h);
            (adapter, q_arr, q_host, k_all, v_all)
        };

        let (mut full_adapter, q_full, q_full_h, k_full, v_full) = make_populated(0, 7700);
        let (mut swa_adapter, q_swa, q_swa_h, k_swa, v_swa) = make_populated(WINDOW, 7800);
        assert!(full_adapter.paged_prefill_attention_supported());
        assert!(swa_adapter.paged_prefill_attention_supported());

        // Simulate a stale metallib lacking `paged_prefill_attention_swa_abi_v1`.
        let _reset = ResetForceNoSwa;
        unsafe { mlx_paged_prefill_test_set_force_no_swa(true) };

        assert!(
            full_adapter.paged_prefill_attention_supported(),
            "sliding_window == 0 adapter must stay supported on Metal without SWA ABI"
        );
        assert!(
            !swa_adapter.paged_prefill_attention_supported(),
            "sliding_window > 0 adapter must report unsupported without SWA ABI"
        );

        let scale = 1.0f32 / (HEAD_SIZE as f32).sqrt();
        let group = NUM_Q_HEADS / NUM_KV_HEADS;

        // Full-attention adapter MUST still take the Metal MPP paged-prefill path.
        let out_full = full_adapter
            .paged_prefill_attention(0, &q_full, COMMITTED, Pass::Prefill, scale)
            .expect("full-attention Metal paged prefill must succeed under force_no_swa");
        let got_full = read_f32(&out_full);
        let full_launches = full_adapter.tile_query_launches();
        assert_eq!(
            full_launches[0] + full_launches[1],
            1,
            "full-attention adapter must dispatch Metal MPP prefill, not portable fallback"
        );
        assert!(
            full_adapter.portable_prefill_launches.is_empty(),
            "full-attention adapter must not use portable fallback under force_no_swa"
        );
        let mut expected_full = Vec::with_capacity(PREFILL_ROWS as usize * NUM_Q_HEADS * HEAD_SIZE);
        for r in 0..PREFILL_ROWS as usize {
            let causal_end = COMMITTED as usize + r + 1;
            for h in 0..NUM_Q_HEADS {
                let base = (r * NUM_Q_HEADS + h) * HEAD_SIZE;
                expected_full.extend(reference_attention_row(
                    &q_full_h[base..base + HEAD_SIZE],
                    &k_full,
                    &v_full,
                    h / group,
                    NUM_KV_HEADS,
                    HEAD_SIZE,
                    0,
                    causal_end,
                    scale,
                    0.0,
                ));
            }
        }
        assert_close(
            "full_adapter under force_no_swa",
            &got_full,
            &expected_full,
            5.0e-3,
        );

        // SWA adapter MUST fall back cleanly to portable varlen and match the windowed reference.
        let out_swa = swa_adapter
            .paged_prefill_attention(0, &q_swa, COMMITTED, Pass::Prefill, scale)
            .expect("SWA adapter must fall back cleanly to portable varlen under force_no_swa");
        let got_swa = read_f32(&out_swa);
        let swa_launches = swa_adapter.tile_query_launches();
        assert_eq!(
            swa_launches,
            [0, 0],
            "SWA adapter must not dispatch Metal MPP prefill under force_no_swa"
        );
        assert!(
            !swa_adapter.portable_prefill_launches.is_empty(),
            "SWA adapter must take portable varlen fallback under force_no_swa"
        );
        let mut expected_swa = Vec::with_capacity(PREFILL_ROWS as usize * NUM_Q_HEADS * HEAD_SIZE);
        for r in 0..PREFILL_ROWS as usize {
            let causal_end = COMMITTED as usize + r + 1;
            let start = causal_end.saturating_sub(WINDOW as usize);
            for h in 0..NUM_Q_HEADS {
                let base = (r * NUM_Q_HEADS + h) * HEAD_SIZE;
                expected_swa.extend(reference_attention_row(
                    &q_swa_h[base..base + HEAD_SIZE],
                    &k_swa,
                    &v_swa,
                    h / group,
                    NUM_KV_HEADS,
                    HEAD_SIZE,
                    start,
                    causal_end,
                    scale,
                    0.0,
                ));
            }
        }
        assert_close(
            "swa_adapter portable fallback under force_no_swa",
            &got_swa,
            &expected_swa,
            5.0e-3,
        );
    }

    #[test]
    fn gpu_paged_index_store_and_query_codes_parity() {
        if !gpu_available() {
            return;
        }
        // 1. paged_index_store + index_rows round-trip across multiple pages and two writes.
        {
            const BS: u32 = 32;
            const INDEX_ROWS: u32 = 2;
            const INDEX_DIM: u32 = 64;
            let layout = PageLayout {
                values_token_major: true,
                keys_token_major: false,
                index_rows: INDEX_ROWS,
                index_dimension: INDEX_DIM,
            };
            let cfg = PagedAttentionConfig {
                block_size: BS,
                num_kv_heads: 2,
                head_size: 128,
                num_layers: 1,
                gpu_memory_mb: 256,
                max_seq_len: Some(BS * 8),
                max_batch_size: Some(2),
            };
            let pool = Arc::new(
                LayerKVPool::new_with_index_dtype(
                    cfg,
                    8,
                    8,
                    MetalDtype::BFloat16,
                    layout,
                    MetalDtype::BFloat16,
                )
                .expect("LayerKVPool::new_with_index_dtype"),
            );
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(8, 8, BS)));
            let mut adapter = PagedKVCacheAdapter::new(allocator, pool, BS).unwrap();
            adapter.reset_for_new_request(1).unwrap();
            // 5 index blocks at 16 tokens each = 80 tokens -> spans 3 physical pages.
            let tokens: Vec<u32> = (0..80).map(|t| t + 1).collect();
            adapter.allocate_suffix_blocks(80).unwrap();
            adapter.record_tokens(&tokens).unwrap();

            let raw_rows = splitmix_values(5 * INDEX_DIM as usize, 3001, 2.0);
            let (first_batch, first_host) = to_io_array_and_host(
                &raw_rows[..3 * INDEX_DIM as usize],
                &[3, i64::from(INDEX_DIM)],
                DType::BFloat16,
            );
            let (second_batch, second_host) = to_io_array_and_host(
                &raw_rows[3 * INDEX_DIM as usize..],
                &[2, i64::from(INDEX_DIM)],
                DType::BFloat16,
            );

            let _ = adapter.store_index_rows(0, &first_batch, 0).unwrap();
            let _ = adapter.store_index_rows(0, &second_batch, 3).unwrap();
            let read_back = adapter.index_rows(0, 5).unwrap();
            assert_eq!(
                read_back.shape().unwrap().to_vec(),
                vec![5, i64::from(INDEX_DIM)]
            );
            let got = read_f32(&read_back);
            let mut expected = first_host;
            expected.extend_from_slice(&second_host);
            assert_eq!(got.len(), expected.len());
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "paged_index_store mismatch at elem {i}: got {g} != expected {e}"
                );
            }
        }

        // 2. paged_query_codes direct op parity + end-to-end coded decode parity.
        if device_int8_query_from().is_some() || mlx_core::accelerator::cuda_ops_available() {
            const ROWS: usize = 5;
            const HQ: usize = 4;
            let positions: [i32; ROWS] = [4, 15, 16, 48, 128];
            let from: u32 = 16;
            let caller_scale: f32 = 0.125;
            for &d in &[128usize, 256usize] {
                let mut raw = splitmix_values(ROWS * HQ * d, 3100 + d as u64, 3.0);
                // Zero one coded head to exercise the zero-row edge case.
                let zero_base = (3 * HQ + 1) * d;
                raw[zero_base..zero_base + d].fill(0.0);
                let (q_arr, q_host) = to_io_array_and_host(
                    &raw,
                    &[ROWS as i64, HQ as i64, d as i64],
                    DType::BFloat16,
                );
                let pos_arr = MxArray::from_int32(&positions, &[ROWS as i64]).unwrap();
                let mut codes_ptr = std::ptr::null_mut();
                let mut scales_ptr = std::ptr::null_mut();
                let ok = unsafe {
                    mlx_sys::mlx_paged_query_codes_forward(
                        q_arr.as_raw_ptr(),
                        pos_arr.as_raw_ptr(),
                        from,
                        caller_scale,
                        &mut codes_ptr,
                        &mut scales_ptr,
                    )
                };
                assert!(ok && !codes_ptr.is_null() && !scales_ptr.is_null());
                let codes = MxArray::from_handle(codes_ptr, "test_query_codes").unwrap();
                let scales = MxArray::from_handle(scales_ptr, "test_query_scales").unwrap();
                let got_codes = read_f32(&codes);
                let got_scales = read_f32(&scales);
                let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();

                for row in 0..ROWS {
                    for head in 0..HQ {
                        let base = (row * HQ + head) * d;
                        let input = &q_host[base..base + d];
                        let out_row = &got_codes[base..base + d];
                        let out_scale = got_scales[row * HQ + head];
                        if positions[row] < from as i32 {
                            for i in 0..d {
                                assert_eq!(
                                    out_row[i].to_bits(),
                                    input[i].to_bits(),
                                    "D{d} uncoded row {row} head {head} dim {i} altered"
                                );
                            }
                            assert_eq!(
                                out_scale.to_bits(),
                                caller_scale.to_bits(),
                                "D{d} uncoded row {row} head {head} scale altered"
                            );
                        } else {
                            let (want_codes, row_scale) = quantize_row_sym_int8(input);
                            let want_scale = inv_sqrt_d * row_scale;
                            for i in 0..d {
                                assert!(
                                    (out_row[i] - want_codes[i]).abs() <= 1.0,
                                    "D{d} coded row {row} head {head} dim {i}: got {} want {}",
                                    out_row[i],
                                    want_codes[i]
                                );
                            }
                            assert!(
                                (out_scale - want_scale).abs() <= 1e-6 * want_scale.abs().max(1.0),
                                "D{d} coded row {row} head {head} scale: got {out_scale} want {want_scale}"
                            );
                        }
                    }
                }
            }

            // End-to-end coded decode through `decode_queries` -> `gather_kv_for_decode_graph`.
            const CTX: u32 = 96;
            const HQ_DEC: usize = 8;
            const HKV_DEC: usize = 2;
            const D_DEC: usize = 128;
            let mut adapter = make_gpu_adapter(
                16,
                HKV_DEC as u32,
                D_DEC as u32,
                12,
                MetalDtype::Int8,
                PageLayout::default(),
                0,
            );
            adapter.set_activations(mlx_core::transformer::Activations::Auto);
            adapter.set_int8_query_threshold(0);
            assert!(adapter.int8_queries_active());
            adapter.reset_for_new_request(1).unwrap();
            let tokens: Vec<u32> = (0..CTX).map(|t| t + 1).collect();
            adapter.allocate_suffix_blocks(CTX).unwrap();
            adapter.record_tokens(&tokens).unwrap();

            let k_raw = splitmix_values(CTX as usize * HKV_DEC * D_DEC, 3201, 1.0);
            let v_raw = splitmix_values(CTX as usize * HKV_DEC * D_DEC, 3202, 1.0);
            let q_raw = splitmix_values(HQ_DEC * D_DEC, 3203, 1.0);
            let (k_arr, k_host) = to_io_array_and_host(
                &k_raw,
                &[CTX as i64, HKV_DEC as i64, D_DEC as i64],
                DType::BFloat16,
            );
            let (v_arr, v_host) = to_io_array_and_host(
                &v_raw,
                &[CTX as i64, HKV_DEC as i64, D_DEC as i64],
                DType::BFloat16,
            );
            let (q_arr, q_host) =
                to_io_array_and_host(&q_raw, &[1, HQ_DEC as i64, D_DEC as i64], DType::BFloat16);
            adapter
                .update_keys_values_native(0, &k_arr, &v_arr, 0)
                .unwrap();
            let scale = 1.0f32 / (D_DEC as f32).sqrt();
            let out = adapter
                .gather_kv_for_decode_graph(0, &q_arr, scale, 0.0)
                .unwrap();
            assert_eq!(adapter.decode_query_rows()[1], 1);
            let got = read_f32(&out);
            let k_ref = quantize_dequantize_int8_rows(&k_host, CTX as usize * HKV_DEC, D_DEC);
            let v_ref = quantize_dequantize_int8_rows(&v_host, CTX as usize * HKV_DEC, D_DEC);
            let q_ref = quantize_dequantize_int8_rows(&q_host, HQ_DEC, D_DEC);
            let mut expected = Vec::with_capacity(HQ_DEC * D_DEC);
            for h in 0..HQ_DEC {
                let kv_h = h / (HQ_DEC / HKV_DEC);
                expected.extend(reference_attention_row(
                    &q_ref[h * D_DEC..(h + 1) * D_DEC],
                    &k_ref,
                    &v_ref,
                    kv_h,
                    HKV_DEC,
                    D_DEC,
                    0,
                    CTX as usize,
                    scale,
                    0.0,
                ));
            }
            assert_close("coded_decode_int8_vllm_d128", &got, &expected, 1.0e-2);
        }
    }

    /// Regression test (Finding 3): a 1-block VMM grow crossing a `gran_min`
    /// (`2 MiB`) mapping boundary must ask the governor for the FULL physical
    /// mapping delta (`num_planes * gran_min`), NOT the smaller 1-block logical
    /// delta. With governor headroom strictly between logical and physical delta,
    /// the grow must be rejected without mutating or partially growing the pool;
    /// once headroom reaches the physical delta, the grow succeeds cleanly and
    /// notifies physical residency.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_vmm_grow_governor_charges_physical_mapping_boundary_delta() {
        if !mlx_core::accelerator::cuda_ops_available()
            || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() }
        {
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0);

        // 4 layers (8 planes), block_size=32, num_kv_heads=4, head_size=256, BF16:
        // 1 block/plane = 64 KiB; `boundary_blocks = gran / 64 KiB` (32 blocks for 2 MiB gran).
        let per_plane_block = 64u64 << 10;
        assert_eq!(gran % per_plane_block, 0);
        let boundary_blocks = (gran / per_plane_block) as u32;
        let max_blocks = boundary_blocks * 2;
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 4,
            head_size: 256,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(max_blocks * 32),
            max_batch_size: Some(2),
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new(
                cfg,
                boundary_blocks,
                max_blocks,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            )
            .expect("vmm pool"),
        );
        assert!(pool.is_zero_copy_resizable());
        assert_eq!(pool.resident_bytes(), 8 * gran);

        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            boundary_blocks,
            max_blocks,
            32,
        )));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 32)
            .expect("adapter");
        adapter.set_extent_growth(1);

        let logical_delta = 8 * per_plane_block;
        let physical_delta = 8 * gran;
        assert!(logical_delta < physical_delta);
        assert_eq!(
            adapter
                .grow_admission_bytes(boundary_blocks + 1)
                .expect("admission bytes"),
            physical_delta,
            "1-block VMM grow across gran boundary must ask governor for full physical delta"
        );

        struct BudgetAdmission {
            headroom: Arc<Mutex<u64>>,
            asked: Arc<Mutex<Vec<u64>>>,
        }
        impl PoolAdmission for BudgetAdmission {
            fn admit_grow(
                &self,
                bytes: u64,
                grow: &mut dyn FnMut() -> Result<bool, String>,
            ) -> bool {
                self.asked.lock().unwrap().push(bytes);
                if bytes > *self.headroom.lock().unwrap() {
                    return false;
                }
                grow().unwrap_or(false)
            }
            fn held_blocks(&self) -> u32 {
                0
            }
        }

        let asked = Arc::new(Mutex::new(Vec::<u64>::new()));
        // Strictly between logical_delta (512 KiB) and physical_delta (16 MiB).
        let headroom = Arc::new(Mutex::new(
            logical_delta + (physical_delta - logical_delta) / 2,
        ));
        adapter.set_admission(Arc::new(BudgetAdmission {
            headroom: Arc::clone(&headroom),
            asked: Arc::clone(&asked),
        }));
        let notified = Arc::new(Mutex::new(Vec::<u64>::new()));
        {
            let notified = Arc::clone(&notified);
            adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                notified.lock().unwrap().push(bytes);
            })));
        }

        // Governor must REJECT when headroom < physical_delta, leaving pool untouched!
        assert!(
            !adapter.try_grow_pool(1),
            "governor must reject 1-block VMM grow when headroom < physical mapping delta"
        );
        assert_eq!(*asked.lock().unwrap(), vec![physical_delta]);
        assert_eq!(pool.num_blocks(), boundary_blocks);
        assert_eq!(pool.resident_bytes(), 8 * gran);
        assert!(!pool.shrink_pending());
        assert!(notified.lock().unwrap().is_empty());

        // Raise headroom to exact physical_delta: 1-block grow must succeed cleanly!
        asked.lock().unwrap().clear();
        *headroom.lock().unwrap() = physical_delta;
        assert!(
            adapter.try_grow_pool(1),
            "governor must admit 1-block VMM grow when headroom >= physical mapping delta"
        );
        assert_eq!(*asked.lock().unwrap(), vec![physical_delta]);
        assert_eq!(pool.num_blocks(), boundary_blocks + 1);
        assert_eq!(pool.resident_bytes(), 16 * gran);
        assert_eq!(adapter.pool_resident_bytes(), 16 * gran);
        assert_eq!(*notified.lock().unwrap(), vec![16 * gran]);

        // Subsequent 1-block grow within the newly mapped 2nd chunk needs 0 physical bytes!
        asked.lock().unwrap().clear();
        *headroom.lock().unwrap() = 0;
        assert_eq!(
            adapter
                .grow_admission_bytes(boundary_blocks + 2)
                .expect("in-chunk admission bytes"),
            0
        );
        assert!(adapter.try_grow_pool(1));
        assert_eq!(*asked.lock().unwrap(), vec![0]);
        assert_eq!(pool.num_blocks(), boundary_blocks + 2);
        assert_eq!(pool.resident_bytes(), 16 * gran);
    }

    /// Regression test (Round 2 Finding 3): a mixed VMM+legacy pool (large K/V
    /// `>= 2 MiB` on VMM + small index plane `< 2 MiB` on legacy across 8 layers)
    /// must request single-layer transient overlap from the governor (NOT
    /// all-layer legacy staging) and complete `try_grow_pool` cleanly when
    /// governor headroom matches that exact single-layer budget.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_vmm_mixed_pool_grow_fits_tight_single_layer_governor_budget() {
        if !mlx_core::accelerator::cuda_ops_available()
            || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() }
        {
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0);

        // 8 layers, block_size=32, num_kv_heads=2, head_size=256, BF16,
        // with 32x256 BF16 index plane:
        //   K/V per block = 32 KiB -> 96 blocks = 3 MiB (>= 2 MiB -> VMM)
        //   Index per block = 16 KiB -> 96 blocks = 1.5 MiB (< 2 MiB -> Legacy)
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 2,
            head_size: 256,
            num_layers: 8,
            gpu_memory_mb: 256,
            max_seq_len: Some(96 * 32),
            max_batch_size: Some(2),
        };
        let layout = mlx_paged_attn::PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 32,
            index_dimension: 256,
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new_with_layout(
                cfg,
                32,
                96,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
                layout,
            )
            .expect("mixed VMM+legacy pool"),
        );
        assert!(pool.has_vmm_planes());
        assert!(!pool.is_zero_copy_resizable());

        let allocator = Arc::new(Mutex::new(BlockAllocator::new(32, 96, 32)));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 32)
            .expect("adapter");
        adapter.set_extent_growth(64);

        let delta = pool.projected_grow_delta_bytes(96).expect("delta");
        let transient = adapter.grow_transient_bytes(96).expect("transient");
        let admission_bytes = adapter.grow_admission_bytes(96).expect("admission");
        assert_eq!(admission_bytes, delta + transient);
        // Naive all-layers legacy staging needs `8 * old_index` (= 4 MiB) extra
        // overlap on top of `delta`, whereas single-layer `transient` is only
        // `1 * old_layer` (= 2.5 MiB).
        let all_layer_legacy_overlap = 8 * (32 * 16 * 1024u64);
        assert!(
            transient < all_layer_legacy_overlap,
            "single-layer transient ({transient}) must stay below all-8-layer legacy overlap ({all_layer_legacy_overlap})"
        );

        struct TightBudgetAdmission {
            budget: u64,
            asked: Arc<Mutex<Vec<u64>>>,
        }
        impl PoolAdmission for TightBudgetAdmission {
            fn admit_grow(
                &self,
                bytes: u64,
                grow: &mut dyn FnMut() -> Result<bool, String>,
            ) -> bool {
                self.asked.lock().unwrap().push(bytes);
                if bytes > self.budget {
                    return false;
                }
                grow().unwrap_or(false)
            }
            fn held_blocks(&self) -> u32 {
                0
            }
        }

        let asked = Arc::new(Mutex::new(Vec::<u64>::new()));
        adapter.set_admission(Arc::new(TightBudgetAdmission {
            budget: admission_bytes,
            asked: Arc::clone(&asked),
        }));
        assert!(
            adapter.try_grow_pool(64),
            "mixed VMM+legacy grow must succeed under tight single-layer governor budget"
        );
        assert_eq!(*asked.lock().unwrap(), vec![admission_bytes]);
        assert_eq!(pool.num_blocks(), 96);
    }

    /// Regression test (Round 4 Finding 2): a CUDA VMM pool whose initial
    /// logical size rounds up to `gran_min` (`2 MiB`) per plane MUST register
    /// `adapter.pool_resident_bytes()` with `cache_limit::coordinator()` so
    /// `grow_headroom_probe` computes exact sibling reservations BEFORE the
    /// first resize (never undercounting sibling pools by `resident - logical`).
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_vmm_initial_registration_uses_resident_bytes_for_grow_headroom_probe() {
        if !mlx_core::accelerator::cuda_ops_available()
            || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() }
        {
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0);

        // 4 layers (8 planes), block_size=32, num_kv_heads=4, head_size=256, BF16:
        // 1 block/plane = 64 KiB; `boundary_blocks = gran / 64 KiB` (32 blocks for 2 MiB gran).
        // Start at `initial_blocks = boundary_blocks / 4` (8 blocks) so logical = 4 MiB
        // while VMM resident = 8 * gran (16 MiB) -> 12 MiB rounding gap before any resize!
        let per_plane_block = 64u64 << 10;
        assert_eq!(gran % per_plane_block, 0);
        let boundary_blocks = (gran / per_plane_block) as u32;
        let initial_blocks = (boundary_blocks / 4).max(1);
        assert!(initial_blocks < boundary_blocks);
        let max_blocks = boundary_blocks * 2;
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 4,
            head_size: 256,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(max_blocks * 32),
            max_batch_size: Some(2),
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new(
                cfg,
                initial_blocks,
                max_blocks,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            )
            .expect("vmm pool"),
        );
        assert!(pool.is_zero_copy_resizable());
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            initial_blocks,
            max_blocks,
            32,
        )));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 32)
            .expect("adapter");
        adapter.set_extent_growth(1);

        let logical_bytes = adapter.pool_allocated_bytes().expect("logical bytes");
        let resident_bytes = adapter.pool_resident_bytes();
        assert_eq!(resident_bytes, 8 * gran);
        assert!(
            resident_bytes > logical_bytes,
            "VMM pool must have resident ({resident_bytes}) > logical ({logical_bytes})"
        );

        let coord = mlx_core::cache_limit::coordinator();
        let baseline = coord.registered_pool_bytes();
        let sibling_pool_bytes = 10u64 << 20;
        let _sibling_guard = coord.register_pool(sibling_pool_bytes);
        let expected_sibling = baseline
            .saturating_add(sibling_pool_bytes)
            .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES);

        // Register our VMM pool with `pool_resident_bytes()` (matching initial load & restore).
        let own_guard = coord.register_pool(resident_bytes);
        let pool_id = own_guard.id();
        adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
            mlx_core::cache_limit::coordinator().update_pool(pool_id, bytes);
        })));
        assert_eq!(
            coord.registered_pool_bytes(),
            expected_sibling
                .saturating_add(resident_bytes)
                .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES)
        );

        // Before the first resize: growing to `boundary_blocks` has 0 VMM rounding overhead
        // and 0 transient overlap, so `grow_headroom_extra_reserved_bytes(boundary_blocks)`
        // must equal the EXACT sibling reservation (zero undercounting!).
        let extra = adapter
            .grow_headroom_extra_reserved_bytes(boundary_blocks)
            .expect("extra reserved bytes");
        assert_eq!(
            extra, expected_sibling,
            "grow_headroom_probe must preserve exact sibling reservation before first resize"
        );

        // Contrast: registering logical `pool_allocated_bytes()` would have undercounted
        // the sibling by `resident_bytes - logical_bytes`!
        let buggy_total = expected_sibling
            .saturating_add(logical_bytes)
            .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES);
        let buggy_sibling_estimate = buggy_total
            .saturating_sub(resident_bytes.saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES));
        assert!(
            buggy_sibling_estimate < expected_sibling,
            "confirm test geometry catches logical-registration undercounting"
        );

        // Grow across the 2 MiB boundary (`initial_blocks -> boundary_blocks + 1`) and
        // verify the coordinator & headroom probe remain exact afterwards too!
        let grow_delta = (boundary_blocks + 1) - initial_blocks;
        assert!(adapter.try_grow_pool(grow_delta));
        let grown_resident = adapter.pool_resident_bytes();
        assert_eq!(grown_resident, 16 * gran);
        assert_eq!(
            coord.registered_pool_bytes(),
            expected_sibling
                .saturating_add(grown_resident)
                .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES)
        );
        assert_eq!(
            adapter
                .grow_headroom_extra_reserved_bytes(max_blocks)
                .expect("post-grow extra reserved bytes"),
            expected_sibling
        );
        drop(own_guard);
    }

    /// Regression test (Round 4 Finding 3): on CUDA VMM pools, shrink MUST
    /// return the actual physical `resident_bytes()` delta — `0` when staying
    /// within one `gran_min` (`2 MiB`) chunk OR when a surviving external view
    /// pins the tail mapping across a chunk boundary, and `num_planes * gran`
    /// once the tail chunks are genuinely unmapped!
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_vmm_shrink_returns_physical_resident_delta_and_zero_when_pinned() {
        if !mlx_core::accelerator::cuda_ops_available()
            || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() }
        {
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0);

        let per_plane_block = 64u64 << 10;
        assert_eq!(gran % per_plane_block, 0);
        let boundary_blocks = (gran / per_plane_block) as u32;
        let max_blocks = boundary_blocks * 2;
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 4,
            head_size: 256,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(max_blocks * 32),
            max_batch_size: Some(2),
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new(
                cfg,
                boundary_blocks,
                max_blocks,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            )
            .expect("vmm pool"),
        );
        assert!(pool.is_zero_copy_resizable());
        assert_eq!(pool.resident_bytes(), 8 * gran);

        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            boundary_blocks,
            max_blocks,
            32,
        )));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 32)
            .expect("adapter");
        adapter.set_extent_growth(1);
        let coord = mlx_core::cache_limit::coordinator();
        let baseline = coord.registered_pool_bytes();
        let own_guard = coord.register_pool(pool.resident_bytes());
        let pool_id = own_guard.id();
        let strong_before_reader = Arc::strong_count(&pool);
        {
            let weak_pool = Arc::downgrade(&pool);
            coord.set_pool_live_reader(
                pool_id,
                Some(Arc::new(move || {
                    weak_pool.upgrade().map(|p| p.resident_bytes())
                })),
            );
        }
        assert_eq!(
            Arc::strong_count(&pool),
            strong_before_reader,
            "coordinator live reader must hold only a Weak<LayerKVPool> so model unload never leaks"
        );
        let notified = Arc::new(Mutex::new(Vec::<u64>::new()));
        {
            let notified = Arc::clone(&notified);
            adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
                mlx_core::cache_limit::coordinator().update_pool(pool_id, bytes);
                notified.lock().unwrap().push(bytes);
            })));
        }
        assert_eq!(
            coord.registered_pool_bytes(),
            baseline
                .saturating_add(8 * gran)
                .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES)
        );

        // Grow 2 blocks past the gran boundary (`32 -> 34`): resident jumps `8 * gran -> 16 * gran`.
        assert!(adapter.try_grow_pool(2));
        assert_eq!(pool.num_blocks(), boundary_blocks + 2);
        assert_eq!(pool.resident_bytes(), 16 * gran);
        assert_eq!(
            coord.registered_pool_bytes(),
            baseline
                .saturating_add(16 * gran)
                .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES)
        );
        notified.lock().unwrap().clear();

        // Case A: hold blocks `0..=boundary_blocks` so the deepest legal cut is
        // `boundary_blocks + 1` (cannot cross chunk boundary `32`). Shrinking
        // `34 -> 33` stays within the 2nd chunk -> MUST return 0 freed bytes!
        adapter.reset_for_new_request(1).expect("reset req");
        adapter
            .allocate_suffix_blocks((boundary_blocks + 1) * 32)
            .expect("hold boundary_blocks + 1 blocks");
        let freed_in_chunk = adapter.try_release_pool_extents(1, false);
        assert_eq!(pool.num_blocks(), boundary_blocks + 1);
        assert_eq!(pool.resident_bytes(), 16 * gran);
        assert_eq!(
            freed_in_chunk, 0,
            "VMM shrink staying within one gran chunk must report 0 freed bytes"
        );
        assert!(
            notified.lock().unwrap().is_empty(),
            "notifier must not fire when resident bytes are unchanged"
        );
        adapter.release_request().expect("release held blocks");

        // Case B: hold surviving external views of all 8 planes while shrinking across
        // the chunk boundary (`33 -> 32`). Logical crosses the boundary, but views pin
        // every tail chunk -> MUST return 0 freed bytes while views remain live!
        let mut pinned_views: Vec<MxArray> = Vec::with_capacity(8);
        for layer in 0..4u32 {
            let k_raw = pool.key_cache_array_raw(layer).expect("key view");
            let v_raw = pool.value_cache_array_raw(layer).expect("value view");
            pinned_views.push(MxArray::from_handle(k_raw, "test_pinned_k").unwrap());
            pinned_views.push(MxArray::from_handle(v_raw, "test_pinned_v").unwrap());
        }
        let freed_pinned = adapter.try_release_pool_extents(1, false);
        assert_eq!(pool.num_blocks(), boundary_blocks);
        assert_eq!(
            pool.resident_bytes(),
            16 * gran,
            "surviving external views must keep tail VMM chunks mapped"
        );
        assert_eq!(
            coord.registered_pool_bytes(),
            baseline
                .saturating_add(16 * gran)
                .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES),
            "coordinator charge must reflect pinned tail VMM chunks while views stay live"
        );
        assert_eq!(
            freed_pinned, 0,
            "VMM shrink must report 0 freed bytes while surviving views pin tail chunks"
        );
        assert!(
            !pool.shrink_pending(),
            "pinned external views must not report reclaimable shrink_pending()"
        );
        assert!(
            notified.lock().unwrap().is_empty(),
            "notifier must not report freed bytes while tail chunks remain pinned"
        );

        // Drop all surviving external views -> C++ deleter unmaps the tail chunks immediately!
        // Codex Round 5 Finding 2: coordinator's reported pool charge AND headroom probe MUST
        // drop immediately upon unmap, BEFORE any subsequent resize!
        drop(pinned_views);
        assert_eq!(
            pool.resident_bytes(),
            8 * gran,
            "dropping pinned external views must immediately unmap tail VMM chunks"
        );
        assert_eq!(
            coord.registered_pool_bytes(),
            baseline
                .saturating_add(8 * gran)
                .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES),
            "coordinator charge must immediately drop to 8 * gran when final pinned view drops (before any subsequent resize)"
        );
        assert_eq!(
            adapter
                .grow_headroom_extra_reserved_bytes(boundary_blocks)
                .expect("post-unmap extra reserved bytes"),
            baseline,
            "grow_headroom_extra_reserved_bytes must not retain stale 8 * gran self-charge after delayed VMM unmap"
        );

        // Case C: grow back across the boundary (`32 -> 33`) and shrink unpinned (`33 -> 32`):
        // MUST return the exact physical freed bytes (`8 * gran`), NOT the 512 KiB logical delta!
        assert!(adapter.try_grow_pool(1));
        assert_eq!(pool.resident_bytes(), 16 * gran);
        assert_eq!(
            coord.registered_pool_bytes(),
            baseline
                .saturating_add(16 * gran)
                .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES)
        );
        notified.lock().unwrap().clear();

        let freed_unpinned = adapter.try_release_pool_extents(1, false);
        assert_eq!(pool.num_blocks(), boundary_blocks);
        assert_eq!(pool.resident_bytes(), 8 * gran);
        assert_eq!(
            coord.registered_pool_bytes(),
            baseline
                .saturating_add(8 * gran)
                .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES)
        );
        assert_eq!(
            freed_unpinned,
            8 * gran,
            "unpinned VMM shrink across chunk boundary must report actual physical freed bytes"
        );
        assert_eq!(*notified.lock().unwrap(), vec![8 * gran]);

        // Case D: transiently failed `cuMemUnmap` during shrink leaves logical
        // blocks at `boundary_blocks` while tail VMM chunks stay mapped (`16 * gran`).
        // `shrink_pending()` MUST return `true`, and retrying via
        // `try_release_pool_extents` (`finish_pending_shrink()` at the same logical
        // block count) once the fault clears MUST reclaim all `8 * gran` bytes!
        struct ClearVmmFaultGuard;
        impl Drop for ClearVmmFaultGuard {
            fn drop(&mut self) {
                unsafe { mlx_sys::mlx_cuda_kv_vmm_set_fault_for_test(0) };
            }
        }
        assert!(adapter.try_grow_pool(1));
        assert_eq!(pool.num_blocks(), boundary_blocks + 1);
        assert_eq!(pool.resident_bytes(), 16 * gran);
        notified.lock().unwrap().clear();
        {
            let _fault_guard = ClearVmmFaultGuard;
            // Bit 2 = kVmmFaultUnmap.
            unsafe { mlx_sys::mlx_cuda_kv_vmm_set_fault_for_test(2) };
            let freed_faulted = adapter.try_release_pool_extents(1, false);
            assert_eq!(pool.num_blocks(), boundary_blocks);
            assert_eq!(
                pool.resident_bytes(),
                16 * gran,
                "failed cuMemUnmap must leave physical tail chunks mapped"
            );
            assert_eq!(
                freed_faulted, 0,
                "failed cuMemUnmap must report 0 physical bytes freed"
            );
            assert!(
                pool.shrink_pending(),
                "unpinned VMM tail after failed cuMemUnmap must report shrink_pending()"
            );
        }
        let freed_retry = adapter.try_release_pool_extents(1, false);
        assert_eq!(pool.num_blocks(), boundary_blocks);
        assert_eq!(
            pool.resident_bytes(),
            8 * gran,
            "finish_pending_shrink() retry at same logical blocks must unmap VMM tail chunks"
        );
        assert_eq!(
            freed_retry,
            8 * gran,
            "finish_pending_shrink() retry must report reclaimed physical VMM bytes"
        );
        assert!(
            !pool.shrink_pending(),
            "shrink_pending() must clear once VMM tail chunks are reclaimed"
        );
        assert_eq!(*notified.lock().unwrap(), vec![8 * gran]);

        drop(own_guard);
        assert_eq!(coord.registered_pool_bytes(), baseline);
    }

    /// Regression test (Round 7 Finding 2): on a geometrically grown CUDA VMM
    /// pool where a single logical extent cut lands inside a multi-MiB VMM
    /// chunk (and would free 0 physical bytes), `release_free_extents` and
    /// `try_release_pool_extents(..., true)` MUST step down to the reclaimable
    /// VMM chunk boundary when legal (`>= min_legal_blocks`) and return `> 0`
    /// physical bytes, while still respecting held blocks and runway floors.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_vmm_release_extents_crosses_chunk_boundary_when_first_logical_cut_frees_zero() {
        if !mlx_core::accelerator::cuda_ops_available()
            || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() }
        {
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0);

        // 4 layers (8 planes), block_size=32, num_kv_heads=4, head_size=256, BF16:
        // 1 block/plane = 64 KiB. Start at 1 gran per plane (32 blocks for 2 MiB gran)
        // and grow geometrically by one full VMM chunk (`vmm_max_chunk_bytes()`) in one
        // step so chunk 0 = [0..gran] and chunk 1 = [gran..gran+max_chunk].
        let per_plane_block = 64u64 << 10;
        assert_eq!(gran % per_plane_block, 0);
        let boundary_blocks = (gran / per_plane_block) as u32;
        let max_chunk = mlx_paged_attn::LayerKVPool::vmm_max_chunk_bytes();
        assert!(max_chunk > 0, "CUDA VMM max chunk size must be positive");
        let chunk_blocks = (max_chunk.max(gran) / gran) as u32 * boundary_blocks;
        assert!(
            chunk_blocks >= boundary_blocks * 2,
            "geometric chunk must span multiple extents"
        );
        let grown_blocks = boundary_blocks + chunk_blocks;

        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 4,
            head_size: 256,
            num_layers: 4,
            gpu_memory_mb: 1024,
            max_seq_len: Some(grown_blocks * 32),
            max_batch_size: Some(2),
        };
        let pool = Arc::new(
            mlx_paged_attn::LayerKVPool::new(
                cfg,
                boundary_blocks,
                grown_blocks,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            )
            .expect("vmm pool"),
        );
        assert!(pool.is_zero_copy_resizable());
        assert_eq!(pool.resident_bytes(), 8 * gran);

        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            boundary_blocks,
            grown_blocks,
            32,
        )));
        let mut adapter = PagedKVCacheAdapter::new(Arc::clone(&allocator), Arc::clone(&pool), 32)
            .expect("adapter");
        adapter.set_extent_growth(boundary_blocks);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));

        // Grow in one geometric jump across the 16 MiB VMM chunk: `boundary_blocks -> grown_blocks`.
        assert!(adapter.try_grow_pool(chunk_blocks));
        assert_eq!(pool.num_blocks(), grown_blocks);
        let grown_resident = pool.resident_bytes();
        let expected_chunk_reclaim = grown_resident - 8 * gran;
        assert!(expected_chunk_reclaim >= 8 * gran);

        // Confirm `vmm_reclaim_target_blocks` identifies the exact chunk boundary when
        // the first logical extent cut (`grown_blocks - boundary_blocks`) lands inside chunk 1.
        let first_logical_cut = grown_blocks - boundary_blocks;
        assert_eq!(
            pool.vmm_reclaim_target_blocks(first_logical_cut, boundary_blocks),
            boundary_blocks,
            "first logical extent cut lands inside the 16 MiB chunk; VMM helper must target boundary_blocks"
        );

        // 1. `release_free_extents` with a small shortfall (1 byte -> 1 logical extent):
        //    MUST cross all the way to `boundary_blocks` and reclaim the whole 16 MiB chunk!
        let freed = adapter.release_free_extents(1, false);
        assert_eq!(pool.num_blocks(), boundary_blocks);
        assert_eq!(pool.resident_bytes(), 8 * gran);
        assert_eq!(
            freed, expected_chunk_reclaim,
            "release_free_extents must cross the VMM chunk boundary and report physical bytes freed"
        );

        // 2. Grow back and hold `boundary_blocks * 2` blocks so `min_legal > boundary_blocks`:
        //    `release_free_extents(1, false)` must NOT violate held blocks and must NOT
        //    over-cut beyond the first logical extent when no legal cut can free a VMM chunk.
        assert!(adapter.try_grow_pool(chunk_blocks));
        assert_eq!(pool.resident_bytes(), grown_resident);
        adapter.reset_for_new_request(10).expect("reset req");
        adapter
            .allocate_suffix_blocks(boundary_blocks * 2 * 32)
            .expect("hold 2 extents");
        let freed_blocked = adapter.release_free_extents(1, false);
        assert_eq!(
            freed_blocked, 0,
            "when held blocks prevent reaching the VMM chunk boundary, physical freed bytes must be 0"
        );
        assert_eq!(
            pool.num_blocks(),
            first_logical_cut,
            "must not over-cut past the requested logical extent when no legal cut frees a VMM chunk"
        );
        assert_eq!(pool.resident_bytes(), grown_resident);
        adapter.release_request().expect("release held blocks");

        // 3. Register cache-only prefix blocks above `boundary_blocks` so free-only release
        //    cannot reach `boundary_blocks`, then verify the evicting path
        //    (`try_release_pool_extents(1, true)`) evicts dead leaves past the chunk boundary
        //    and reclaims the full physical chunk.
        let cached_blocks = boundary_blocks * 2;
        let tokens: Vec<u32> = (1..=(cached_blocks * 32)).collect();
        adapter.reset_for_new_request(11).expect("reset req 11");
        adapter
            .allocate_suffix_blocks(tokens.len() as u32)
            .expect("alloc cached prefix");
        adapter.record_tokens(&tokens).expect("record tokens");
        assert_eq!(
            adapter
                .register_full_blocks_for_reuse(&[], 0)
                .expect("register prefix blocks"),
            cached_blocks
        );
        adapter.release_request().expect("release to cache-only");

        let freed_evict = adapter.try_release_pool_extents(1, true);
        assert_eq!(pool.num_blocks(), boundary_blocks);
        assert_eq!(pool.resident_bytes(), 8 * gran);
        assert_eq!(
            freed_evict, expected_chunk_reclaim,
            "evicting release must step past the VMM chunk boundary and reclaim physical bytes"
        );
    }
}
