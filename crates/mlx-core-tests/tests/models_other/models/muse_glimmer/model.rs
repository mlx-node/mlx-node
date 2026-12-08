mod dflash_schedule_tests {
    use mlx_core::models::muse_glimmer::model::resolve_dflash_schedule;

    #[test]
    fn external_dflash_uses_the_checkpoint_block_instead_of_the_mtp_head_clamp() {
        assert_eq!(resolve_dflash_schedule(None, None, 16), (16, true));
        assert_eq!(resolve_dflash_schedule(Some(16), None, 16), (16, false));
        assert_eq!(resolve_dflash_schedule(Some(99), None, 16), (16, false));
        assert_eq!(resolve_dflash_schedule(Some(-1), Some(true), 16), (1, true));
    }
}

mod context_limit_tests {
    use mlx_core::models::muse_glimmer::model::MuseGlimmerContextLimits;

    #[test]
    fn paged_effective_window_is_min_trained_and_pool() {
        let limits =
            MuseGlimmerContextLimits::from_parts(131_072, Some((131_072, 8_192, 16)), None);
        assert_eq!(limits.trained_window_tokens, 131_072);
        assert_eq!(limits.effective_window_tokens, 131_072);
        assert_eq!(limits.paged_block_capacity, 8_192);
        assert_eq!(limits.paged_block_size, 16);
    }

    #[test]
    fn paged_effective_window_follows_a_smaller_pool() {
        let limits = MuseGlimmerContextLimits::from_parts(131_072, Some((32_768, 2_048, 16)), None);
        assert_eq!(limits.effective_window_tokens, 32_768);
        assert_eq!(limits.paged_block_capacity, 2_048);
        assert_eq!(limits.paged_block_size, 16);
    }

    #[test]
    fn a_flat_only_runtime_publishes_the_trained_window() {
        let limits = MuseGlimmerContextLimits::from_parts(131_072, None, None);
        assert_eq!(limits.effective_window_tokens, 131_072);
        assert_eq!(limits.paged_block_capacity, 0);
        assert_eq!(limits.paged_block_size, 0);
    }

    #[test]
    fn a_flat_only_runtime_ignores_the_paged_env_cap() {
        let limits = MuseGlimmerContextLimits::from_parts(131_072, None, Some(32_768));
        assert_eq!(limits.effective_window_tokens, 131_072);
        assert_eq!(limits.paged_block_capacity, 0);
        assert_eq!(limits.paged_block_size, 0);
    }

    #[test]
    fn explicit_env_cap_is_published_unset_does_not_impose_32k() {
        let capped =
            MuseGlimmerContextLimits::from_parts(131_072, Some((131_072, 8_192, 16)), Some(32_768));
        assert_eq!(capped.effective_window_tokens, 32_768);
        let unset = MuseGlimmerContextLimits::from_parts(131_072, Some((131_072, 8_192, 16)), None);
        assert_eq!(unset.effective_window_tokens, 131_072);
    }
}

mod spec_paged_settle_tests {
    //! T-D0.4 gating tests: the settle-basis parameter on the unified paged
    //! layer loop and its tap surface — every one behavior-neutral for the
    //! autoregressive lane, whose callers stay on `MusePagedSettle::Cursor`.

    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use mlx_core::engine::backend::ChatBackend;
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::types::ChatConfig;
    use mlx_core::models::muse_glimmer::cold_sidecar;
    use mlx_core::models::muse_glimmer::model::spec_paged_settle_tests::{
        BLOCK_SIZE, maybe_tiny_inner, maybe_tiny_inner_sized,
    };
    use mlx_core::models::muse_glimmer::model::{
        MuseGlimmerInner, MusePagedSettle, validate_paged_tap_layer_ids_for_test,
    };
    use mlx_core::transformer::paged_kv_cache_adapter::{
        ColdContextBacking, ColdTierContext, SeqId,
    };

    /// Cache-lane selection and the engine planner must agree about an
    /// `enable_mtp` command on a checkpoint with NO DFlash drafter: the plan
    /// is plain paged autoregressive, so the barrier must leave the pools
    /// visible instead of installing flat caches the next turn cannot
    /// continue from.
    ///
    /// MUTATION: drop the `self.dflash.is_some()` conjunct from
    /// `requires_flat_lane` — the first assertion fails while the planner
    /// still reports paged AR, which is exactly the split this pins shut.
    #[test]
    fn a_drafterless_enable_mtp_command_keeps_the_paged_cache_lane() {
        let Some(inner) = maybe_tiny_inner() else {
            eprintln!("skipping (no Metal backend)");
            return;
        };
        assert!(!inner.has_dflash(), "fixture must carry no DFlash drafter");
        assert!(inner.paged.is_some(), "fixture must own the paged pools");

        let (reply, _result) = tokio::sync::oneshot::channel();
        let command = ChatCmd::SessionStart {
            messages: Vec::new(),
            config: ChatConfig {
                enable_mtp: Some(true),
                ..ChatConfig::default()
            },
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        assert!(
            !inner.requires_flat_lane(&command),
            "with no drafter loaded there is nothing the flat target caches would serve"
        );

        let plan = mlx_core::engine::plan::TurnPlan::resolve(
            ChatBackend::execution_plan(&inner),
            mlx_core::engine::plan::TurnRequest {
                is_delta: false,
                input_media: mlx_core::engine::plan::MediaCapabilities::NONE,
                context_media: mlx_core::engine::plan::MediaCapabilities::NONE,
                speculative_requested: true,
                streaming: false,
            },
        );
        assert_eq!(
            plan.decoder,
            mlx_core::engine::plan::DecoderPlan::Autoregressive
        );
        assert_eq!(
            plan.path(),
            mlx_core::engine::plan::TurnPath::Paged,
            "the lane the barrier selects must be the lane the planner names"
        );
    }

    /// A real sliding cold tier at a temp dir, so the rung walk actually
    /// captures — an empty-ladder run would compare nothing.
    fn attach_cold_tier(inner: &mut MuseGlimmerInner, root: &std::path::Path) {
        let manager = mlx_paged_attn::ColdCacheManager::open_default_at(root.to_path_buf())
            .expect("temp-dir cold cache must open");
        let policy = cold_sidecar::policy(&inner.config)
            .expect("tiny geometry must yield a sliding sidecar policy");
        inner
            .paged
            .as_mut()
            .expect("tiny paged runtime")
            .coordinator
            .full_adapter_mut()
            .set_cold_tier(ColdTierContext {
                manager: Arc::new(manager),
                fingerprint: mlx_paged_attn::ColdCacheFingerprint::from_components([
                    b"muse-spec-paged-settle".as_slice(),
                ]),
                backing: ColdContextBacking::Sidecar(policy),
            });
    }

    fn group_count(inner: &MuseGlimmerInner) -> usize {
        inner
            .paged
            .as_ref()
            .expect("tiny paged runtime")
            .routes
            .iter()
            .map(|route| route.group_id + 1)
            .max()
            .expect("tiny routes must be non-empty")
    }

    fn block_ids_per_group(inner: &MuseGlimmerInner, seq_id: SeqId) -> Vec<Vec<u32>> {
        let coordinator = &inner
            .paged
            .as_ref()
            .expect("tiny paged runtime")
            .coordinator;
        (0..group_count(inner))
            .map(|group_id| {
                coordinator
                    .adapter(group_id)
                    .expect("group adapter")
                    .block_table_for(seq_id)
                    .expect("block table")
                    .blocks()
                    .iter()
                    .map(|block| block.block_id)
                    .collect()
            })
            .collect()
    }

    fn captured_rungs(inner: &MuseGlimmerInner, seq_id: SeqId) -> Vec<(u32, Vec<u32>)> {
        inner.captured_sliding_cold_rungs(seq_id)
    }

    /// One sequence's full settle trace: per-settle block-id snapshots for
    /// every group, the cursor at each settle, and the captured cold rungs.
    struct SettleTrace {
        step_block_ids: Vec<Vec<Vec<u32>>>,
        cursors: Vec<u32>,
        rungs: Vec<(u32, Vec<u32>)>,
    }

    /// Chunks of 3 keep the prune cutoff off block alignment; the final
    /// 5-chunk lands the LAST settle exactly on the 32-token anchor rung, so
    /// an exclusive frontier comparison has no later settle to hide behind.
    const SCHEDULE: [u32; 10] = [3, 3, 3, 3, 3, 3, 3, 3, 3, 5];

    fn drive_settles(
        inner: &mut MuseGlimmerInner,
        seq_id: SeqId,
        committed_basis: bool,
    ) -> SettleTrace {
        inner
            .paged
            .as_mut()
            .expect("tiny paged runtime")
            .coordinator
            .reset_scheduled_request(seq_id)
            .expect("reset");
        inner.set_active_paged_owner(seq_id);
        let mut next_token = 0u32;
        let mut step_block_ids = Vec::new();
        let mut cursors = Vec::new();
        for chunk_len in SCHEDULE {
            let tokens: Vec<u32> = (next_token..next_token + chunk_len).collect();
            let first_position = next_token;
            next_token += chunk_len;
            let settle = if committed_basis {
                MusePagedSettle::Committed(next_token)
            } else {
                MusePagedSettle::Cursor
            };
            inner
                .run_paged_layer_loop_for_test(&tokens, first_position, true, settle, None)
                .expect("paged layer loop");
            let cursor = inner
                .paged
                .as_ref()
                .expect("tiny paged runtime")
                .coordinator
                .full_adapter()
                .current_token_count_for(seq_id)
                .expect("cursor");
            cursors.push(cursor);
            step_block_ids.push(block_ids_per_group(inner, seq_id));
        }
        let rungs = captured_rungs(inner, seq_id);
        inner.release_paged_request(seq_id).expect("release");
        SettleTrace {
            step_block_ids,
            cursors,
            rungs,
        }
    }

    /// Per-step nulled-position patterns for one trace: a position is nulled
    /// iff its block id equals the trace-final id of position 0 (the shared
    /// null sentinel once the window has passed block 0; the sentinel block
    /// is adapter-owned and never freed, so no live block can alias it).
    fn null_patterns(trace: &SettleTrace) -> Vec<Vec<Vec<bool>>> {
        let final_step = trace.step_block_ids.last().expect("at least one settle");
        let null_ids: Vec<u32> = final_step.iter().map(|ids| ids[0]).collect();
        trace
            .step_block_ids
            .iter()
            .map(|groups| {
                groups
                    .iter()
                    .zip(&null_ids)
                    .map(|(ids, &null_id)| ids.iter().map(|&id| id == null_id).collect())
                    .collect()
            })
            .collect()
    }

    /// When committed == cursor (every autoregressive step), the
    /// committed-basis settle must be indistinguishable from the cursor-basis
    /// settle: bit-equal nulled-block sets in every group at every step, and
    /// identical captured checkpoint rungs — including the rung the last
    /// settle lands on exactly. Mutation this catches: the loop's settle
    /// parameterization changing autoregressive behavior (either basis arm
    /// drifting by even one token moves a retirement boundary or drops the
    /// on-frontier rung).
    #[test]
    fn settle_at_committed_equals_cursor_when_equal() {
        let Some(mut inner) = maybe_tiny_inner() else {
            eprintln!("skipping settle_at_committed_equals_cursor_when_equal: Metal unavailable");
            return;
        };
        let root =
            std::env::temp_dir().join(format!("mlx-muse-spec-paged-settle-{}", std::process::id()));
        attach_cold_tier(&mut inner, &root);

        let cursor_trace = drive_settles(&mut inner, 21, false);
        let committed_trace = drive_settles(&mut inner, 22, true);

        assert_eq!(cursor_trace.cursors, committed_trace.cursors);
        assert_eq!(
            null_patterns(&cursor_trace),
            null_patterns(&committed_trace),
            "committed == cursor must null bit-equal block sets in every group at every settle"
        );

        // Non-vacuity: the window actually retired blocks...
        let final_patterns = null_patterns(&cursor_trace);
        let final_step = final_patterns.last().expect("final settle");
        assert!(
            final_step
                .iter()
                .any(|pattern| pattern.iter().filter(|&&nulled| nulled).count() >= 2),
            "the schedule must drive at least two blocks out of the sliding window"
        );
        // ...and both bases captured the same rung ladder, ending on the rung
        // the final settle lands on exactly.
        let expected_rungs = vec![
            (8u32, (0..8).collect::<Vec<u32>>()),
            (32u32, (0..32).collect::<Vec<u32>>()),
        ];
        assert_eq!(
            cursor_trace.rungs, expected_rungs,
            "the cursor-basis settle must capture the rung landing exactly on the frontier"
        );
        assert_eq!(
            committed_trace.rungs, expected_rungs,
            "the committed-basis settle must capture the same rungs at committed == cursor"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The tap contract is validated before the loop records the chunk, so a
    /// bad tap changes no cache state. Mutation this catches: dropping the
    /// validation call from the loop head.
    #[test]
    fn paged_loop_rejects_bad_tap_ids_before_recording() {
        let Some(mut inner) = maybe_tiny_inner() else {
            eprintln!(
                "skipping paged_loop_rejects_bad_tap_ids_before_recording: Metal unavailable"
            );
            return;
        };
        let seq_id = 41;
        inner
            .paged
            .as_mut()
            .expect("tiny paged runtime")
            .coordinator
            .reset_scheduled_request(seq_id)
            .expect("reset");
        inner.set_active_paged_owner(seq_id);
        let layer_ids = [0usize];
        assert!(
            inner
                .run_paged_layer_loop_for_test(
                    &[1, 2],
                    0,
                    true,
                    MusePagedSettle::Cursor,
                    Some(&layer_ids),
                )
                .is_err(),
            "tap ids at or past the layer count must be rejected"
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .expect("tiny paged runtime")
                .coordinator
                .request_token_count_all(seq_id)
                .expect("token count"),
            0,
            "a rejected tap must not record the chunk"
        );
        inner.release_paged_request(seq_id).expect("release");
    }

    /// At the max pool a batched wave records nothing it cannot cover: the
    /// full group (3/3) holds rows 1 and 2 at one full block each plus one
    /// dead cached block, so the wave needs 2 blocks against 1 evictable.
    /// Mutation: drop the `check_wave_fits_all` call in
    /// `run_paged_decode_step_batched` → red (row 1 takes the dead block, the
    /// chain no longer hits, the error says 1 more block).
    #[test]
    fn max_pool_wave_records_nothing_it_cannot_cover() {
        let Some(mut inner) = maybe_tiny_inner_sized(3) else {
            eprintln!("skipping max_pool_wave_records_nothing_it_cannot_cover: Metal unavailable");
            return;
        };
        let full: Vec<u32> = (0..BLOCK_SIZE).collect();
        {
            let coordinator = &mut inner
                .paged
                .as_mut()
                .expect("tiny paged runtime")
                .coordinator;
            for seq_id in [1, 2] {
                coordinator.reset_scheduled_request(seq_id).expect("reset");
                coordinator
                    .record_tokens_all(seq_id, &full)
                    .expect("record");
            }
        }
        let dead: Vec<u32> = (40..40 + BLOCK_SIZE).collect();
        let allocator = Arc::clone(
            inner
                .paged
                .as_ref()
                .expect("tiny paged runtime")
                .coordinator
                .full_adapter()
                .allocator(),
        );
        {
            let mut guard = allocator.lock().unwrap();
            let block = guard.allocate().expect("the third full-group block");
            guard
                .cache_full_blocks(&dead, &[Arc::clone(&block)], BLOCK_SIZE, &[], 0)
                .expect("cache the dead chain");
            guard.free(block);
            assert_eq!(guard.num_free_blocks(), 0);
        }

        let error = match inner.run_paged_decode_step_batched(&[(1, 5), (2, 6)]) {
            Ok(_) => panic!("the wave needs 2 blocks with 1 evictable"),
            Err(error) => error.reason,
        };
        assert!(
            error.contains("could not reserve 2 more block"),
            "got: {error}"
        );
        let coordinator = &inner
            .paged
            .as_ref()
            .expect("tiny paged runtime")
            .coordinator;
        for seq_id in [1, 2] {
            assert_eq!(
                coordinator.request_token_count_all(seq_id).expect("count"),
                BLOCK_SIZE
            );
        }
        let mut guard = allocator.lock().unwrap();
        let (hit, _) = guard.find_longest_cache_hit(&dead, BLOCK_SIZE, &[], 0);
        assert_eq!(hit.len(), 1, "the dead chain must still hit");
        for block in hit {
            guard.free(block);
        }
    }

    /// The pure half of the tap contract: strictly ascending decoder indices
    /// below the layer count, `None` always valid.
    #[test]
    fn paged_tap_layer_ids_must_be_strictly_ascending_and_in_range() {
        let check = |ids: &[usize], num_layers: usize| {
            validate_paged_tap_layer_ids_for_test(Some(ids), num_layers).is_ok()
        };
        assert!(validate_paged_tap_layer_ids_for_test(None, 0).is_ok());
        assert!(check(&[], 0));
        assert!(check(&[0, 2, 3], 4));
        assert!(!check(&[2, 0], 4), "descending ids must be rejected");
        assert!(!check(&[1, 1], 4), "duplicate ids must be rejected");
        assert!(!check(&[4], 4), "an id at the layer count must be rejected");
    }
}
