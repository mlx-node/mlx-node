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

    #[test]
    fn plan_limits_publish_governor_metadata_and_load_options_disk_tier() {
        use mlx_core::disk_tier::CacheDisk;
        use mlx_core::models::muse_glimmer::model::MuseGlimmerLoadOptions;
        use mlx_core::transformer::KvFormat;

        let limits = MuseGlimmerContextLimits::from_plan_parts(
            131_072,
            65_536,
            4_096,
            16,
            true,
            KvFormat::Int8,
            true,
            Some(7),
        );
        assert_eq!(limits.trained_window_tokens, 131_072);
        assert_eq!(limits.effective_window_tokens, 65_536);
        assert_eq!(limits.paged_block_capacity, 4_096);
        assert_eq!(limits.paged_block_size, 16);
        assert!(limits.rest_of_window_output_budget);
        assert!(limits.omitted_budget_is_rest_of_window);
        assert_eq!(limits.kv_format, "int8");
        assert_eq!(limits.attention_queries, "int8");
        assert_eq!(limits.governor_model_id, Some(7.0));

        let opts_off = MuseGlimmerLoadOptions {
            cache_disk: Some("0".to_string()),
            ..Default::default()
        };
        let tier_off = opts_off.disk_tier_with_env("Muse-Glimmer", None).unwrap();
        assert_eq!(tier_off.cache_disk, CacheDisk::Off);

        let opts_on = MuseGlimmerLoadOptions {
            cache_disk: Some("auto".to_string()),
            cache_dir: Some("/tmp/muse-test-tier".to_string()),
            persist_paged_cache: Some(true),
            ..Default::default()
        };
        let tier_on = opts_on.disk_tier_with_env("Muse-Glimmer", None).unwrap();
        assert_ne!(tier_on.cache_disk, CacheDisk::Off);
        assert!(tier_on.persistent);
        assert_eq!(
            tier_on.cache_dir.as_deref(),
            Some(std::path::Path::new("/tmp/muse-test-tier"))
        );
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

    #[test]
    fn resolve_params_applies_generation_config_defaults_and_preserves_overrides() {
        use mlx_core::engine::ModelGenerationDefaults;
        use mlx_core::engine::backend::ChatBackend;
        use mlx_core::engine::types::ChatConfig;

        let Some(mut inner) = maybe_tiny_inner() else {
            return;
        };
        inner.set_gen_defaults_for_test(ModelGenerationDefaults {
            temperature: Some(1.0),
            top_p: Some(0.95),
            top_k: Some(64),
            min_p: Some(0.05),
            repetition_penalty: None,
            do_sample: None,
            eos_token_ids: Vec::new(),
        });

        let default_resolved = inner.resolve_params(&ChatConfig::default());
        let sc = default_resolved
            .sampling_config
            .expect("sampling_config must be populated from generation_config defaults");
        assert_eq!(sc.temperature, Some(1.0));
        assert_eq!(sc.top_p, Some(0.95));
        assert_eq!(sc.top_k, Some(64));
        assert_eq!(sc.min_p, Some(0.05));

        let custom = ChatConfig {
            temperature: Some(0.2),
            top_k: Some(10),
            ..Default::default()
        };
        let custom_resolved = inner.resolve_params(&custom);
        let custom_sc = custom_resolved
            .sampling_config
            .expect("sampling_config must be populated");
        assert_eq!(custom_sc.temperature, Some(0.2));
        assert_eq!(custom_sc.top_k, Some(10));
        assert_eq!(custom_sc.top_p, Some(0.95));
    }

    #[test]
    fn reset_caches_clears_draft_windows_and_per_seq_state() {
        use mlx_core::engine::backend::{ChatBackend, ResetScope};

        let Some(mut inner) = maybe_tiny_inner() else {
            return;
        };
        inner.seed_draft_window_maps_for_test(11, 8).unwrap();
        assert_eq!(inner.draft_window_counts_for_test(), (1, 1, 1, 1, 1));

        inner.reset_caches(ResetScope::Command).unwrap();
        assert_eq!(
            inner.draft_window_counts_for_test(),
            (0, 0, 0, 0, 0),
            "reset_caches must clear draft_windows, block_boundary_draft_window, \
             restored_draft_windows, seq_reuse_cache, and seq_cache_salt"
        );
    }

    #[test]
    fn fused_forward_skips_non_final_prefill_logits_and_matches_greedy_argmax() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2026) else {
            return;
        };
        let seq_id = 77;
        inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .reset_scheduled_request(seq_id)
            .unwrap();
        // Non-final prefill chunk must skip lm_head and return Ok(None).
        let non_final = inner
            .run_paged_prefill_slice_opt_for_test(seq_id, &[1, 2, 3, 4], 0, false)
            .unwrap();
        assert!(
            non_final.is_none(),
            "non-final prefill chunk must skip project_logits"
        );
        // Final prefill chunk returns logits for the last token.
        let final_logits = inner
            .run_paged_prefill_slice_opt_for_test(seq_id, &[5, 6], 4, true)
            .unwrap()
            .expect("final prefill chunk must return logits");
        final_logits.eval();
        let paged_vec = final_logits.to_float32().unwrap();

        // Compare against fused flat forward over the identical 6-token sequence.
        let flat_all = inner
            .forward_fused_flat_for_test(&[1, 2, 3, 4, 5, 6])
            .unwrap();
        flat_all.eval();
        let flat_shape = flat_all.shape().unwrap();
        let vocab = flat_shape[2] as usize;
        let flat_vec = flat_all.to_float32().unwrap();
        let flat_last = &flat_vec[flat_vec.len() - vocab..];
        assert_eq!(paged_vec.len(), vocab);
        let max_err = paged_vec
            .iter()
            .zip(flat_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 5e-2,
            "fused paged vs fused flat last-token logits diverged: max_err={max_err}"
        );

        // Verify zero-DRAM greedy argmax agrees with logits argmax on the next decode token.
        let mut inner_greedy = seeded_inner(2026).unwrap();
        inner_greedy
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .reset_scheduled_request(seq_id)
            .unwrap();
        inner_greedy
            .run_paged_prefill_slice_opt_for_test(seq_id, &[1, 2, 3, 4, 5, 6], 0, true)
            .unwrap()
            .unwrap()
            .eval();

        let next_tok = 9u32;
        let logits_step = inner.paged_decode_step_for_test(seq_id, next_tok).unwrap();
        logits_step.eval();
        let step_vals = logits_step.to_float32().unwrap();
        let expected_id = step_vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as i32)
            .unwrap();

        let greedy_id = inner_greedy
            .paged_decode_greedy_for_test(seq_id, next_tok)
            .unwrap();
        greedy_id.eval();
        let got_id = greedy_id.to_int32().unwrap()[0];
        assert_eq!(
            got_id, expected_id,
            "greedy fused argmax ({got_id}) must match full logits argmax ({expected_id})"
        );
    }
}

mod state_disk_breakpoint_tests {
    use std::time::{Duration, Instant};

    use mlx_core::engine::backend::{ChatBackend, PagedPrefix, ResetScope};
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledPrefixAdmission};
    use mlx_core::models::muse_glimmer::model::prefill_sub_boundaries_with_extra;
    use mlx_core::models::muse_glimmer::state_disk::CHECKPOINT_INTERVAL_OVERRIDE;
    use mlx_core::stream::{DeviceType, Stream};

    struct CheckpointIntervalGuard(Option<u32>);
    impl CheckpointIntervalGuard {
        fn set(interval: Option<u32>) -> Self {
            let prev = CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.replace(interval));
            Self(prev)
        }
    }
    impl Drop for CheckpointIntervalGuard {
        fn drop(&mut self) {
            CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.set(self.0));
        }
    }

    #[test]
    fn prefill_sub_boundaries_covers_structural_rolling_and_junction_edges() {
        let _guard = CheckpointIntervalGuard::set(None); // default 4096

        // Non-multiple prompt (6607, bs=16 -> junction=6592, tail=15 < 16) with BP1=2112:
        // tiny post-junction tail `[6592..6607)` is folded into the final sub-slice (captured
        // right after settling) so no separate 15-token 52-layer forward pass runs.
        let bp = [2112u32];
        assert_eq!(
            prefill_sub_boundaries_with_extra(0, 3072, 6607, 16, Some(bp.iter())),
            vec![2112, 3072]
        );
        assert_eq!(
            prefill_sub_boundaries_with_extra(3072, 6144, 6607, 16, Some(bp.iter())),
            vec![4096, 6144]
        );
        assert_eq!(
            prefill_sub_boundaries_with_extra(6144, 6607, 6607, 16, Some(bp.iter())),
            vec![6607]
        );

        // Single whole-prompt Measured slice with BP1=2112 + BP2=5120 hits every non-folded
        // boundary in order and folds the 15-token post-junction tail into the final pass.
        let bps = [2112u32, 5120u32];
        assert_eq!(
            prefill_sub_boundaries_with_extra(0, 6607, 6607, 16, Some(bps.iter())),
            vec![2112, 4096, 5120, 6607]
        );

        // Exact block-size multiple (6608, bs=16 -> junction=6608-16=6592, tail=16 == bs)
        // still splits at 6592 so exact-multiple checkpoints capture `prompt_len - bs`.
        assert_eq!(
            prefill_sub_boundaries_with_extra(6144, 6608, 6608, 16, Some(bp.iter())),
            vec![6592, 6608]
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn measured_prefill_persists_bp1_and_junction_across_restart_and_warmup_reset() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2027) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(24));

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-bp-statedisk-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();

        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        // Non-multiple prompt: len=43, block_size=8 -> junction=40; raw BP1=19 -> floored to 16;
        // rolling checkpoint interval=24 -> rolling checkpoint at 24.
        let prompt: Vec<u32> = (1..=43).map(|t| (t % 60) as u32 + 1).collect();
        let seq = 10u32;
        inner.set_seq_prefix_breakpoints(seq, prompt.len() as u32, &[19]);
        assert_eq!(inner.seq_prefix_breakpoints_for_test(seq), vec![16]);

        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("cold prompt must admit Ready"),
        };
        assert_eq!(prefix.effective_cached_prefix_len(), 0);
        // Cold `reset_sequence` inside `prepare_prefix_sync` must preserve installed breakpoints!
        assert_eq!(inner.seq_prefix_breakpoints_for_test(seq), vec![16]);
        assert_eq!(
            inner.extra_prefill_breaks_for(seq, prompt.len() as u32, 0),
            vec![16, 24, 40]
        );

        // Run a single Measured-style slice `[0..43)` spanning BP1(16), rolling(24), junction(40),
        // and final tail `[40..43)`.
        inner.activate_paged_seq(seq).unwrap();
        let cold_logits = inner
            .run_scheduled_prefill_slice(
                seq,
                &prompt,
                &prefix,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .expect("final sub-slice must produce logits");
        cold_logits.eval();
        let cold_vec = cold_logits.to_float32().unwrap();

        // Compare against un-split flat forward to confirm sub-slicing preserves exact logits.
        let flat_all = inner.forward_fused_flat_for_test(&prompt).unwrap();
        flat_all.eval();
        let vocab = flat_all.shape().unwrap()[2] as usize;
        let flat_vec = flat_all.to_float32().unwrap();
        let flat_last = &flat_vec[flat_vec.len() - vocab..];
        let max_err = cold_vec
            .iter()
            .zip(flat_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 5e-2,
            "sub-sliced Measured prefill diverged from flat forward: max_err={max_err}"
        );

        // Verify BP1(16) is a durable Ordinary head, 24 is a Checkpoint, and folded junction(40)
        // is Ordinary with `is_head = false` (short `< 2048` and already has BP1 below it,
        // avoiding `is_head` write-amplification while still persisting at `>= MINIMUM_TOKENS`).
        assert_eq!(
            inner.state_store_entry_summary_for_test(),
            vec![(16, false, true), (24, true, false), (40, false, false),]
        );

        // Closing the turn clears per-sequence structural breakpoints cleanly.
        inner.scheduled_turn_closed(seq);
        assert!(inner.seq_prefix_breakpoints_for_test(seq).is_empty());

        // Exact block-size multiple edge case: len=40, bs=8 -> junction=32 (NOT 40!).
        let prompt_exact: Vec<u32> = (10..50).map(|t| (t % 55) as u32 + 2).collect();
        let seq_exact = 11u32;
        let prefix_exact = match inner
            .prepare_scheduled_prefix(seq_exact, &prompt_exact, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("cold exact prompt must admit Ready")
            }
        };
        inner.activate_paged_seq(seq_exact).unwrap();
        let exact_logits = inner
            .run_scheduled_prefill_slice(
                seq_exact,
                &prompt_exact,
                &prefix_exact,
                0,
                prompt_exact.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .expect("exact-multiple prompt must still leave trailing block for logits");
        exact_logits.eval();
        let mut exact_plus_one = prompt_exact.clone();
        exact_plus_one.push(5);
        assert_eq!(
            inner.scheduled_prefix_probe(&exact_plus_one, 0),
            32,
            "exact block-multiple prompt must capture junction = len - block_size (32), not len (40)"
        );
        inner.scheduled_turn_closed(seq_exact);

        // Flush durable states to persistent SSD cache and close cleanly.
        assert!(
            inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)),
            "persistent StateDisk must flush all durable head states cleanly"
        );
        drop(inner);

        // Simulate full process restart: brand-new inner with empty RAM pools opens the same tier.
        let mut restarted = seeded_inner(2027).unwrap();
        let adopted = restarted
            .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
            .unwrap();
        assert!(
            adopted >= 3,
            "restart must adopt BP1(16), junction(40), and exact-prompt junction(32) from SSD; got {adopted}"
        );

        // Exercise the warmup `reset=1` hazard: hold_state_tier -> reset_caches(Command) ->
        // release_state_tier must clear `suppress_cold_restore_once` so the first post-load
        // SSD restore is NEVER suppressed!
        let held = restarted
            .hold_state_tier()
            .expect("persistent tier must be holdable for warmup");
        restarted.reset_caches(ResetScope::Command).unwrap();
        assert!(
            restarted
                .paged_adapter()
                .unwrap()
                .suppress_cold_restore_once_for_test(),
            "reset_caches(Command) arms suppress_cold_restore_once"
        );
        restarted.release_state_tier(held);
        assert!(
            !restarted
                .paged_adapter()
                .unwrap()
                .suppress_cold_restore_once_for_test(),
            "release_state_tier must clear suppress_cold_restore_once after warmup reset=1"
        );

        // First post-restart turn #1: prompt sharing only BP1(16) hits BP1 on SSD!
        let mut prompt_bp1 = prompt[..16].to_vec();
        prompt_bp1.extend_from_slice(&[55, 56, 57, 58, 59]);
        assert_eq!(restarted.scheduled_prefix_probe(&prompt_bp1, 0), 16);
        let bp1_prefix = match restarted
            .prepare_scheduled_prefix(20, &prompt_bp1, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("sync restore from SSD after restart must admit Ready")
            }
        };
        assert_eq!(
            bp1_prefix.effective_cached_prefix_len(),
            16,
            "first post-warmup turn must restore BP1(16) from SSD (not suppressed)"
        );
        restarted.scheduled_turn_closed(20);

        // Second post-restart turn #2: full prompt hits junction(40) on SSD and matches Turn 1 logits!
        assert_eq!(restarted.scheduled_prefix_probe(&prompt, 0), 40);
        let junc_prefix = match restarted
            .prepare_scheduled_prefix(21, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("sync restore of junction from SSD must admit Ready")
            }
        };
        assert_eq!(
            junc_prefix.effective_cached_prefix_len(),
            40,
            "prompt matching through junction must restore junction(40) from SSD"
        );
        restarted.activate_paged_seq(21).unwrap();
        let warm_logits = restarted
            .run_scheduled_prefill_slice(
                21,
                &prompt,
                &junc_prefix,
                40,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .expect("suffix prefill [40..43) must produce final logits");
        warm_logits.eval();
        let warm_vec = warm_logits.to_float32().unwrap();
        let restart_err = cold_vec
            .iter()
            .zip(warm_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            restart_err < 5e-2,
            "SSD-restored junction(40) + suffix logits diverged from cold Turn 1: max_err={restart_err}"
        );
        restarted.scheduled_turn_closed(21);
        assert!(restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(restarted);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sub_sliced_prefill_swa_allocation_refusal_does_not_corrupt_kv_offsets() {
        use mlx_core::engine::scheduler::is_paged_allocation_blocked;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2031) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(24));

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-r1-5-swa-refusal-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        // Prompt length=35, bs=8 -> 5 blocks total; BP1 at 16 splits [0..35) into
        // sub-slices [0..16) (2 blocks), [16..24) (1 block), [24..32) (1 block), [32..35) (1 block).
        let prompt: Vec<u32> = (1..=35).map(|t| (t % 55) as u32 + 1).collect();
        let seq = 10u32;
        inner.set_seq_prefix_breakpoints(seq, prompt.len() as u32, &[16]);
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("cold prompt must admit Ready"),
        };

        // Leave ONLY 3 free blocks in Group 1 SWA (enough for sub-slice 0 [0..16) which
        // needs 2 blocks, NOT enough for the full slice [0..35) which needs 5 blocks).
        // Spread across active peer sequences (within max_capacity_tokens=256 per seq)
        // so idle-SWA-owner reclaim cannot evict them.
        let swa_tel = inner.swa_block_telemetry_for_test().unwrap();
        let mut remaining_to_hold = swa_tel.free_blocks.saturating_sub(3);
        assert!(
            remaining_to_hold > 0,
            "test expects SWA pool with > 3 free blocks, got {}",
            swa_tel.free_blocks
        );
        let mut peer_seqs = Vec::new();
        let mut next_peer = 100u32;
        while remaining_to_hold > 0 {
            let take = remaining_to_hold.min(16);
            let peer_tokens = vec![7u32; (take as usize) * 8];
            inner
                .reserve_swa_blocks_for_peer_for_test(next_peer, &peer_tokens)
                .unwrap();
            peer_seqs.push(next_peer);
            next_peer += 1;
            remaining_to_hold -= take;
        }
        assert_eq!(inner.swa_block_telemetry_for_test().unwrap().free_blocks, 3);

        let full_free_before = inner.full_block_telemetry_for_test().unwrap().free_blocks;
        inner.activate_paged_seq(seq).unwrap();
        let Err(err) = inner.run_scheduled_prefill_slice(
            seq,
            &prompt,
            &prefix,
            0,
            prompt.len(),
            Stream::default(DeviceType::Gpu),
            true,
        ) else {
            panic!("sub-sliced prefill must refuse when Group 1 SWA cannot cover full slice");
        };
        assert!(
            is_paged_allocation_blocked(&err.reason),
            "refusal must classify as allocation_blocked, got: {}",
            err.reason
        );
        assert_eq!(
            inner.request_token_counts_for_test(seq),
            (0, 0),
            "failed reservation must leave both Group 0 and Group 1 KV cursors at 0"
        );
        assert_eq!(
            inner.full_block_telemetry_for_test().unwrap().free_blocks,
            full_free_before,
            "failed SWA reservation must release any pre-reserved Group 0 tail blocks"
        );
        assert!(
            inner.state_store_entry_summary_for_test().is_empty(),
            "failed reservation must not execute sub-slice 0 or capture premature checkpoints"
        );

        // Release the active peers, freeing SWA blocks, then retry from start=0!
        for peer_seq in peer_seqs {
            inner.release_scheduled_cache(peer_seq).unwrap();
        }
        inner.activate_paged_seq(seq).unwrap();
        let retry_logits = inner
            .run_scheduled_prefill_slice(
                seq,
                &prompt,
                &prefix,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .expect("retried prefill after SWA release must produce final logits");
        retry_logits.eval();
        let retry_vec = retry_logits.to_float32().unwrap();
        assert_eq!(inner.request_token_counts_for_test(seq), (35, 35));

        let flat_all = inner.forward_fused_flat_for_test(&prompt).unwrap();
        flat_all.eval();
        let vocab = flat_all.shape().unwrap()[2] as usize;
        let flat_vec = flat_all.to_float32().unwrap();
        let flat_last = &flat_vec[flat_vec.len() - vocab..];
        let max_err = retry_vec
            .iter()
            .zip(flat_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 5e-2,
            "retried sub-sliced prefill after SWA refusal diverged from flat forward: max_err={max_err}"
        );

        inner.scheduled_turn_closed(seq);
        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn persistent_state_disk_identity_isolates_query_activation_modes() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::models::muse_glimmer::state_disk::query_precision_tag;
        use mlx_core::transformer::Activations;

        assert_eq!(query_precision_tag(None), "bf16");
        assert_eq!(query_precision_tag(Some(2048)), "int8@2048");

        let Some(mut inner) = seeded_inner(2032) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(64));

        // Bf16 activations must always resolve to None regardless of hardware.
        inner.set_activations_for_test(Activations::Bf16);
        assert_eq!(
            inner.resolved_int8_query_from_for_test(Activations::Bf16),
            None
        );

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-r1-6-qmode-id-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();

        // Persist a prompt prefix under INT8 query mode (`int8@2048`).
        assert_eq!(
            inner
                .attach_persistent_state_disk_with_query_from_for_test(
                    &cache_dir,
                    &model_dir,
                    Some(2048),
                )
                .unwrap(),
            0
        );
        let prompt: Vec<u32> = (1..=35).map(|t| (t % 55) as u32 + 1).collect();
        let seq = 12u32;
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("cold prompt must admit Ready"),
        };
        inner.activate_paged_seq(seq).unwrap();
        inner
            .run_scheduled_prefill_slice(
                seq,
                &prompt,
                &prefix,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap()
            .eval();
        assert_eq!(inner.scheduled_prefix_probe(&prompt, 0), 32);
        inner.scheduled_turn_closed(seq);
        assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner);

        // Restart #1 under `activations: bf16` (`None`) must NOT adopt the `int8@2048` prefix.
        let mut restarted_bf16 = seeded_inner(2032).unwrap();
        let adopted_bf16 = restarted_bf16
            .attach_persistent_state_disk_with_query_from_for_test(&cache_dir, &model_dir, None)
            .unwrap();
        assert_eq!(
            adopted_bf16, 0,
            "bf16 restart must not adopt a prefix computed under int8@2048"
        );
        assert_eq!(restarted_bf16.scheduled_prefix_probe(&prompt, 0), 0);
        let _ = restarted_bf16.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted_bf16);

        // Restart #2 under a different INT8 query threshold (`int8@4096`) must NOT adopt it.
        let mut restarted_other_thresh = seeded_inner(2032).unwrap();
        let adopted_other = restarted_other_thresh
            .attach_persistent_state_disk_with_query_from_for_test(
                &cache_dir,
                &model_dir,
                Some(4096),
            )
            .unwrap();
        assert_eq!(
            adopted_other, 0,
            "different INT8 query threshold must not adopt an int8@2048 prefix"
        );
        let _ = restarted_other_thresh
            .close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted_other_thresh);

        // Restart #3 under the matching `int8@2048` mode MUST adopt the prefix!
        let mut restarted_int8 = seeded_inner(2032).unwrap();
        let adopted_int8 = restarted_int8
            .attach_persistent_state_disk_with_query_from_for_test(
                &cache_dir,
                &model_dir,
                Some(2048),
            )
            .unwrap();
        assert!(
            adopted_int8 >= 1,
            "matching int8@2048 restart must adopt the persisted prefix"
        );
        assert_eq!(restarted_int8.scheduled_prefix_probe(&prompt, 0), 32);
        let _ = restarted_int8.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted_int8);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn persistent_state_disk_identity_isolates_cuda_nvfp4_math_modes() {
        use mlx_core::kernels::hy4::Nvfp4PrefillMode;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::models::muse_glimmer::state_disk::{
            cuda_forward_arith_version_with_nvfp4_mode, cuda_nvfp4_math_mode_tag,
        };

        let arith_auto_fp4 = cuda_forward_arith_version_with_nvfp4_mode(cuda_nvfp4_math_mode_tag(
            12,
            Nvfp4PrefillMode::Auto,
            true,
        ));
        let arith_auto_bf16 = cuda_forward_arith_version_with_nvfp4_mode(cuda_nvfp4_math_mode_tag(
            12,
            Nvfp4PrefillMode::Auto,
            false,
        ));
        let arith_bf16tc = cuda_forward_arith_version_with_nvfp4_mode(cuda_nvfp4_math_mode_tag(
            12,
            Nvfp4PrefillMode::Bf16Tc,
            true,
        ));
        assert_ne!(arith_auto_fp4, arith_auto_bf16);
        assert_ne!(arith_auto_fp4, arith_bf16tc);
        assert_ne!(arith_auto_bf16, arith_bf16tc);

        let Some(mut inner) = seeded_inner(2039) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(64));

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-nvfp4-mode-id-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();

        // Persist a prompt prefix under Blackwell Auto + FP4-act (`v4:nvfp4=auto-fp4act`).
        assert_eq!(
            inner
                .attach_persistent_state_disk_with_arith_for_test(
                    &cache_dir,
                    &model_dir,
                    None,
                    &arith_auto_fp4,
                )
                .unwrap(),
            0
        );
        let prompt: Vec<u32> = (1..=35).map(|t| (t % 55) as u32 + 1).collect();
        let seq = 14u32;
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("cold prompt must admit Ready"),
        };
        inner.activate_paged_seq(seq).unwrap();
        inner
            .run_scheduled_prefill_slice(
                seq,
                &prompt,
                &prefix,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap()
            .eval();
        assert_eq!(inner.scheduled_prefix_probe(&prompt, 0), 32);
        inner.scheduled_turn_closed(seq);
        assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner);

        // Restart #1 under `MLX_HY4_NVFP4_PREFILL_MODE=bf16` (`v4:nvfp4=bf16tc`) must NOT adopt.
        let mut restarted_bf16 = seeded_inner(2039).unwrap();
        let adopted_bf16 = restarted_bf16
            .attach_persistent_state_disk_with_arith_for_test(
                &cache_dir,
                &model_dir,
                None,
                &arith_bf16tc,
            )
            .unwrap();
        assert_eq!(
            adopted_bf16, 0,
            "bf16tc restart must not adopt a prefix computed under auto-fp4act"
        );
        assert_eq!(restarted_bf16.scheduled_prefix_probe(&prompt, 0), 0);
        let _ = restarted_bf16.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted_bf16);

        // Restart #2 under `MLX_HY4_NVFP4_FP4_ACT=0` (`v4:nvfp4=auto-bf16act`) must NOT adopt.
        let mut restarted_no_fp4act = seeded_inner(2039).unwrap();
        let adopted_no_fp4act = restarted_no_fp4act
            .attach_persistent_state_disk_with_arith_for_test(
                &cache_dir,
                &model_dir,
                None,
                &arith_auto_bf16,
            )
            .unwrap();
        assert_eq!(
            adopted_no_fp4act, 0,
            "auto-bf16act restart must not adopt a prefix computed under auto-fp4act"
        );
        assert_eq!(restarted_no_fp4act.scheduled_prefix_probe(&prompt, 0), 0);
        let _ =
            restarted_no_fp4act.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted_no_fp4act);

        // Restart #3 under the matching `v4:nvfp4=auto-fp4act` mode MUST adopt the prefix.
        let mut restarted_same = seeded_inner(2039).unwrap();
        let adopted_same = restarted_same
            .attach_persistent_state_disk_with_arith_for_test(
                &cache_dir,
                &model_dir,
                None,
                &arith_auto_fp4,
            )
            .unwrap();
        assert!(
            adopted_same >= 1,
            "matching auto-fp4act restart must adopt the persisted prefix"
        );
        assert_eq!(restarted_same.scheduled_prefix_probe(&prompt, 0), 32);
        let _ = restarted_same.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted_same);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn waiting_for_ssd_reads_swa_blob_off_model_thread_for_cold_and_hot_chains() {
        use mlx_core::models::muse_glimmer::model::MuseGlimmerInner;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;
        use std::sync::{Arc, Barrier};

        let Some(mut inner) = seeded_inner(2033) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(24));

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-r1-7-async-blob-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        let prompt: Vec<u32> = (1..=43).map(|t| (t % 60) as u32 + 1).collect();
        let seq = 10u32;
        inner.set_seq_prefix_breakpoints(seq, prompt.len() as u32, &[19]);
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("cold prompt must admit Ready"),
        };
        inner.activate_paged_seq(seq).unwrap();
        let cold_logits = inner
            .run_scheduled_prefill_slice(
                seq,
                &prompt,
                &prefix,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap();
        cold_logits.eval();
        let cold_vec = cold_logits.to_float32().unwrap();
        inner.scheduled_turn_closed(seq);
        assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner);

        // Restart fresh: both Global KV chain AND SWA blob are cold on SSD.
        let mut restarted = seeded_inner(2033).unwrap();
        let adopted = restarted
            .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
            .unwrap();
        assert!(adopted >= 2);
        let model_tid = std::thread::current().id();

        // Part A: Cold Global KV chain + disk-only SWA blob read concurrently off-thread.
        let gate_a = Arc::new(Barrier::new(2));
        restarted.set_next_async_blob_read_gate_for_test(Arc::clone(&gate_a));
        let mut restore_a = match restarted
            .prepare_contended_prefix(30, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("contended cold SSD restore must park in WaitingForSsd")
            }
        };
        assert!(
            !MuseGlimmerInner::scheduled_restore_lands(&restore_a),
            "restore must remain parked while off-thread SWA blob read is gated"
        );
        // Polling while the blob worker is gated must return immediately without blocking!
        let mut uploads = RestoreUploadBudget::unlimited();
        assert!(
            restarted
                .poll_scheduled_restore(30, &mut restore_a, &mut uploads, &prompt, &[], false)
                .unwrap()
                .is_none()
        );
        assert!(!MuseGlimmerInner::scheduled_restore_lands(&restore_a));

        // Release the worker barrier and poll until both KV chain and SWA blob land.
        gate_a.wait();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !MuseGlimmerInner::scheduled_restore_lands(&restore_a) {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for off-thread KV + SWA blob restore"
            );
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(30, &mut restore_a, &mut budget, &prompt, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_ne!(
            restarted.last_async_blob_read_thread_id_for_test(),
            Some(model_tid),
            "SWA blob read must execute on the background worker thread, not the model thread"
        );
        let landed_a = restarted
            .land_scheduled_restore(30, &mut restore_a, &prompt, &[], false)
            .unwrap()
            .expect("landed restore must return ScheduledRestoreResult");
        assert_eq!(landed_a.prefix.effective_cached_prefix_len(), 40);
        let counters_a = restarted.state_disk_counters_for_test();
        assert_eq!(
            counters_a.sync_blob_reads, 0,
            "contended WaitingForSsd restore must perform zero synchronous model-thread blob reads"
        );
        assert_eq!(counters_a.async_blob_reads, 1);

        restarted.activate_paged_seq(30).unwrap();
        let warm_logits = restarted
            .run_scheduled_prefill_slice(
                30,
                &prompt,
                &landed_a.prefix,
                40,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap();
        warm_logits.eval();
        let warm_vec = warm_logits.to_float32().unwrap();
        let max_err = cold_vec
            .iter()
            .zip(warm_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 5e-2,
            "off-thread restored SWA blob + suffix logits diverged from cold Turn 1: max_err={max_err}"
        );
        restarted.scheduled_turn_closed(30);

        // Part B: Group 0's 40-token Global KV chain is NOW HOT in RAM, while the anchor
        // remains disk-only. Contended admission MUST STILL park and read the SWA blob off-thread!
        let mut restore_b = match restarted
            .prepare_contended_prefix(31, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("contended hot-chain disk-only blob restore must still read off-thread")
            }
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !MuseGlimmerInner::scheduled_restore_lands(&restore_b) {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for hot-chain off-thread SWA blob restore"
            );
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(31, &mut restore_b, &mut budget, &prompt, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let landed_b = restarted
            .land_scheduled_restore(31, &mut restore_b, &prompt, &[], false)
            .unwrap()
            .expect("hot-chain off-thread blob restore must land cleanly");
        assert_eq!(landed_b.prefix.effective_cached_prefix_len(), 40);
        let counters_b = restarted.state_disk_counters_for_test();
        assert_eq!(counters_b.sync_blob_reads, 0);
        assert_eq!(counters_b.async_blob_reads, 2);
        restarted.scheduled_turn_closed(31);

        // Part C: Dropping a parked restore mid-read cancels cleanly and reclaims `staging`.
        let gate_c = Arc::new(Barrier::new(2));
        restarted.set_next_async_blob_read_gate_for_test(Arc::clone(&gate_c));
        let restore_c = match restarted
            .prepare_contended_prefix(32, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => panic!("expected Waiting for gated blob read"),
        };
        assert!(!restarted.state_disk_staging_free_for_test());
        drop(restore_c);
        gate_c.wait();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !restarted.state_disk_staging_free_for_test() {
            assert!(
                Instant::now() < deadline,
                "staging buffer must be reclaimed after dropping a parked restore"
            );
            let _ = restarted.poll_state_disk_offload_for_test();
            std::thread::sleep(Duration::from_millis(1));
        }

        assert!(restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(restarted);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn async_blob_reader_preserves_uncollected_result_when_second_ticket_starts() {
        use mlx_core::models::muse_glimmer::model::MuseGlimmerInner;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;
        use std::sync::{Arc, Barrier};

        let Some(mut inner) = seeded_inner(2034) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(24));
        let work = std::env::temp_dir().join(format!(
            "mlx-muse-async-blob-two-ticket-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let _ = std::fs::remove_dir_all(&work);
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        // Seed two distinct prompts A and B to persistent StateDisk so both have
        // distinct cold SWA+Global KV anchors after restart.
        let prompt_a: Vec<u32> = (1..=43).map(|t| (t % 60) as u32 + 1).collect();
        let prompt_b: Vec<u32> = (1..=43).map(|t| ((t * 3 + 7) % 60) as u32 + 1).collect();
        let mut cold_vecs = Vec::with_capacity(2);
        for (seq, prompt) in [(10u32, &prompt_a), (11u32, &prompt_b)] {
            inner.set_seq_prefix_breakpoints(seq, prompt.len() as u32, &[19]);
            let prefix = match inner
                .prepare_scheduled_prefix(seq, prompt, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => {
                    panic!("cold prompt seq {seq} must admit Ready")
                }
            };
            inner.activate_paged_seq(seq).unwrap();
            let logits = inner
                .run_scheduled_prefill_slice(
                    seq,
                    prompt,
                    &prefix,
                    0,
                    prompt.len(),
                    Stream::default(DeviceType::Gpu),
                    true,
                )
                .unwrap()
                .unwrap();
            logits.eval();
            cold_vecs.push(logits.to_float32().unwrap());
            inner.scheduled_turn_closed(seq);
        }
        assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner);

        // Restart fresh: both prompts' anchors are disk-only on SSD.
        let mut restarted = seeded_inner(2034).unwrap();
        let adopted = restarted
            .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
            .unwrap();
        assert!(adopted >= 2);

        // Start ticket A gated on `gate_a`, then park ticket B behind staging contention.
        let gate_a = Arc::new(Barrier::new(2));
        restarted.set_next_async_blob_read_gate_for_test(Arc::clone(&gate_a));
        let mut restore_a = match restarted
            .prepare_contended_prefix(30, &prompt_a, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => panic!("ticket A must park in Waiting"),
        };
        let mut restore_b = match restarted
            .prepare_contended_prefix(31, &prompt_b, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => panic!("ticket B must park in Waiting"),
        };
        assert!(!restarted.state_disk_staging_free_for_test());

        // Release read A on the worker, then poll ONLY ticket B (NEVER polling ticket A yet!)
        // so ticket B reclaims staging, starts read B while A's decoded result is still
        // uncollected, and completes + lands ticket B first.
        gate_a.wait();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !MuseGlimmerInner::scheduled_restore_lands(&restore_b) {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for ticket B to start and land before ticket A was polled"
            );
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(31, &mut restore_b, &mut budget, &prompt_b, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            restarted.completed_async_blob_read_count_for_test(),
            1,
            "ticket A's decoded anchor must remain retained after ticket B started and landed"
        );
        let landed_b = restarted
            .land_scheduled_restore(31, &mut restore_b, &prompt_b, &[], false)
            .unwrap()
            .expect("ticket B must land cleanly");
        assert_eq!(landed_b.prefix.effective_cached_prefix_len(), 40);
        restarted.activate_paged_seq(31).unwrap();
        let logits_b = restarted
            .run_scheduled_prefill_slice(
                31,
                &prompt_b,
                &landed_b.prefix,
                40,
                prompt_b.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap();
        logits_b.eval();
        let err_b = cold_vecs[1]
            .iter()
            .zip(logits_b.to_float32().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_b < 5e-2,
            "ticket B restored logits diverged from cold prompt B: max_err={err_b}"
        );
        restarted.scheduled_turn_closed(31);

        // Now poll and land ticket A: its previously completed anchor must NOT have been
        // discarded when ticket B reclaimed staging and started read B!
        let deadline = Instant::now() + Duration::from_secs(10);
        while !MuseGlimmerInner::scheduled_restore_lands(&restore_a) {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for ticket A to collect its retained anchor"
            );
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(30, &mut restore_a, &mut budget, &prompt_a, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let landed_a = restarted
            .land_scheduled_restore(30, &mut restore_a, &prompt_a, &[], false)
            .unwrap()
            .expect("ticket A must land cleanly using its retained anchor");
        assert_eq!(landed_a.prefix.effective_cached_prefix_len(), 40);
        assert_eq!(restarted.completed_async_blob_read_count_for_test(), 0);
        let counters = restarted.state_disk_counters_for_test();
        assert_eq!(
            counters.sync_blob_reads, 0,
            "neither ticket A nor ticket B may fall back to synchronous model-thread blob reads"
        );
        assert_eq!(counters.async_blob_reads, 2);

        restarted.activate_paged_seq(30).unwrap();
        let logits_a = restarted
            .run_scheduled_prefill_slice(
                30,
                &prompt_a,
                &landed_a.prefix,
                40,
                prompt_a.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap();
        logits_a.eval();
        let err_a = cold_vecs[0]
            .iter()
            .zip(logits_a.to_float32().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_a < 5e-2,
            "ticket A restored logits diverged from cold prompt A: max_err={err_a}"
        );
        restarted.scheduled_turn_closed(30);

        // Dropping an uncollected completed ticket must prune its retained anchor on the next poll.
        let restore_c = match restarted
            .prepare_contended_prefix(32, &prompt_a, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => panic!("ticket C must park in Waiting"),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !restarted.state_disk_staging_free_for_test() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for ticket C blob read to finish"
            );
            let _ = restarted.poll_state_disk_offload_for_test();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(restarted.completed_async_blob_read_count_for_test(), 1);
        drop(restore_c);
        let _ = restarted.poll_state_disk_offload_for_test();
        assert_eq!(
            restarted.completed_async_blob_read_count_for_test(),
            0,
            "dropping an uncollected completed ticket must prune its retained decoded anchor"
        );

        assert!(restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(restarted);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn layer_pass_prefill_pauses_interleaves_peer_decode_resumes_and_cleans_up() {
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;
        use mlx_core::engine::scheduler::PreemptionMode;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2040) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(24));

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-layer-pass-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        let prompt: Vec<u32> = (1..=35).map(|t| (t % 55) as u32 + 1).collect();
        let peer_prompt: Vec<u32> = (20..36).map(|t| (t % 55) as u32 + 2).collect();
        let seq_ref = 10u32;
        let seq_peer = 11u32;
        let seq_pass = 12u32;

        assert!(inner.prefill_runs_in_passes(seq_pass));
        assert!(inner.prefill_slice_already_synchronized());

        // 1. Reference unpaused prefill on `seq_ref` (reuse_cache=false so `seq_pass` runs cold).
        let ref_prefix = match inner
            .prepare_scheduled_prefix(seq_ref, &prompt, &[], false, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        inner.activate_paged_seq(seq_ref).unwrap();
        let ref_logits = inner
            .run_scheduled_prefill_slice(
                seq_ref,
                &prompt,
                &ref_prefix,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .expect("reference prefill must return logits");
        ref_logits.eval();
        let ref_vec = ref_logits.to_float32().unwrap();
        inner.release_scheduled_cache(seq_ref).unwrap();

        // 2. Seed an active peer lane `seq_peer` that will run batched decode BETWEEN passes.
        let peer_prefix = match inner
            .prepare_scheduled_prefix(seq_peer, &peer_prompt, &[], false, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        inner.activate_paged_seq(seq_peer).unwrap();
        inner
            .run_scheduled_prefill_slice(
                seq_peer,
                &peer_prompt,
                &peer_prefix,
                0,
                peer_prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap()
            .eval();

        // 3. Drive `seq_pass` with tiny `budget_ms = Some(0.0)` so it pauses mid-layer across
        //    both sub-slices (`[0..24)` rolling checkpoint and `[24..35)` with folded junction 32).
        let pass_prefix = match inner
            .prepare_scheduled_prefix(seq_pass, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        let mut pauses = 0usize;
        let mut progress_seen = Vec::new();
        let mut next_peer_tok = 5u32;
        let pass_logits = loop {
            match inner
                .run_scheduled_prefill_pass(
                    seq_pass,
                    &prompt,
                    &pass_prefix,
                    0,
                    prompt.len(),
                    Stream::default(DeviceType::Gpu),
                    true,
                    Some(0.0),
                )
                .unwrap()
            {
                ScheduledPrefillPass::Paused => {
                    pauses += 1;
                    assert!(inner.has_active_prefill_run_for_test(seq_pass));
                    let done = inner
                        .prefill_rows_done(seq_pass)
                        .expect("paused prefill must report prefill_rows_done");
                    progress_seen.push(done);
                    // Interleave a peer decode step on `seq_peer` while `seq_pass` is paused mid-layer!
                    let peer_logits = inner
                        .run_paged_decode_step_batched(&[(seq_peer, next_peer_tok)])
                        .unwrap();
                    peer_logits.eval();
                    inner
                        .finish_scheduled_decode_batch(&[(seq_peer, next_peer_tok)])
                        .unwrap();
                    next_peer_tok = (next_peer_tok % 50) + 1;
                }
                ScheduledPrefillPass::Done(logits) => {
                    break logits.expect("final pass must return logits");
                }
            }
        };
        pass_logits.eval();
        let pass_vec = pass_logits.to_float32().unwrap();
        assert!(
            pauses >= 2,
            "expected multiple mid-layer pauses with budget_ms=0.0, got {pauses}"
        );
        assert!(
            progress_seen.windows(2).all(|w| w[1] >= w[0])
                && progress_seen.last().copied().unwrap_or(0)
                    > progress_seen.first().copied().unwrap_or(0),
            "prefill_rows_done must advance monotonically while paused: {progress_seen:?}"
        );
        assert!(!inner.has_active_prefill_run_for_test(seq_pass));
        assert_eq!(inner.prefill_rows_done(seq_pass), None);
        assert_eq!(inner.request_token_counts_for_test(seq_pass), (35, 35));
        let max_err = ref_vec
            .iter()
            .zip(pass_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "layer-pass paused/resumed logits diverged from unpaused reference: max_err={max_err}"
        );
        // Verify folded junction 32 was still captured after resuming.
        assert_eq!(inner.scheduled_prefix_probe(&prompt, 0), 32);
        inner.release_scheduled_cache(seq_peer).unwrap();
        inner.release_scheduled_cache(seq_pass).unwrap();

        // 4. Cleanup on `release_scheduled_cache` and `preempt_scheduled_cache` while paused mid-layer.
        for (seq_abort, use_preempt) in [(20u32, false), (21u32, true)] {
            let pfx = match inner
                .prepare_scheduled_prefix(seq_abort, &prompt, &[], false, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            let res = inner
                .run_scheduled_prefill_pass(
                    seq_abort,
                    &prompt,
                    &pfx,
                    0,
                    prompt.len(),
                    Stream::default(DeviceType::Gpu),
                    true,
                    Some(0.0),
                )
                .unwrap();
            assert!(matches!(res, ScheduledPrefillPass::Paused));
            assert!(inner.has_active_prefill_run_for_test(seq_abort));
            if use_preempt {
                inner
                    .preempt_scheduled_cache(seq_abort, 0, PreemptionMode::Recompute)
                    .unwrap();
            } else {
                inner.release_scheduled_cache(seq_abort).unwrap();
            }
            assert!(!inner.has_active_prefill_run_for_test(seq_abort));
            assert_eq!(inner.prefill_rows_done(seq_abort), None);
        }

        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn concurrent_cold_prefix_coalescing_hooks_and_dynamic_break_capture() {
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2041) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(24));

        // Without StateDisk, coalescing stays disabled.
        assert_eq!(inner.prefix_coalesce_min_tokens(), None);
        assert!(!inner.can_lead_prefix_coalesce(10));

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-coalesce-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        assert_eq!(inner.prefix_coalesce_min_tokens(), Some(2048));
        let prompt: Vec<u32> = (1..=43).map(|t| (t % 55) as u32 + 1).collect();
        let seq = 10u32;

        // `reuse_cache == false` disqualifies leader from coalescing.
        let _no_reuse = inner
            .prepare_scheduled_prefix(seq, &prompt, &[], false, 0, 8)
            .unwrap();
        assert!(!inner.can_lead_prefix_coalesce(seq));
        assert!(!inner.register_shared_prefill_break(seq, 32));

        // Enable `reuse_cache == true` and install static BP1 = 16.
        inner.set_seq_prefix_breakpoints(seq, prompt.len() as u32, &[19]);
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert!(inner.can_lead_prefix_coalesce(seq));

        // Reject misaligned / zero breaks; accept block-aligned future shared break 32.
        assert!(!inner.register_shared_prefill_break(seq, 0));
        assert!(!inner.register_shared_prefill_break(seq, 30));
        assert!(inner.register_shared_prefill_break(seq, 32));
        assert_eq!(
            inner.seq_extra_capture_boundaries_for_test(seq),
            (vec![16], vec![32])
        );
        assert_eq!(
            inner.extra_prefill_breaks_for(seq, prompt.len() as u32, 0),
            vec![16, 24, 32, 40]
        );

        // Unregistering shared break 32 preserves static BP1=16; unregistering 16 leaves static BP1 intact.
        inner.unregister_shared_prefill_break(seq, 32);
        inner.unregister_shared_prefill_break(seq, 16);
        assert_eq!(
            inner.seq_extra_capture_boundaries_for_test(seq),
            (vec![16], vec![])
        );

        // Pause mid-pass inside sub-slice `[0..16)`, then dynamically register shared break 32!
        let first_pass = inner
            .run_scheduled_prefill_pass(
                seq,
                &prompt,
                &prefix,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
                Some(0.0),
            )
            .unwrap();
        assert!(matches!(first_pass, ScheduledPrefillPass::Paused));
        // Current unpublished sub-slice end (16) and future break (32) both register cleanly.
        assert!(inner.register_shared_prefill_break(seq, 16));
        assert!(inner.register_shared_prefill_break(seq, 32));

        // Resume to completion (unbounded) and confirm dynamic break 32 was honored as Ordinary+head!
        let done = inner
            .run_scheduled_prefill_pass(
                seq,
                &prompt,
                &prefix,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
                None,
            )
            .unwrap();
        assert!(matches!(done, ScheduledPrefillPass::Done(Some(_))));
        assert_eq!(
            inner.state_store_entry_summary_for_test(),
            vec![
                (16, false, true),  // structural BP1 -> Ordinary + is_head=true
                (24, true, false),  // rolling -> Checkpoint
                (32, false, true),  // dynamic shared coalescing break -> Ordinary + is_head=true
                (40, false, false), // short folded junction -> Ordinary + is_head=false
            ]
        );

        inner.scheduled_turn_closed(seq);
        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn prefix_match_source_and_cold_cache_stats_telemetry() {
        use mlx_core::cold_tier::ColdCacheStatsJs;
        use mlx_core::engine::backend::PagedBackend;
        use mlx_core::models::muse_glimmer::model::MuseGlimmerModel;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

        // Pin exact NAPI surface method signature on `MuseGlimmerModel`.
        let _fn_check: fn(&MuseGlimmerModel) -> ColdCacheStatsJs =
            MuseGlimmerModel::cold_cache_stats;

        let Some(mut inner) = seeded_inner(2042) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(64));

        // Disabled tier reports `enabled == false`.
        assert!(!inner.state_tier_cold_cache_stats_for_test().enabled);

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-telemetry-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );
        assert!(inner.state_tier_cold_cache_stats_for_test().enabled);

        // 1. Cold start -> match_source == "none".
        let prompt: Vec<u32> = (1..=43).map(|t| (t % 55) as u32 + 1).collect();
        let cold_prefix = match inner
            .prepare_scheduled_prefix(10, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert_eq!(cold_prefix.prefix_match_source(), Some("none"));
        let built =
            inner.build_scheduled_prefix(&cold_prefix, 0, prompt.len(), prompt.clone(), true);
        assert_eq!(built.prefix_match_source(), Some("none"));

        inner.activate_paged_seq(10).unwrap();
        inner
            .run_scheduled_prefill_slice(
                10,
                &prompt,
                &cold_prefix,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap()
            .eval();
        // Finalize Turn 1 keeping live blocks registered (matching scheduler turn-end),
        // enabling exact zero-copy live continuation (`"warm_live"`) on Turn 2.
        inner.finalize_paged_turn(true, 0);

        // 2. Live continuation on seq 10 -> match_source == "warm_live".
        let mut extended = prompt.clone();
        extended.extend_from_slice(&[50, 51, 52]);
        let warm_prefix = match inner
            .prepare_scheduled_prefix(10, &extended, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert_eq!(warm_prefix.effective_cached_prefix_len(), 43);
        assert_eq!(warm_prefix.prefix_match_source(), Some("warm_live"));
        assert_eq!(
            inner
                .build_scheduled_prefix(&warm_prefix, 43, 3, extended.clone(), true)
                .prefix_match_source(),
            Some("warm_live")
        );

        // 3. Peer seq 11 hitting RAM StateStore anchor + hot Group 0 chain -> "ram_state".
        let ram_prefix = match inner
            .prepare_scheduled_prefix(11, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert_eq!(ram_prefix.effective_cached_prefix_len(), 40);
        assert_eq!(ram_prefix.prefix_match_source(), Some("ram_state"));

        inner.scheduled_turn_closed(10);
        inner.scheduled_turn_closed(11);
        assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner);

        // 4. Restart fresh: SSD sync restore AND contended async restore both report "ssd_state"
        //    and increment `cold_cache_stats().hits`.
        let mut restarted = seeded_inner(2042).unwrap();
        let adopted = restarted
            .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
            .unwrap();
        assert!(adopted >= 1);

        let ssd_sync = match restarted
            .prepare_scheduled_prefix(20, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert_eq!(ssd_sync.effective_cached_prefix_len(), 40);
        assert_eq!(ssd_sync.prefix_match_source(), Some("ssd_state"));
        let stats = restarted.state_tier_cold_cache_stats_for_test();
        assert!(stats.enabled);
        assert!(stats.hits > 0.0, "expected SSD hits > 0, got {stats:?}");
        assert_eq!(stats.corruptions, 0.0);
        restarted.scheduled_turn_closed(20);

        // Contended disk-only restore lands with "ssd_state".
        let mut restore = match restarted
            .prepare_contended_prefix(21, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => panic!("expected Waiting"),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !mlx_core::models::muse_glimmer::model::MuseGlimmerInner::scheduled_restore_lands(
            &restore,
        ) {
            assert!(Instant::now() < deadline);
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(21, &mut restore, &mut budget, &prompt, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let landed = restarted
            .land_scheduled_restore(21, &mut restore, &prompt, &[], false)
            .unwrap()
            .expect("landed restore");
        assert_eq!(landed.prefix.effective_cached_prefix_len(), 40);
        assert_eq!(landed.prefix.prefix_match_source(), Some("ssd_state"));
        restarted.scheduled_turn_closed(21);

        let _ = restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn dflash2_prefill_skips_dead_taps_and_preserves_checkpoint_windows() {
        use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_dflash2_inner;
        use mlx_core::models::muse_glimmer::model::{
            Dflash2PrefillSlicePlan, compute_dflash2_prefill_slice_plan,
        };
        use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;

        // 1. Pure planner tests on a 20,103-token prompt with W=2048.
        // 1a. `reuse_cache = false`: 0..18055 is dead; only tail [18055..20103) is fused/projected.
        assert_eq!(
            compute_dflash2_prefill_slice_plan(0, 2048, 20_103, 2048, true, false, true, &[]),
            Dflash2PrefillSlicePlan {
                capture_taps: false,
                fuse_from: 2048,
                kv_from: 2048,
                record_draft_window: false,
            }
        );
        assert_eq!(
            compute_dflash2_prefill_slice_plan(
                16_384,
                18_432,
                20_103,
                2048,
                true,
                false,
                true,
                &[]
            ),
            Dflash2PrefillSlicePlan {
                capture_taps: true,
                fuse_from: 18_055,
                kv_from: 18_055,
                record_draft_window: false,
            }
        );

        // 1b. `reuse_cache = true` with 4096 rolling checkpoints + junction 20096:
        //     [0..2048), [4096..6144), [8192..10240), [12288..14336) skip taps completely;
        //     [2048..4096) fuses ONLY for DraftContextWindow while skipping draft KV projection!
        let bounds = [4096usize, 8192, 12_288, 16_384, 20_096];
        assert_eq!(
            compute_dflash2_prefill_slice_plan(0, 2048, 20_103, 2048, true, true, true, &bounds),
            Dflash2PrefillSlicePlan {
                capture_taps: false,
                fuse_from: 2048,
                kv_from: 2048,
                record_draft_window: false,
            }
        );
        assert_eq!(
            compute_dflash2_prefill_slice_plan(2048, 4096, 20_103, 2048, true, true, true, &bounds),
            Dflash2PrefillSlicePlan {
                capture_taps: true,
                fuse_from: 2048,
                kv_from: 4096,
                record_draft_window: true,
            }
        );
        assert_eq!(
            compute_dflash2_prefill_slice_plan(4096, 6144, 20_103, 2048, true, true, true, &bounds),
            Dflash2PrefillSlicePlan {
                capture_taps: false,
                fuse_from: 6144,
                kv_from: 6144,
                record_draft_window: false,
            }
        );
        assert_eq!(
            compute_dflash2_prefill_slice_plan(
                16_384, 18_432, 20_103, 2048, true, true, true, &bounds
            ),
            Dflash2PrefillSlicePlan {
                capture_taps: true,
                fuse_from: 18_048,
                kv_from: 18_055,
                record_draft_window: true,
            }
        );

        // 2. End-to-end GPU test with real DFlash2Model (W=16, bs=8) + persistent StateDisk.
        let Some(mut inner) = seeded_dflash2_inner(2043) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(32));
        let work = std::env::temp_dir().join(format!(
            "mlx-muse-dflash2-record-only-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let draft_dir = work.join("draft");
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 63,
                "selector_rank": 64,
                "selector_top_k": 4,
                "target_layer_ids": [0, 2]
            },
            "head_dim": 64,
            "hidden_size": 256,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 256,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "num_target_layers": 4,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 16,
            "vocab_size": 64
        });
        write_test_checkpoint(&draft_dir, &json).unwrap();
        let (draft, _) = load_muse_dflash2_from_dir(&draft_dir, &inner.config).unwrap();
        inner.attach_dflash2_for_test(draft);
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        let prompt: Vec<u32> = (1..=51).map(|t| (t % 55) as u32 + 1).collect();

        // 2a. `reuse_cache = false`: chunks [0..16), [16..32) skip taps completely; [32..51)
        //     uses `record_only([32..35))` + tail `append([35..51))`.
        let seq_nocache = 30u32;
        let pfx_nc = match inner
            .prepare_scheduled_prefix(seq_nocache, &prompt, &[], false, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert!(inner.begin_scheduled_dflash(seq_nocache, 0).unwrap());
        inner.activate_paged_seq(seq_nocache).unwrap();
        for &(s, e) in &[(0usize, 16usize), (16, 32), (32, prompt.len())] {
            let out = inner
                .run_scheduled_prefill_slice(
                    seq_nocache,
                    &prompt,
                    &pfx_nc,
                    s,
                    e,
                    Stream::default(DeviceType::Gpu),
                    s == 0,
                )
                .unwrap();
            if e == prompt.len() {
                out.expect("final slice logits").eval();
            } else {
                assert!(out.is_none());
            }
        }
        assert_eq!(
            inner.scheduled_dflash_context_len(seq_nocache),
            Some(51),
            "record_only + tail append must preserve exact committed_len == 51"
        );
        assert!(
            inner.draft_window_bounds_for_test(seq_nocache).is_none(),
            "reuse_cache=false must not build a DraftContextWindow"
        );
        inner.release_scheduled_cache(seq_nocache).unwrap();

        // 2b. `reuse_cache = true`: [0..16) skips taps, [16..32) captures rolling checkpoint 32
        //     DraftContextWindow while skipping draft KV via record_only, [32..51) (folded
        //     junction 48!) captures complete DraftContextWindow at 48 AND populates [35..51)
        //     for decode!
        let seq_cache = 31u32;
        let pfx_c = match inner
            .prepare_scheduled_prefix(seq_cache, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert!(inner.begin_scheduled_dflash(seq_cache, 0).unwrap());
        inner.activate_paged_seq(seq_cache).unwrap();
        for &(s, e) in &[(0usize, 16usize), (16, 32), (32, prompt.len())] {
            let out = inner
                .run_scheduled_prefill_slice(
                    seq_cache,
                    &prompt,
                    &pfx_c,
                    s,
                    e,
                    Stream::default(DeviceType::Gpu),
                    s == 0,
                )
                .unwrap();
            if e == prompt.len() {
                out.expect("final slice logits").eval();
            } else {
                assert!(out.is_none());
            }
        }
        assert_eq!(inner.scheduled_dflash_context_len(seq_cache), Some(51));
        assert_eq!(
            inner.draft_window_bounds_for_test(seq_cache),
            Some((35, 51))
        );
        assert_eq!(
            inner.block_boundary_draft_window_bounds_for_test(seq_cache),
            Some((48, 32, 48)),
            "folded junction 48 must snapshot complete [32..48) DraftContextWindow"
        );
        assert_eq!(
            inner.state_store_entry_has_draft_window_for_test(32),
            Some(true),
            "rolling checkpoint 32 must retain full DraftContextWindow"
        );
        assert_eq!(
            inner.state_store_entry_has_draft_window_for_test(48),
            Some(true),
            "folded junction 48 must retain full DraftContextWindow for Turn-2 DFlash2 restore"
        );
        inner.scheduled_turn_closed(seq_cache);

        // Turn-2 prefix hit on a new sequence restores junction 48 + DFlash2 context cleanly!
        let seq_turn2 = 32u32;
        let pfx_t2 = match inner
            .prepare_scheduled_prefix(seq_turn2, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert_eq!(pfx_t2.effective_cached_prefix_len(), 48);
        assert_eq!(pfx_t2.prefix_match_source(), Some("ram_state"));
        assert!(
            inner.begin_scheduled_dflash(seq_turn2, 48).unwrap(),
            "Turn-2 prefix hit must restore DFlash2 context from checkpoint DraftContextWindow"
        );
        assert_eq!(inner.scheduled_dflash_context_len(seq_turn2), Some(48));
        inner.scheduled_turn_closed(seq_turn2);

        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn close_rolling_checkpoint_pruning_drops_redundant_4096_and_preserves_structural_and_shared() {
        use mlx_core::models::muse_glimmer::model::{
            Dflash2PrefillSlicePlan, compute_dflash2_prefill_slice_plan,
            planned_muse_prefill_breaks,
        };

        let _guard = CheckpointIntervalGuard::set(None); // default 4096

        // 4,901-token prompt (bs=16, chunk=2048): junction=4896, rolling=4096, gap=800 < 2048 ->
        // drop redundant 4096 so cold prefill does ONE 85 MiB sync capture instead of TWO!
        assert_eq!(planned_muse_prefill_breaks(4901, 0, 16, 2048), vec![4896]);
        assert_eq!(
            prefill_sub_boundaries_with_extra(0, 4901, 4901, 16, None::<std::slice::Iter<'_, u32>>,),
            vec![4901]
        );
        // Skipping 4096 also lets DFlash2 skip dead `draft.fc` rows `[2048..2848)`.
        assert_eq!(
            compute_dflash2_prefill_slice_plan(2048, 4096, 4901, 2048, true, true, true, &[4896]),
            Dflash2PrefillSlicePlan {
                capture_taps: true,
                fuse_from: 2848,
                kv_from: 2853,
                record_draft_window: true,
            }
        );

        // 6,607-token prompt: junction=6592, rolling=4096, gap=2496 >= 2048 -> keep 4096.
        assert_eq!(
            planned_muse_prefill_breaks(6607, 0, 16, 2048),
            vec![4096, 6592]
        );

        // 9,000-token prompt: junction=8992, rolling=[4096, 8192], 8992-8192=800 < 2048 ->
        // keep 4096, drop only the redundant trailing 8192.
        assert_eq!(
            planned_muse_prefill_breaks(9000, 0, 16, 2048),
            vec![4096, 8992]
        );

        // Structural or dynamic shared-coalescing break at 4096 is ALWAYS preserved!
        let extra_4096 = [4096u32];
        assert_eq!(
            prefill_sub_boundaries_with_extra(0, 4901, 4901, 16, Some(extra_4096.iter())),
            vec![4096, 4901]
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn close_rolling_checkpoint_pruning_skips_capture_at_runtime_but_keeps_shared_break() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2052) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(24));
        inner.set_prefill_chunk_size_for_test(16);

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-close-cp-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        // Prompt len=35, bs=8 -> junction=32; rolling=24, chunk=16, min_gap=min(16, 12)=12;
        // 32 - 24 = 8 < 12 -> rolling checkpoint 24 must be dropped even when chunk ends at 24!
        let prompt: Vec<u32> = (1..=35).map(|t| (t % 55) as u32 + 1).collect();
        let seq = 10u32;
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert_eq!(inner.extra_prefill_breaks_for(seq, 35, 0), vec![32]);

        inner.activate_paged_seq(seq).unwrap();
        // Run chunk [0..24) (landing right on dropped rolling boundary 24) then [24..35).
        assert!(
            inner
                .run_scheduled_prefill_slice(
                    seq,
                    &prompt,
                    &prefix,
                    0,
                    24,
                    Stream::default(DeviceType::Gpu),
                    true,
                )
                .unwrap()
                .is_none()
        );
        assert!(
            inner.state_store_entry_summary_for_test().is_empty(),
            "dropped rolling boundary 24 must not capture even when a chunk ends at 24"
        );
        inner
            .run_scheduled_prefill_slice(
                seq,
                &prompt,
                &prefix,
                24,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                false,
            )
            .unwrap()
            .expect("final slice must return logits")
            .eval();
        assert_eq!(
            inner.state_store_entry_summary_for_test(),
            vec![(32, false, false)],
            "only junction 32 should be captured when 24 is within min_gap"
        );
        inner.scheduled_turn_closed(seq);

        // Installing a dynamic shared-coalescing break at 24 on a new sequence MUST preserve it!
        let prompt2: Vec<u32> = (10..45).map(|t| (t % 55) as u32 + 1).collect();
        let seq2 = 11u32;
        let prefix2 = match inner
            .prepare_scheduled_prefix(seq2, &prompt2, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert!(inner.register_shared_prefill_break(seq2, 24));
        assert_eq!(inner.extra_prefill_breaks_for(seq2, 35, 0), vec![24, 32]);
        inner.activate_paged_seq(seq2).unwrap();
        inner
            .run_scheduled_prefill_slice(
                seq2,
                &prompt2,
                &prefix2,
                0,
                prompt2.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .expect("final slice must return logits")
            .eval();
        assert!(
            inner
                .state_store_entry_summary_for_test()
                .contains(&(24, false, true)),
            "shared break at 24 must still be captured as Ordinary head"
        );
        inner.scheduled_turn_closed(seq2);

        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn layer_last_prefill_kv_only_and_last_row_trim_match_full_forward_and_decode() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2050) else {
            return;
        };
        let prompt: Vec<u32> = (1..=35).map(|t| (t % 55) as u32 + 1).collect();

        // Reference full-sequence flat forward over prompt + 2 decode tokens.
        let dec_tok0 = 7u32;
        let dec_tok1 = 19u32;
        let mut extended = prompt.clone();
        extended.push(dec_tok0);
        extended.push(dec_tok1);
        let flat_all = inner.forward_fused_flat_for_test(&extended).unwrap();
        flat_all.eval();
        let flat_shape = flat_all.shape().unwrap();
        let vocab = flat_shape[2] as usize;
        let flat_vec = flat_all.to_float32().unwrap();
        let flat_prompt_last = &flat_vec[(prompt.len() - 1) * vocab..prompt.len() * vocab];
        let flat_dec0 = &flat_vec[prompt.len() * vocab..(prompt.len() + 1) * vocab];
        let flat_dec1 = &flat_vec[(prompt.len() + 1) * vocab..(prompt.len() + 2) * vocab];

        // 1. Multi-chunk `run_paged_prefill_slice_opt`:
        //    - chunks [0..12) and [12..24) run Layer 3 KV-only (skipping Q/Attn/O-proj/FFN)
        //    - final chunk [24..35) runs Layer 3 KV for all 11 rows + Q/Attn/O-proj/FFN for 1 row!
        let seq1 = 60u32;
        inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .reset_scheduled_request(seq1)
            .unwrap();
        assert!(
            inner
                .run_paged_prefill_slice_opt_for_test(seq1, &prompt[0..12], 0, false)
                .unwrap()
                .is_none()
        );
        assert!(
            inner
                .run_paged_prefill_slice_opt_for_test(seq1, &prompt[12..24], 12, false)
                .unwrap()
                .is_none()
        );
        let final_logits = inner
            .run_paged_prefill_slice_opt_for_test(seq1, &prompt[24..35], 24, true)
            .unwrap()
            .expect("final chunk must return logits");
        final_logits.eval();
        let paged_vec = final_logits.to_float32().unwrap();
        let max_err_prefill = paged_vec
            .iter()
            .zip(flat_prompt_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_prefill < 5e-2,
            "Layer-last KV-only + last-row-trimmed prefill diverged from flat forward: max_err={max_err_prefill}"
        );

        // Verify Layer 3 KV cache was completely populated across all 35 prompt tokens by
        // decoding 2 tokens and checking parity against the full flat forward!
        for (step_idx, (tok, expected)) in [(dec_tok0, flat_dec0), (dec_tok1, flat_dec1)]
            .into_iter()
            .enumerate()
        {
            let step_logits = inner.paged_decode_step_for_test(seq1, tok).unwrap();
            step_logits.eval();
            let got = step_logits.to_float32().unwrap();
            let err = got
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err < 5e-2,
                "post-trim decode step {step_idx} diverged from flat forward (Layer-last KV mismatch): max_err={err}"
            );
        }
        inner.release_scheduled_cache(seq1).unwrap();

        // 2. Multi-chunk scheduled prefill (`run_scheduled_prefill_slice`) with StateDisk +
        //    async Chunk 0 submit + folded junction 32.
        let work = std::env::temp_dir().join(format!(
            "mlx-muse-layer-last-sched-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );
        let seq2 = 61u32;
        let prefix2 = match inner
            .prepare_scheduled_prefix(seq2, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        inner.activate_paged_seq(seq2).unwrap();
        // Chunk 0 [0..16): <= sliding_window (16), takes async no-drain path + Layer 3 KV-only!
        assert!(
            inner
                .run_scheduled_prefill_slice(
                    seq2,
                    &prompt,
                    &prefix2,
                    0,
                    16,
                    Stream::default(DeviceType::Gpu),
                    true,
                )
                .unwrap()
                .is_none()
        );
        // Chunk 1 [16..35): final chunk with folded junction 32 + Layer 3 last-row trim!
        let sched_logits = inner
            .run_scheduled_prefill_slice(
                seq2,
                &prompt,
                &prefix2,
                16,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                false,
            )
            .unwrap()
            .expect("scheduled final chunk must return logits");
        sched_logits.eval();
        let sched_vec = sched_logits.to_float32().unwrap();
        let sched_err = sched_vec
            .iter()
            .zip(flat_prompt_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            sched_err < 5e-2,
            "scheduled async Chunk 0 + Layer-last trimmed prefill diverged: max_err={sched_err}"
        );
        let sched_dec0 = inner.paged_decode_step_for_test(seq2, dec_tok0).unwrap();
        sched_dec0.eval();
        let sched_dec0_err = sched_dec0
            .to_float32()
            .unwrap()
            .iter()
            .zip(flat_dec0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            sched_dec0_err < 5e-2,
            "scheduled post-trim decode step 0 diverged: max_err={sched_dec0_err}"
        );
        inner.scheduled_turn_closed(seq2);

        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn folded_output_multiplier_matches_unfolded_prefill_decode_and_preserves_norm_dtype() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut unfolded) = seeded_inner(2051) else {
            return;
        };
        let mut folded = seeded_inner(2051).unwrap();

        // With default output_multiplier == 1.0, folding is a no-op.
        assert!(!folded.fold_output_multiplier_for_test().unwrap());
        assert!(!folded.output_multiplier_folded_for_test());

        let mult = 0.196_116_13f32;
        unfolded.set_output_multiplier_for_test(mult);
        folded.set_output_multiplier_for_test(mult);

        let orig_dtype = folded.final_norm_weight_dtype_for_test().unwrap();
        assert!(folded.fold_output_multiplier_for_test().unwrap());
        assert!(folded.output_multiplier_folded_for_test());
        assert_eq!(
            folded.final_norm_weight_dtype_for_test().unwrap(),
            orig_dtype,
            "folding output_multiplier must preserve final_norm.weight dtype for fused norm kernels"
        );

        let prompt: Vec<u32> = (1..=12).collect();
        let seq = 70u32;
        for model in [&mut unfolded, &mut folded] {
            model
                .paged
                .as_mut()
                .unwrap()
                .coordinator
                .reset_scheduled_request(seq)
                .unwrap();
        }
        let u_prefill = unfolded
            .run_paged_prefill_slice_opt_for_test(seq, &prompt, 0, true)
            .unwrap()
            .unwrap();
        let f_prefill = folded
            .run_paged_prefill_slice_opt_for_test(seq, &prompt, 0, true)
            .unwrap()
            .unwrap();
        u_prefill.eval();
        f_prefill.eval();
        let u_vec = u_prefill.to_float32().unwrap();
        let f_vec = f_prefill.to_float32().unwrap();
        let prefill_err = u_vec
            .iter()
            .zip(f_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            prefill_err < 5e-2,
            "folded output_multiplier prefill logits diverged from unfolded: max_err={prefill_err}"
        );

        let dec_tok = 9u32;
        let u_dec = unfolded.paged_decode_step_for_test(seq, dec_tok).unwrap();
        let f_dec = folded.paged_decode_step_for_test(seq, dec_tok).unwrap();
        u_dec.eval();
        f_dec.eval();
        let u_dec_vec = u_dec.to_float32().unwrap();
        let f_dec_vec = f_dec.to_float32().unwrap();
        let decode_err = u_dec_vec
            .iter()
            .zip(f_dec_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            decode_err < 5e-2,
            "folded output_multiplier decode logits diverged from unfolded: max_err={decode_err}"
        );

        let next_tok = 11u32;
        let u_greedy = unfolded
            .paged_decode_greedy_for_test(seq, next_tok)
            .unwrap();
        let f_greedy = folded.paged_decode_greedy_for_test(seq, next_tok).unwrap();
        u_greedy.eval();
        f_greedy.eval();
        assert_eq!(
            f_greedy.to_int32().unwrap()[0],
            u_greedy.to_int32().unwrap()[0],
            "folded output_multiplier greedy argmax must match unfolded"
        );
    }

    #[test]
    fn dflash2_target_view_and_loader_enable_project_proposals_only() {
        use mlx_core::array::{DType, MxArray};
        use mlx_core::models::muse_glimmer::dflash2::MuseGlimmerTargetView;
        use mlx_core::models::quantized_linear::LinearProj;
        use mlx_core::models::qwen3_5::dflash2::DFlash2TargetView;
        use mlx_core::nn::{Embedding, Linear};

        let embed = Embedding::new(64, 16).unwrap();
        let tied_view = MuseGlimmerTargetView {
            embed_tokens: &embed,
            lm_head: None,
        };
        assert!(tied_view.project_proposals_only());

        let w = MxArray::zeros(&[64, 16], Some(DType::BFloat16)).unwrap();
        let std_head = LinearProj::Standard(Linear::from_weights(&w, None).unwrap());
        let untied_view = MuseGlimmerTargetView {
            embed_tokens: &embed,
            lm_head: Some(&std_head),
        };
        assert!(untied_view.project_proposals_only());

        #[cfg(target_os = "macos")]
        {
            use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
            use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_dflash2_inner;
            use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;

            let Some(inner) = seeded_dflash2_inner(2053) else {
                return;
            };
            let work = std::env::temp_dir().join(format!(
                "mlx-muse-proj-prop-only-{}-{}",
                std::process::id(),
                uuid::Uuid::new_v4()
            ));
            let draft_dir = work.join("draft");
            let json = serde_json::json!({
                "architectures": ["DFlash2DraftModel"],
                "dflash_config": {
                    "block_size": 8,
                    "conv_group_size": 16,
                    "conv_kernel_size": 2,
                    "mask_token_id": 63,
                    "selector_rank": 64,
                    "selector_top_k": 4,
                    "target_layer_ids": [0, 2]
                },
                "head_dim": 64,
                "hidden_size": 256,
                "intermediate_size": 256,
                "is_causal": false,
                "layer_types": ["sliding_attention"],
                "max_position_embeddings": 256,
                "num_attention_heads": 4,
                "num_hidden_layers": 1,
                "num_key_value_heads": 1,
                "num_target_layers": 4,
                "rms_norm_eps": 1e-5,
                "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                "sliding_window": 16,
                "vocab_size": 64
            });
            write_test_checkpoint(&draft_dir, &json).unwrap();
            let (draft, _) = load_muse_dflash2_from_dir(&draft_dir, &inner.config).unwrap();
            assert!(
                draft.project_proposals_only(),
                "Muse-Glimmer DFlash2 loader must opt compiled traced graphs into project_proposals_only"
            );
            let _ = std::fs::remove_dir_all(&work);
        }
    }
}
