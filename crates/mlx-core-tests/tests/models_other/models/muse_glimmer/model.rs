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

        // Non-multiple prompt (6607, bs=16 -> junction=6592, tail=15 < 16) with far BP1=1024
        // (4096 - 1024 = 3072 >= 2048): rolling checkpoint 4096 is kept, and the tiny
        // post-junction tail `[6592..6607)` is folded into the final sub-slice (captured
        // right after settling) so no separate 15-token 52-layer forward pass runs.
        let bp_far = [1024u32];
        assert_eq!(
            prefill_sub_boundaries_with_extra(0, 3072, 6607, 16, Some(bp_far.iter())),
            vec![1024, 3072]
        );
        assert_eq!(
            prefill_sub_boundaries_with_extra(3072, 6144, 6607, 16, Some(bp_far.iter())),
            vec![4096, 6144]
        );
        assert_eq!(
            prefill_sub_boundaries_with_extra(6144, 6607, 6607, 16, Some(bp_far.iter())),
            vec![6607]
        );

        // Close structural breakpoints (BP1=2112 -> 4096-2112=1984 < 2048, BP2=5120 ->
        // 5120-4096=1024 < 2048) suppress the redundant rolling 4096 checkpoint while
        // preserving every structural breakpoint and folding the 15-token post-junction tail.
        let bp_close = [2112u32];
        assert_eq!(
            prefill_sub_boundaries_with_extra(3072, 6144, 6607, 16, Some(bp_close.iter())),
            vec![6144]
        );
        let bps = [2112u32, 5120u32];
        assert_eq!(
            prefill_sub_boundaries_with_extra(0, 6607, 6607, 16, Some(bps.iter())),
            vec![2112, 5120, 6607]
        );

        // Exact block-size multiple (6608, bs=16 -> junction=6608-16=6592, tail=16 == bs)
        // still splits at 6592 so exact-multiple checkpoints capture `prompt_len - bs`.
        assert_eq!(
            prefill_sub_boundaries_with_extra(6144, 6608, 6608, 16, Some(bp_close.iter())),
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
        // Set chunk_size = 8 (1 block) so min_gap = min(8, 12) = 8 keeps rolling CP 24
        // alongside BP1=16 (24 - 16 = 8 >= 8) to exercise all three capture classes together.
        inner.set_prefill_chunk_size_for_test(8);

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
    fn late_prefill_barrier_failure_drains_or_quarantines_async_kv_blocks_and_recovers() {
        use std::collections::HashSet;

        use mlx_core::disk_tier::state_disk::Tick;
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;
        use mlx_core::engine::scheduler::PreemptionMode;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::models::muse_glimmer::model::{
            MuseGlimmerInner, force_prefill_prev_barrier_eval_for_test,
        };

        let Some(mut inner) = seeded_inner(2054) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(64));

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-late-barrier-quarantine-{}-{}",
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

        let gpu_stream = Stream::default(DeviceType::Gpu);
        let prompt: Vec<u32> = (1..=48).map(|t| (t % 55) as u32 + 1).collect();

        // --- Sub-case A: peer pending lazy pool write survival across
        //     `restore_pending_pool_writes_all`, plus deterministic late
        //     `muse_prefill_pass_prev_barrier` failure with healthy drain ---
        {
            // Compute bit-exact reference Full & SWA KV bytes for a peer
            // sequence decoding `[41, 42]` and `[41, 42, 43]`.
            let (ref_full_41_42, ref_swa_41_42, ref_full_41_42_43, ref_swa_41_42_43) = {
                let peer_ref = 99u32;
                let peer_prompt = vec![41u32, 42, 43];
                let _ = inner
                    .prepare_scheduled_prefix(peer_ref, &peer_prompt, &[], false, 0, 8)
                    .unwrap();
                let _ = inner.paged_decode_step_for_test(peer_ref, 41).unwrap();
                let _ = inner.paged_decode_step_for_test(peer_ref, 42).unwrap();
                {
                    let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                    coord.eval_pending_pool_writes_all().unwrap();
                    mlx_core::array::synchronize();
                }
                let (full_41_42, swa_41_42) = {
                    let coord = &inner.paged.as_ref().unwrap().coordinator;
                    let b_full = coord
                        .full_adapter()
                        .block_table_for(peer_ref)
                        .unwrap()
                        .blocks()[0]
                        .block_id;
                    let b_swa = coord
                        .sliding_adapter()
                        .unwrap()
                        .block_table_for(peer_ref)
                        .unwrap()
                        .blocks()[0]
                        .block_id;
                    (
                        coord
                            .full_adapter()
                            .layer_kv_pool()
                            .read_block_all_layers(b_full)
                            .unwrap(),
                        coord
                            .sliding_adapter()
                            .unwrap()
                            .layer_kv_pool()
                            .read_block_all_layers(b_swa)
                            .unwrap(),
                    )
                };
                let _ = inner.paged_decode_step_for_test(peer_ref, 43).unwrap();
                {
                    let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                    coord.eval_pending_pool_writes_all().unwrap();
                    mlx_core::array::synchronize();
                }
                let (full_41_42_43, swa_41_42_43) = {
                    let coord = &inner.paged.as_ref().unwrap().coordinator;
                    let b_full = coord
                        .full_adapter()
                        .block_table_for(peer_ref)
                        .unwrap()
                        .blocks()[0]
                        .block_id;
                    let b_swa = coord
                        .sliding_adapter()
                        .unwrap()
                        .block_table_for(peer_ref)
                        .unwrap()
                        .blocks()[0]
                        .block_id;
                    (
                        coord
                            .full_adapter()
                            .layer_kv_pool()
                            .read_block_all_layers(b_full)
                            .unwrap(),
                        coord
                            .sliding_adapter()
                            .unwrap()
                            .layer_kv_pool()
                            .read_block_all_layers(b_swa)
                            .unwrap(),
                    )
                };
                inner.release_scheduled_cache(peer_ref).unwrap();
                (full_41_42, swa_41_42, full_41_42_43, swa_41_42_43)
            };

            // Initialize live `peer_a` with token `41` evaluated cleanly.
            let peer_a = 100u32;
            let peer_prompt = vec![41u32, 42, 43];
            let _ = inner
                .prepare_scheduled_prefix(peer_a, &peer_prompt, &[], false, 0, 8)
                .unwrap();
            let _ = inner.paged_decode_step_for_test(peer_a, 41).unwrap();
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                coord.eval_pending_pool_writes_all().unwrap();
                mlx_core::array::synchronize();
            }
            let (peer_full_bid, peer_swa_bid, before_full_41, before_swa_41) = {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                let b_full = coord
                    .full_adapter()
                    .block_table_for(peer_a)
                    .unwrap()
                    .blocks()[0]
                    .block_id;
                let b_swa = coord
                    .sliding_adapter()
                    .unwrap()
                    .block_table_for(peer_a)
                    .unwrap()
                    .blocks()[0]
                    .block_id;
                (
                    b_full,
                    b_swa,
                    coord
                        .full_adapter()
                        .layer_kv_pool()
                        .read_block_all_layers(b_full)
                        .unwrap(),
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .layer_kv_pool()
                        .read_block_all_layers(b_swa)
                        .unwrap(),
                )
            };
            assert_ne!(before_full_41, ref_full_41_42);
            assert_ne!(before_swa_41, ref_swa_41_42);

            // A.1: Seed an unsubmitted lazy pool write for `peer_a` (token `42`),
            // then fail `seq_a_pre` at `muse_prefill_pass_barrier` (before GPU
            // submission) so `abort_prefill_run` -> `restore_pending_pool_writes_all`
            // must preserve `peer_a`'s dirty lazy write handles intact (not discard
            // them) and evaluate cleanly to bit-exact peer KV!
            let seq_a_pre = 1010u32;
            let prefix_a_pre = match inner
                .prepare_scheduled_prefix(seq_a_pre, &prompt, &[], false, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            assert!(
                inner
                    .run_scheduled_prefill_slice(
                        seq_a_pre,
                        &prompt,
                        &prefix_a_pre,
                        0,
                        8,
                        gpu_stream,
                        true,
                    )
                    .unwrap()
                    .is_none()
            );
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                coord.eval_pending_pool_writes_all().unwrap();
                mlx_core::array::synchronize();
            }
            assert!(matches!(
                inner
                    .run_scheduled_prefill_pass(
                        seq_a_pre,
                        &prompt,
                        &prefix_a_pre,
                        8,
                        24,
                        gpu_stream,
                        false,
                        Some(0.0),
                    )
                    .unwrap(),
                ScheduledPrefillPass::Paused
            ));

            let _peer_lazy_42 = inner.paged_decode_step_for_test(peer_a, 42).unwrap();
            let (peer_full_pending_len, peer_swa_pending_len) = {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                let full_len = coord
                    .full_adapter()
                    .pending_pool_write_arrays_for_eval()
                    .len();
                let swa_len = coord
                    .sliding_adapter()
                    .unwrap()
                    .pending_pool_write_arrays_for_eval()
                    .len();
                assert!(full_len > 0, "peer_a lazy write must be pending on Full");
                assert!(swa_len > 0, "peer_a lazy write must be pending on SWA");
                (full_len, swa_len)
            };

            let barrier_err = {
                let _fail_submit = mlx_core::array::fail_native_call_at(
                    "muse_prefill_pass_barrier",
                    "simulated pre-submit barrier failure",
                );
                match inner.run_scheduled_prefill_pass(
                    seq_a_pre,
                    &prompt,
                    &prefix_a_pre,
                    8,
                    24,
                    gpu_stream,
                    false,
                    Some(60_000.0),
                ) {
                    Err(e) => e,
                    Ok(_) => panic!("pre-submit barrier fault must surface"),
                }
            };
            assert!(
                barrier_err
                    .reason
                    .contains("simulated pre-submit barrier failure"),
                "unexpected error: {}",
                barrier_err.reason
            );
            assert!(!inner.has_active_prefill_run_for_test(seq_a_pre));
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                assert!(!coord.has_quarantined_blocks_any());
                assert_eq!(
                    coord
                        .full_adapter()
                        .pending_pool_write_arrays_for_eval()
                        .len(),
                    peer_full_pending_len,
                    "restore_pending_pool_writes_all must preserve peer_a's pending Full write handles"
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .pending_pool_write_arrays_for_eval()
                        .len(),
                    peer_swa_pending_len,
                    "restore_pending_pool_writes_all must preserve peer_a's pending SWA write handles"
                );
                coord.eval_pending_pool_writes_all().unwrap();
                mlx_core::array::synchronize();
                assert_eq!(
                    coord
                        .full_adapter()
                        .layer_kv_pool()
                        .read_block_all_layers(peer_full_bid)
                        .unwrap(),
                    ref_full_41_42,
                    "peer_a's restored lazy Full KV write must materialize bit-exact bytes"
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .layer_kv_pool()
                        .read_block_all_layers(peer_swa_bid)
                        .unwrap(),
                    ref_swa_41_42,
                    "peer_a's restored lazy SWA KV write must materialize bit-exact bytes"
                );
            }
            inner.release_scheduled_cache(seq_a_pre).unwrap();

            // A.2: Deterministic late `muse_prefill_pass_prev_barrier` failure
            // after async `finish_muse_prefill_subslice` while `peer_a` also has
            // a pending lazy write (token `43`), with healthy `muse_abort_prefill_run`
            // drain.
            let seq_a = 101u32;
            let prefix_a = match inner
                .prepare_scheduled_prefix(seq_a, &prompt, &[], false, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            assert!(
                inner
                    .run_scheduled_prefill_slice(seq_a, &prompt, &prefix_a, 0, 8, gpu_stream, true)
                    .unwrap()
                    .is_none()
            );
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                coord.eval_pending_pool_writes_all().unwrap();
                mlx_core::array::synchronize();
            }

            // Pause mid-layer on chunk `[8..24)` (`next_layer = 2`), then seed a
            // lazy write for `peer_a` and resume with generous budget + deterministic
            // barrier-eval guard so layer 2 populates `prev_barrier`, layer 3 submits
            // async via `muse_prefill_subslice_async`, and the late
            // `muse_prefill_pass_prev_barrier` deterministically executes and fails
            // while `recorded_in_sub == false`.
            let paused = inner
                .run_scheduled_prefill_pass(
                    seq_a,
                    &prompt,
                    &prefix_a,
                    8,
                    24,
                    gpu_stream,
                    false,
                    Some(0.0),
                )
                .unwrap();
            assert!(matches!(paused, ScheduledPrefillPass::Paused));

            let _peer_lazy_43 = inner.paged_decode_step_for_test(peer_a, 43).unwrap();
            let err = {
                let _force_barrier = force_prefill_prev_barrier_eval_for_test();
                let _fail_barrier = mlx_core::array::fail_native_call_at(
                    "muse_prefill_pass_prev_barrier",
                    "simulated late prev_barrier failure",
                );
                match inner.run_scheduled_prefill_pass(
                    seq_a,
                    &prompt,
                    &prefix_a,
                    8,
                    24,
                    gpu_stream,
                    false,
                    Some(60_000.0),
                ) {
                    Err(e) => e,
                    Ok(_) => panic!("late prev_barrier fault must surface"),
                }
            };
            assert!(
                err.reason.contains("simulated late prev_barrier failure"),
                "unexpected error: {}",
                err.reason
            );
            assert!(!inner.has_active_prefill_run_for_test(seq_a));
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                assert!(!coord.has_quarantined_blocks_any());
                assert!(!coord.full_adapter().is_gpu_sync_faulted_for_test());
                assert!(
                    !coord
                        .sliding_adapter()
                        .unwrap()
                        .is_gpu_sync_faulted_for_test()
                );
                assert!(
                    coord
                        .full_adapter()
                        .pending_pool_write_arrays_for_eval()
                        .is_empty(),
                    "abort_prefill_run must replace seq_a's aborted layer-3 write with drained snapshot on Full"
                );
                assert!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .pending_pool_write_arrays_for_eval()
                        .is_empty(),
                    "abort_prefill_run must leave no stale pending writes on SWA after healthy drain"
                );
                coord.eval_pending_pool_writes_all().unwrap();
                mlx_core::array::synchronize();
                assert_eq!(
                    coord
                        .full_adapter()
                        .layer_kv_pool()
                        .read_block_all_layers(peer_full_bid)
                        .unwrap(),
                    ref_full_41_42_43,
                    "peer_a Full KV must stay bit-exact across seq_a's late-barrier abort"
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .layer_kv_pool()
                        .read_block_all_layers(peer_swa_bid)
                        .unwrap(),
                    ref_swa_41_42_43,
                    "peer_a SWA KV must stay bit-exact across seq_a's late-barrier abort"
                );
            }
            inner.release_scheduled_cache(seq_a).unwrap();
            inner.release_scheduled_cache(peer_a).unwrap();
            {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                assert_eq!(
                    coord.full_adapter().block_telemetry().unwrap().free_blocks,
                    64
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .block_telemetry()
                        .unwrap()
                        .free_blocks,
                    63
                );
            }
        }

        // --- Sub-case B: `muse_prefill_pass_prev_barrier` fails AND rollback drain
        //     `muse_abort_prefill_run` fails -> affected physical blocks from `first_pos`
        //     onward are quarantined, cannot be reused by peers after `release_scheduled_cache`,
        //     and return to free capacity once a healthy recovery fence succeeds ---
        {
            let seq_b = 102u32;
            let prefix_b = match inner
                .prepare_scheduled_prefix(seq_b, &prompt, &[], false, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            assert!(
                inner
                    .run_scheduled_prefill_slice(seq_b, &prompt, &prefix_b, 0, 8, gpu_stream, true)
                    .unwrap()
                    .is_none()
            );
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                coord.eval_pending_pool_writes_all().unwrap();
                mlx_core::array::synchronize();
            }

            let paused = inner
                .run_scheduled_prefill_pass(
                    seq_b,
                    &prompt,
                    &prefix_b,
                    8,
                    24,
                    gpu_stream,
                    false,
                    Some(0.0),
                )
                .unwrap();
            assert!(matches!(paused, ScheduledPrefillPass::Paused));

            let (untouched_full_b0, untouched_swa_b0, touched_full_ids, touched_swa_ids) = {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                let full_blocks = coord
                    .full_adapter()
                    .block_table_for(seq_b)
                    .unwrap()
                    .blocks();
                let swa_blocks = coord
                    .sliding_adapter()
                    .unwrap()
                    .block_table_for(seq_b)
                    .unwrap()
                    .blocks();
                assert_eq!(full_blocks.len(), 3);
                assert_eq!(swa_blocks.len(), 3);
                (
                    full_blocks[0].block_id,
                    swa_blocks[0].block_id,
                    full_blocks[1..3]
                        .iter()
                        .map(|b| b.block_id)
                        .collect::<HashSet<u32>>(),
                    swa_blocks[1..3]
                        .iter()
                        .map(|b| b.block_id)
                        .collect::<HashSet<u32>>(),
                )
            };

            let err = {
                let _force_barrier = force_prefill_prev_barrier_eval_for_test();
                let _fail_both = mlx_core::array::fail_native_calls_at(&[
                    (
                        "muse_prefill_pass_prev_barrier",
                        "simulated late prev_barrier failure",
                    ),
                    ("muse_abort_prefill_run", "simulated abort drain failure"),
                ]);
                match inner.run_scheduled_prefill_pass(
                    seq_b,
                    &prompt,
                    &prefix_b,
                    8,
                    24,
                    gpu_stream,
                    false,
                    Some(60_000.0),
                ) {
                    Err(e) => e,
                    Ok(_) => panic!("late prev_barrier fault must surface"),
                }
            };
            assert!(
                err.reason.contains("simulated late prev_barrier failure"),
                "unexpected error: {}",
                err.reason
            );
            assert!(!inner.has_active_prefill_run_for_test(seq_b));

            {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                let full = coord.full_adapter();
                let swa = coord.sliding_adapter().unwrap();
                assert!(coord.has_quarantined_blocks_any());
                assert_eq!(
                    full.quarantined_block_ids_for_test(),
                    touched_full_ids,
                    "only blocks from first_pos=8 onward must be quarantined on Full"
                );
                assert!(
                    !full
                        .quarantined_block_ids_for_test()
                        .contains(&untouched_full_b0)
                );
                assert_eq!(
                    swa.quarantined_block_ids_for_test(),
                    touched_swa_ids,
                    "only blocks from first_pos=8 onward must be quarantined on SWA"
                );
                assert!(
                    !swa.quarantined_block_ids_for_test()
                        .contains(&untouched_swa_b0)
                );
                assert!(full.is_gpu_sync_faulted_for_test());
                assert!(swa.is_gpu_sync_faulted_for_test());
                assert!(full.pending_pool_write_arrays_for_eval().is_empty());
                assert!(swa.pending_pool_write_arrays_for_eval().is_empty());
            }

            // Releasing the failed request frees untouched block 0 ONLY; the 2
            // quarantined blocks per group stay pinned out of free_blocks.
            inner.release_scheduled_cache(seq_b).unwrap();
            {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                assert_eq!(
                    coord.full_adapter().block_telemetry().unwrap().free_blocks,
                    62,
                    "2 quarantined Full blocks must stay out of free_blocks after release"
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .block_telemetry()
                        .unwrap()
                        .free_blocks,
                    61,
                    "2 quarantined SWA blocks must stay out of free_blocks after release"
                );
            }

            // Exhaust EVERY remaining free physical block across peer sequences
            // and verify NONE can receive any quarantined physical block ID.
            let peer_1 = 103u32;
            let peer_2 = 104u32;
            let peer_3 = 105u32;
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                let toks_32_blocks = vec![7u32; 32 * 8];
                let toks_29_blocks = vec![9u32; 29 * 8];
                let toks_1_block = vec![11u32; 8];
                coord.reset_scheduled_request(peer_1).unwrap();
                coord.record_tokens_all(peer_1, &toks_32_blocks).unwrap();
                coord.reset_scheduled_request(peer_2).unwrap();
                coord.record_tokens_all(peer_2, &toks_29_blocks).unwrap();
                // Full has 1 more usable block than SWA (SWA reserves 1 null block).
                coord.full_adapter_mut().begin_request(peer_3).unwrap();
                coord
                    .full_adapter_mut()
                    .record_tokens_for(peer_3, &toks_1_block)
                    .unwrap();

                assert_eq!(
                    coord.full_adapter().block_telemetry().unwrap().free_blocks,
                    0,
                    "peers must exhaust all 62 non-quarantined Full blocks"
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .block_telemetry()
                        .unwrap()
                        .free_blocks,
                    0,
                    "peers must exhaust all 61 non-quarantined SWA blocks"
                );

                for peer in [peer_1, peer_2, peer_3] {
                    if let Some(table) = coord.full_adapter().block_table_for(peer) {
                        for blk in table.blocks() {
                            assert!(
                                !touched_full_ids.contains(&blk.block_id),
                                "peer {peer} received quarantined Full block {}",
                                blk.block_id
                            );
                        }
                    }
                    if let Some(table) = coord.sliding_adapter().unwrap().block_table_for(peer) {
                        for blk in table.blocks() {
                            assert!(
                                !touched_swa_ids.contains(&blk.block_id),
                                "peer {peer} received quarantined SWA block {}",
                                blk.block_id
                            );
                        }
                    }
                }
                coord
                    .full_adapter_mut()
                    .release_request_for(peer_3)
                    .unwrap();
            }
            inner.release_scheduled_cache(peer_2).unwrap();
            inner.release_scheduled_cache(peer_1).unwrap();

            // Scheduler boundary recovers all quarantined blocks once a checked
            // GPU stream drain succeeds.
            <MuseGlimmerInner as HybridSchedulerBackend>::tick_state_disk(
                &mut inner,
                Tick::Full { command_pages: 0 },
            );
            {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                let full = coord.full_adapter();
                let swa = coord.sliding_adapter().unwrap();
                assert!(!coord.has_quarantined_blocks_any());
                assert!(full.quarantined_block_ids_for_test().is_empty());
                assert!(swa.quarantined_block_ids_for_test().is_empty());
                assert!(!full.is_gpu_sync_faulted_for_test());
                assert!(!swa.is_gpu_sync_faulted_for_test());
                assert_eq!(full.block_telemetry().unwrap().free_blocks, 64);
                assert_eq!(swa.block_telemetry().unwrap().free_blocks, 63);
            }
        }

        // --- Sub-case C: `muse_prefill_pass_subslice_pause` fails after async
        //     `finish_muse_prefill_subslice` + `muse_abort_prefill_run` fails ->
        //     quarantines BOTH recorded block and detached pre-reserved tail blocks ---
        {
            let seq_c = 106u32;
            let prefix_c = match inner
                .prepare_scheduled_prefix(seq_c, &prompt, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            assert!(inner.register_shared_prefill_break(seq_c, 8));

            // Pass 1 pauses at layer 2; Pass 2 pauses at layer 3 (with all 4
            // blocks for `[0..32)` reserved: block 0 recorded, blocks 1..4 tail).
            assert!(matches!(
                inner
                    .run_scheduled_prefill_pass(
                        seq_c,
                        &prompt,
                        &prefix_c,
                        0,
                        32,
                        gpu_stream,
                        true,
                        Some(0.0),
                    )
                    .unwrap(),
                ScheduledPrefillPass::Paused
            ));
            assert!(matches!(
                inner
                    .run_scheduled_prefill_pass(
                        seq_c,
                        &prompt,
                        &prefix_c,
                        0,
                        32,
                        gpu_stream,
                        true,
                        Some(0.0),
                    )
                    .unwrap(),
                ScheduledPrefillPass::Paused
            ));

            let (reserved_full_ids, reserved_swa_ids) = {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                let full_blocks = coord
                    .full_adapter()
                    .block_table_for(seq_c)
                    .unwrap()
                    .blocks();
                let swa_blocks = coord
                    .sliding_adapter()
                    .unwrap()
                    .block_table_for(seq_c)
                    .unwrap()
                    .blocks();
                assert_eq!(full_blocks.len(), 4);
                assert_eq!(swa_blocks.len(), 4);
                (
                    full_blocks
                        .iter()
                        .map(|b| b.block_id)
                        .collect::<HashSet<u32>>(),
                    swa_blocks
                        .iter()
                        .map(|b| b.block_id)
                        .collect::<HashSet<u32>>(),
                )
            };

            // Follower cancels shared break 8 while leader is paused, so
            // finishing `[0..8)` takes the non-capture async sub-slice path and
            // then hits `muse_prefill_pass_subslice_pause` before `[8..32)`.
            inner.unregister_shared_prefill_break(seq_c, 8);
            let err = {
                let _force_barrier = force_prefill_prev_barrier_eval_for_test();
                let _fail_both = mlx_core::array::fail_native_calls_at(&[
                    (
                        "muse_prefill_pass_subslice_pause",
                        "simulated subslice pause failure",
                    ),
                    (
                        "muse_abort_prefill_run",
                        "simulated subslice abort drain failure",
                    ),
                ]);
                match inner.run_scheduled_prefill_pass(
                    seq_c,
                    &prompt,
                    &prefix_c,
                    0,
                    32,
                    gpu_stream,
                    true,
                    Some(0.0),
                ) {
                    Err(e) => e,
                    Ok(_) => panic!("subslice pause fault must surface"),
                }
            };
            assert!(
                err.reason.contains("simulated subslice pause failure"),
                "unexpected error: {}",
                err.reason
            );
            assert!(!inner.has_active_prefill_run_for_test(seq_c));

            {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                let full = coord.full_adapter();
                let swa = coord.sliding_adapter().unwrap();
                assert_eq!(
                    full.quarantined_block_ids_for_test(),
                    reserved_full_ids,
                    "both recorded block 0 and detached tail blocks 1..4 must be quarantined on Full"
                );
                assert_eq!(
                    swa.quarantined_block_ids_for_test(),
                    reserved_swa_ids,
                    "both recorded block 0 and detached tail blocks 1..4 must be quarantined on SWA"
                );
                assert!(full.is_gpu_sync_faulted_for_test());
                assert!(swa.is_gpu_sync_faulted_for_test());
            }

            inner.release_scheduled_cache(seq_c).unwrap();
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                assert_eq!(
                    coord.full_adapter().block_telemetry().unwrap().free_blocks,
                    60
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .block_telemetry()
                        .unwrap()
                        .free_blocks,
                    59
                );
                let recovered = coord.try_recover_quarantined_blocks_all().unwrap();
                assert_eq!(recovered, 8);
                assert!(!coord.has_quarantined_blocks_any());
                assert!(!coord.full_adapter().is_gpu_sync_faulted_for_test());
                assert!(
                    !coord
                        .sliding_adapter()
                        .unwrap()
                        .is_gpu_sync_faulted_for_test()
                );
                assert_eq!(
                    coord.full_adapter().block_telemetry().unwrap().free_blocks,
                    64
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .block_telemetry()
                        .unwrap()
                        .free_blocks,
                    63
                );
            }
        }

        // --- Sub-case D: failed-drain preemption must NOT publish quarantined KV
        //     into StateDisk or the hot prefix cache, and direct adapter block
        //     registration must refuse quarantined physical blocks ---
        {
            let prompt_d: Vec<u32> = (10..58).map(|t| (t % 53) as u32 + 2).collect();
            let salt_d = 777u64;
            let seq_d = 107u32;
            let prefix_d = match inner
                .prepare_scheduled_prefix(seq_d, &prompt_d, &[], true, salt_d, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            assert_eq!(prefix_d.effective_cached_prefix_len(), 0);
            assert!(
                inner
                    .run_scheduled_prefill_slice(
                        seq_d, &prompt_d, &prefix_d, 0, 8, gpu_stream, true
                    )
                    .unwrap()
                    .is_none()
            );
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                coord.eval_pending_pool_writes_all().unwrap();
                mlx_core::array::synchronize();
            }

            // Pause mid-layer on `[8..24)` and anchor `unsettled_async_from = Some(0)`
            // to model unsettled async writes covering block 0 `[0..8)` as well as
            // the in-flight sub-slice `[8..24)`.
            assert!(matches!(
                inner
                    .run_scheduled_prefill_pass(
                        seq_d,
                        &prompt_d,
                        &prefix_d,
                        8,
                        24,
                        gpu_stream,
                        false,
                        Some(0.0),
                    )
                    .unwrap(),
                ScheduledPrefillPass::Paused
            ));
            assert!(inner.set_prefill_run_unsettled_async_from_for_test(seq_d, Some(0)));

            let (full_ids_d, swa_ids_d) = {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                let full_blocks = coord
                    .full_adapter()
                    .block_table_for(seq_d)
                    .unwrap()
                    .blocks();
                let swa_blocks = coord
                    .sliding_adapter()
                    .unwrap()
                    .block_table_for(seq_d)
                    .unwrap()
                    .blocks();
                assert_eq!(full_blocks.len(), 3);
                assert_eq!(swa_blocks.len(), 3);
                (
                    full_blocks
                        .iter()
                        .map(|b| b.block_id)
                        .collect::<HashSet<u32>>(),
                    swa_blocks
                        .iter()
                        .map(|b| b.block_id)
                        .collect::<HashSet<u32>>(),
                )
            };

            {
                let _fail_abort = mlx_core::array::fail_native_call_at(
                    "muse_abort_prefill_run",
                    "simulated preemption abort drain failure",
                );
                <MuseGlimmerInner as HybridSchedulerBackend>::preempt_scheduled_cache(
                    &mut inner,
                    seq_d,
                    salt_d,
                    PreemptionMode::Recompute,
                )
                .unwrap();
            }
            assert!(!inner.has_active_prefill_run_for_test(seq_d));

            // 1. Quarantined blocks stay pinned and are NOT freed on teardown.
            {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                let full = coord.full_adapter();
                let swa = coord.sliding_adapter().unwrap();
                assert!(coord.has_quarantined_blocks_any());
                assert_eq!(full.quarantined_block_ids_for_test(), full_ids_d);
                assert_eq!(swa.quarantined_block_ids_for_test(), swa_ids_d);
                assert_eq!(
                    full.block_telemetry().unwrap().free_blocks,
                    61,
                    "all 3 quarantined Full blocks must remain pinned after preemption"
                );
                assert_eq!(
                    swa.block_telemetry().unwrap().free_blocks,
                    60,
                    "all 3 quarantined SWA blocks must remain pinned after preemption"
                );
            }

            // 2. Neither StateDisk (`state_store`) nor hot prefix cache
            //    (`find_cached_prefix`) published the quarantined boundary.
            {
                let seq_fresh = 108u32;
                let fresh_prefix = match inner
                    .prepare_scheduled_prefix(seq_fresh, &prompt_d, &[], true, salt_d, 8)
                    .unwrap()
                {
                    ScheduledPrefixAdmission::Ready(p) => p,
                    ScheduledPrefixAdmission::Waiting { .. } => {
                        panic!("quarantined preemption must not publish a StateDisk entry")
                    }
                };
                assert_eq!(
                    fresh_prefix.effective_cached_prefix_len(),
                    0,
                    "fresh matching sequence must not hit or restore quarantined boundary"
                );
                inner.release_scheduled_cache(seq_fresh).unwrap();

                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                let full = coord.full_adapter_mut();
                let probe_seq = 1080u32;
                full.begin_request(probe_seq).unwrap();
                let hot_hit = full
                    .find_cached_prefix(&prompt_d[..8], &[], salt_d, false)
                    .unwrap()
                    .cached_token_count;
                assert_eq!(
                    hot_hit, 0,
                    "hot prefix cache must not contain quarantined block 0"
                );
                full.release_request_for(probe_seq).unwrap();
            }

            // 3. After recovery of `seq_d`'s quarantined blocks, free block
            //    capacity returns cleanly with ZERO prefix-cache entries published.
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                let recovered = coord.try_recover_quarantined_blocks_all().unwrap();
                assert_eq!(recovered, 6);
                assert!(!coord.has_quarantined_blocks_any());
                assert!(!coord.full_adapter().is_gpu_sync_faulted_for_test());
                assert!(
                    !coord
                        .sliding_adapter()
                        .unwrap()
                        .is_gpu_sync_faulted_for_test()
                );
                let full_tel = coord.full_adapter().block_telemetry().unwrap();
                assert_eq!(full_tel.free_blocks, 64);
                assert_eq!(full_tel.evictable_blocks, 0);
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .block_telemetry()
                        .unwrap()
                        .free_blocks,
                    63
                );
            }

            // 4. Defense-in-depth: direct `register_full_blocks_for_reuse` and
            //    `register_committed_blocks` on a sequence holding quarantined
            //    blocks refuse to publish any quarantined block into the hot
            //    prefix cache (preserving strictly earlier clean blocks, or
            //    registering 0 cleanly when block 0 itself is quarantined).
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                let full = coord.full_adapter_mut();

                // 4a: block 0 clean, block 1 quarantined -> publish only block 0.
                let seq_q1 = 109u32;
                let salt_q1 = 888u64;
                let tokens_q1: Vec<u32> = (20..36).collect();
                full.begin_request(seq_q1).unwrap();
                full.record_tokens_for(seq_q1, &tokens_q1).unwrap();
                assert_eq!(
                    full.quarantine_blocks_from_token_for(seq_q1, 8, 0).unwrap(),
                    1
                );
                full.activate_request(seq_q1).unwrap();
                assert_eq!(
                    full.register_full_blocks_for_reuse(&[], salt_q1).unwrap(),
                    1,
                    "register_full_blocks_for_reuse must publish only clean block 0 and refuse quarantined block 1"
                );
                full.register_committed_blocks(16, &[vec![], vec![]], salt_q1)
                    .unwrap();

                let probe_q1 = 1090u32;
                full.begin_request(probe_q1).unwrap();
                assert_eq!(
                    full.find_cached_prefix(&tokens_q1, &[], salt_q1, false)
                        .unwrap()
                        .cached_token_count,
                    8,
                    "hot prefix cache must hit only clean block 0, never quarantined block 1"
                );
                full.release_request_for(probe_q1).unwrap();
                full.release_request_for(seq_q1).unwrap();

                // 4b: block 0 itself quarantined -> publish 0 blocks cleanly.
                let seq_q0 = 110u32;
                let salt_q0 = 889u64;
                let tokens_q0: Vec<u32> = (36..44).collect();
                full.begin_request(seq_q0).unwrap();
                full.record_tokens_for(seq_q0, &tokens_q0).unwrap();
                assert_eq!(
                    full.quarantine_blocks_from_token_for(seq_q0, 0, 0).unwrap(),
                    1
                );
                full.activate_request(seq_q0).unwrap();
                assert_eq!(
                    full.register_full_blocks_for_reuse(&[], salt_q0).unwrap(),
                    0,
                    "register_full_blocks_for_reuse must register 0 blocks when block 0 is quarantined"
                );
                full.register_committed_blocks(8, &[vec![]], salt_q0)
                    .unwrap();

                let probe_q0 = 1100u32;
                full.begin_request(probe_q0).unwrap();
                assert_eq!(
                    full.find_cached_prefix(&tokens_q0, &[], salt_q0, false)
                        .unwrap()
                        .cached_token_count,
                    0,
                    "hot prefix cache must hit 0 tokens when block 0 is quarantined"
                );
                full.release_request_for(probe_q0).unwrap();
                full.release_request_for(seq_q0).unwrap();

                let recovered = coord.try_recover_quarantined_blocks_all().unwrap();
                assert_eq!(recovered, 2);
                assert!(!coord.has_quarantined_blocks_any());
                let full_tel = coord.full_adapter().block_telemetry().unwrap();
                assert_eq!(full_tel.evictable_blocks, 1);
                assert_eq!(full_tel.free_blocks + full_tel.evictable_blocks, 64);
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .block_telemetry()
                        .unwrap()
                        .free_blocks,
                    63
                );
            }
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
        // Set chunk_size = 8 so min_gap = min(8, 12) = 8 keeps rolling CP 24 alongside BP1=16.
        inner.set_prefill_chunk_size_for_test(8);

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

    #[test]
    fn planned_muse_prefill_breaks_suppresses_rolling_cps_near_structural_breakpoints() {
        use mlx_core::models::muse_glimmer::model::planned_muse_prefill_breaks_with_structural;

        let _guard = CheckpointIntervalGuard::set(None); // default 4096

        // Structural BP1=2800 (4096 - 2800 = 1296 < 2048) on 6,607-token prompt drops
        // redundant rolling 4096 while keeping junction 6592.
        assert_eq!(
            planned_muse_prefill_breaks_with_structural(6607, 0, 16, 2048, &[2800]),
            vec![6592]
        );

        // Multi-turn 10,500-token prompt with BP1=2800 and BP2=4900:
        // rolling 4096 is within 2048 of both BP1 (1296) and BP2 (804) -> suppressed;
        // rolling 8192 is 3292 past BP2 and 2304 before junction 10496 -> kept!
        assert_eq!(
            planned_muse_prefill_breaks_with_structural(10_500, 0, 16, 2048, &[2800, 4900]),
            vec![8192, 10_496]
        );

        // Structural BP2=4900 alone suppresses rolling 4096 before it (4900 - 4096 = 804 < 2048).
        assert_eq!(
            planned_muse_prefill_breaks_with_structural(10_500, 0, 16, 2048, &[4900]),
            vec![8192, 10_496]
        );

        // Structural BP1=2048 is exactly 2048 tokens before 4096 (>= min_gap) -> keep 4096.
        assert_eq!(
            planned_muse_prefill_breaks_with_structural(6607, 0, 16, 2048, &[2048]),
            vec![4096, 6592]
        );

        // A structural BP placed directly at 4096 is never dropped.
        assert_eq!(
            planned_muse_prefill_breaks_with_structural(6607, 0, 16, 2048, &[4096]),
            vec![4096, 6592]
        );

        #[cfg(target_os = "macos")]
        {
            use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

            let Some(mut inner) = seeded_inner(2054) else {
                return;
            };
            let _cp_guard = CheckpointIntervalGuard::set(Some(24));
            inner.set_prefill_chunk_size_for_test(16);

            let work = std::env::temp_dir().join(format!(
                "mlx-muse-struct-suppress-cp-{}-{}",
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

            // Prompt len=43, bs=8 -> junction=40; rolling=24, chunk=16 -> min_gap=12.
            // Structural BP1=16 is only 8 tokens before rolling 24 (< 12) -> rolling 24
            // must be excluded from `extra_prefill_breaks_for` AND skipped at runtime even
            // when a prefill chunk ends directly on 24!
            let prompt: Vec<u32> = (1..=43).map(|t| (t % 55) as u32 + 1).collect();
            let seq = 12u32;
            inner.set_seq_prefix_breakpoints(seq, prompt.len() as u32, &[16]);
            let prefix = match inner
                .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            assert_eq!(inner.extra_prefill_breaks_for(seq, 43, 0), vec![16, 40]);

            inner.activate_paged_seq(seq).unwrap();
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
            assert_eq!(
                inner.state_store_entry_summary_for_test(),
                vec![(16, false, true)],
                "rolling CP 24 suppressed by structural BP1=16 must not capture even when chunk ends at 24"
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
                vec![(16, false, true), (40, false, false)]
            );
            inner.scheduled_turn_closed(seq);

            let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
            drop(inner);
            let _ = std::fs::remove_dir_all(&work);
        }
    }

    #[test]
    fn contended_metal_window_sizing_and_known_heavy_preserve_double_buffering() {
        use mlx_core::models::muse_glimmer::model::{
            contended_metal_subslice_tokens, contended_metal_window_layers,
            contended_window_known_heavy,
        };

        // 52-layer Muse-Glimmer: keep uniform 4-layer windows (one full [S,S,S,F] cycle)
        // across ALL context lengths — never splitting into uneven [S,S] vs [S,F] 2-layer
        // windows — while tiny 4-layer synthetic test models stay at 1 layer so mid-layer
        // pause checks remain reachable.
        assert_eq!(contended_metal_window_layers(52, 2048, 2048), 4);
        assert_eq!(contended_metal_window_layers(52, 2048, 65_536), 4);
        assert_eq!(contended_metal_window_layers(52, 512, 16_384), 4);
        assert_eq!(contended_metal_window_layers(52, 2048, 98_303), 4);
        assert_eq!(contended_metal_window_layers(52, 2048, 98_304), 4);
        assert_eq!(contended_metal_window_layers(52, 512, 131_072), 4);
        assert_eq!(contended_metal_window_layers(52, 512, 262_144), 4);
        assert_eq!(contended_metal_window_layers(52, 1024, 4096), 4);
        assert_eq!(contended_metal_window_layers(52, 512, 2048), 4);
        assert_eq!(contended_metal_window_layers(8, 2048, 131_072), 4);
        assert_eq!(contended_metal_window_layers(4, 32, 32), 1);

        // Contended Metal sub-slice pacing shrinks rows by context depth so uniform
        // 4-layer [S,S,S,F] windows stay under decode-pacing budgets across mid and
        // deep context (and cross-session 512 -> 1024 upscales stay within 2x).
        assert_eq!(contended_metal_subslice_tokens(0), 2048);
        assert_eq!(contended_metal_subslice_tokens(16_383), 2048);
        assert_eq!(contended_metal_subslice_tokens(16_384), 1024);
        assert_eq!(contended_metal_subslice_tokens(65_536), 1024);
        assert_eq!(contended_metal_subslice_tokens(131_071), 1024);
        assert_eq!(contended_metal_subslice_tokens(131_072), 512);
        assert_eq!(contended_metal_subslice_tokens(262_144), 512);

        // Tightened `qwen4_exp`-aligned Window-0 pause thresholds:
        // At `budget = 120 ms`: `0.75 * budget = 90 ms`, `1.35 * budget = 162 ms`.
        // Sub-80 ms windows double-buffer cleanly; heavier windows pause after Window 0.
        assert!(!contended_window_known_heavy(1.0, Some(70.0), 120.0));
        assert!(!contended_window_known_heavy(1.0, Some(80.0), 120.0));
        assert!(contended_window_known_heavy(1.0, Some(81.0), 120.0));
        assert!(contended_window_known_heavy(1.0, Some(89.0), 120.0));
        assert!(contended_window_known_heavy(1.0, Some(148.0), 120.0));
        assert!(contended_window_known_heavy(1.0, Some(210.0), 120.0));

        // Zero budget or `elapsed >= 0.75 * budget` / `elapsed + w >= 0.75 * budget` pauses.
        assert!(contended_window_known_heavy(0.0, None, 0.0));
        assert!(contended_window_known_heavy(90.0, Some(10.0), 120.0));
        assert!(contended_window_known_heavy(89.0, Some(10.0), 120.0));
        assert!(!contended_window_known_heavy(79.0, Some(10.0), 120.0));

        // Large budget `<= DECODE_GAP_MS` (500 ms) still caps double-buffering at
        // `0.80 * DECODE_GAP_MS` (400 ms); budgets strictly above `DECODE_GAP_MS` do not.
        assert!(contended_window_known_heavy(1.0, Some(200.0), 450.0));
        assert!(!contended_window_known_heavy(1.0, Some(199.0), 450.0));
        assert!(!contended_window_known_heavy(1.0, Some(200.0), 600.0));
    }

    #[test]
    fn contended_final_capture_window_and_subslice_async_rollover_guards() {
        use mlx_core::models::muse_glimmer::model::{
            MusePrefillRun, contended_metal_subslice_tokens, contended_window_known_heavy,
            scaled_contended_window_ms,
        };

        // 1. Final-window synchronous boundary capture guard (`should_pause_before_final_capture_window`):
        //    On 52-layer Muse-Glimmer (4-layer windows), finishing `44..48` (`next_layer == 48`)
        //    must pause BEFORE `48..52 + draft.fc + ~87.3 MiB capture` whenever the sub-slice
        //    will capture synchronously, while a fresh pass starting at `48` (`layers_this_pass == 0`)
        //    must NOT pause so strict forward progress is preserved.
        assert!(MusePrefillRun::should_pause_before_final_capture_window(
            48, 4, 52, 4, true
        ));
        assert!(MusePrefillRun::should_pause_before_final_capture_window(
            48, 4, 52, 8, true
        ));
        assert!(!MusePrefillRun::should_pause_before_final_capture_window(
            48, 4, 52, 0, true
        ));
        assert!(!MusePrefillRun::should_pause_before_final_capture_window(
            48, 4, 52, 4, false
        ));
        assert!(!MusePrefillRun::should_pause_before_final_capture_window(
            44, 4, 52, 4, true
        ));
        assert!(!MusePrefillRun::should_pause_before_final_capture_window(
            52, 4, 52, 4, true
        ));
        assert!(!MusePrefillRun::should_pause_before_final_capture_window(
            48, 0, 52, 4, true
        ));

        // 4-layer synthetic test model (`window_layers == 1`):
        assert!(!MusePrefillRun::should_pause_before_final_capture_window(
            2, 1, 4, 1, true
        ));
        assert!(MusePrefillRun::should_pause_before_final_capture_window(
            3, 1, 4, 1, true
        ));
        assert!(!MusePrefillRun::should_pause_before_final_capture_window(
            3, 1, 4, 0, true
        ));

        // 2. Inter-subslice pause guard (`should_pause_between_subslices`):
        //    a) Aligned with `contended_window_known_heavy` (`1.35 * budget` and
        //       `0.80 * DECODE_GAP_MS` caps on Metal).
        assert!(!MusePrefillRun::should_pause_between_subslices(
            false,
            1.0,
            Some(80.0),
            120.0,
            false,
            1024
        ));
        assert!(MusePrefillRun::should_pause_between_subslices(
            false,
            1.0,
            Some(81.0),
            120.0,
            false,
            1024
        ));
        assert!(!MusePrefillRun::should_pause_between_subslices(
            false,
            1.0,
            Some(199.0),
            450.0,
            false,
            1024
        ));
        assert!(MusePrefillRun::should_pause_between_subslices(
            false,
            1.0,
            Some(200.0),
            450.0,
            false,
            1024
        ));
        assert!(!MusePrefillRun::should_pause_between_subslices(
            false,
            1.0,
            Some(200.0),
            600.0,
            false,
            1024
        ));

        //    b) Async rollover guard: an unsettled async tail with no valid estimate
        //       must NEVER roll straight into a `>= 1024`-row sub-slice.
        assert!(MusePrefillRun::should_pause_between_subslices(
            false, 1.0, None, 120.0, true, 1024
        ));
        assert!(MusePrefillRun::should_pause_between_subslices(
            false, 1.0, None, 120.0, true, 2048
        ));
        assert!(MusePrefillRun::should_pause_between_subslices(
            false,
            1.0,
            Some(f64::NAN),
            120.0,
            true,
            1024
        ));
        assert!(MusePrefillRun::should_pause_between_subslices(
            false,
            1.0,
            Some(0.0),
            120.0,
            true,
            1024
        ));
        assert!(!MusePrefillRun::should_pause_between_subslices(
            false, 1.0, None, 120.0, true, 1023
        ));
        assert!(!MusePrefillRun::should_pause_between_subslices(
            false, 1.0, None, 120.0, true, 512
        ));
        assert!(!MusePrefillRun::should_pause_between_subslices(
            false, 1.0, None, 120.0, false, 2048
        ));
        assert!(!MusePrefillRun::should_pause_between_subslices(
            false,
            1.0,
            Some(50.0),
            120.0,
            true,
            2048
        ));

        //    c) CUDA keeps its `elapsed_ms >= 0.75 * budget_ms` check.
        assert!(!MusePrefillRun::should_pause_between_subslices(
            true,
            89.0,
            Some(200.0),
            120.0,
            true,
            2048
        ));
        assert!(MusePrefillRun::should_pause_between_subslices(
            true, 90.0, None, 120.0, false, 16
        ));

        // 3. Cross-session scaling check: dropping the 1024-row Metal threshold to 16K
        //    keeps deep-context `512` (`>= 128K`) -> mid-context `1024` (`[16K, 128K)`)
        //    within the 2x upscale bound in `scaled_contended_window_ms`.
        let deep_rows = contended_metal_subslice_tokens(131_072);
        let mid_rows = contended_metal_subslice_tokens(16_384);
        assert_eq!((deep_rows, mid_rows), (512, 1024));
        let scaled = scaled_contended_window_ms(Some(85.0), deep_rows, 4, mid_rows, 4);
        assert_eq!(scaled, Some(170.0));
        assert!(contended_window_known_heavy(1.0, scaled, 120.0));

        // 4. Live Metal end-to-end verification of `pause_before_final_capture`:
        //    Even with a generous 60s budget, a capturing sub-slice (structural boundary
        //    or folded junction) pauses BEFORE the final layer (`next_layer == 3` on the
        //    4-layer fixture) both when `prev_barrier` is open and when resuming directly
        //    into the penultimate layer, then makes strict forward progress on resume;
        //    non-capturing sub-slices finish in one pass without pausing.
        #[cfg(target_os = "macos")]
        if mlx_core::accelerator::supports_async_overlap() {
            use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;
            use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

            let Some(mut inner) = seeded_inner(2056) else {
                return;
            };
            let _cp_guard = CheckpointIntervalGuard::set(Some(4096));
            inner.set_prefill_chunk_size_for_test(64);

            let work = std::env::temp_dir().join(format!(
                "mlx-muse-final-capture-guard-{}-{}",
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
            let gpu_stream = Stream::default(DeviceType::Gpu);

            // 4a. Structural capture at 32 with open `prev_barrier` (fresh pass on `[0..32)`):
            //     must pause at `next_layer == 3` before synchronous boundary capture.
            let prompt_a: Vec<u32> = (1..=72).map(|t| (t % 55) as u32 + 1).collect();
            let seq_a = 60u32;
            inner.set_seq_prefix_breakpoints(seq_a, prompt_a.len() as u32, &[32]);
            let prefix_a = match inner
                .prepare_scheduled_prefix(seq_a, &prompt_a, &[], true, 1001, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            assert_eq!(prefix_a.effective_cached_prefix_len(), 0);
            inner.activate_paged_seq(seq_a).unwrap();
            let pass_a1 = inner
                .run_scheduled_prefill_pass(
                    seq_a,
                    &prompt_a,
                    &prefix_a,
                    0,
                    32,
                    gpu_stream,
                    true,
                    Some(60_000.0),
                )
                .unwrap();
            assert!(
                matches!(pass_a1, ScheduledPrefillPass::Paused),
                "capturing sub-slice must pause before final layer even with large budget"
            );
            let (s_a, e_a, nl_a, _, _, _) = inner.prefill_run_progress_for_test(seq_a).unwrap();
            assert_eq!((s_a, e_a, nl_a), (0, 32, 3));
            assert!(
                inner.state_store_entry_summary_for_test().is_empty(),
                "boundary 32 must not be captured before final-layer pass runs"
            );
            let pass_a2 = inner
                .run_scheduled_prefill_pass(
                    seq_a,
                    &prompt_a,
                    &prefix_a,
                    0,
                    32,
                    gpu_stream,
                    true,
                    Some(60_000.0),
                )
                .unwrap();
            assert!(matches!(pass_a2, ScheduledPrefillPass::Done(None)));
            assert_eq!(
                inner.state_store_entry_summary_for_test(),
                vec![(32, false, true)]
            );
            inner.scheduled_turn_closed(seq_a);
            inner.release_scheduled_cache(seq_a).unwrap();

            // 4b. Structural capture at 32 resuming directly at layer 2 (`prev_barrier == None`):
            //     layer 2 still pauses at `next_layer == 3`, then pass 3 finishes and captures.
            let prompt_b: Vec<u32> = (10..82).map(|t| (t % 55) as u32 + 1).collect();
            let seq_b = 61u32;
            inner.set_seq_prefix_breakpoints(seq_b, prompt_b.len() as u32, &[32]);
            let prefix_b = match inner
                .prepare_scheduled_prefix(seq_b, &prompt_b, &[], true, 1002, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            assert_eq!(prefix_b.effective_cached_prefix_len(), 0);
            inner.activate_paged_seq(seq_b).unwrap();
            assert!(matches!(
                inner
                    .run_scheduled_prefill_pass(
                        seq_b,
                        &prompt_b,
                        &prefix_b,
                        0,
                        32,
                        gpu_stream,
                        true,
                        Some(0.0),
                    )
                    .unwrap(),
                ScheduledPrefillPass::Paused
            ));
            let (_, _, nl_b1, _, _, _) = inner.prefill_run_progress_for_test(seq_b).unwrap();
            assert_eq!(nl_b1, 2);
            let pass_b2 = inner
                .run_scheduled_prefill_pass(
                    seq_b,
                    &prompt_b,
                    &prefix_b,
                    0,
                    32,
                    gpu_stream,
                    true,
                    Some(60_000.0),
                )
                .unwrap();
            assert!(
                matches!(pass_b2, ScheduledPrefillPass::Paused),
                "penultimate window without prev_barrier must still pause before final capture layer"
            );
            let (_, _, nl_b2, _, _, _) = inner.prefill_run_progress_for_test(seq_b).unwrap();
            assert_eq!(nl_b2, 3);
            let pass_b3 = inner
                .run_scheduled_prefill_pass(
                    seq_b,
                    &prompt_b,
                    &prefix_b,
                    0,
                    32,
                    gpu_stream,
                    true,
                    Some(60_000.0),
                )
                .unwrap();
            assert!(matches!(pass_b3, ScheduledPrefillPass::Done(None)));
            inner.scheduled_turn_closed(seq_b);
            inner.release_scheduled_cache(seq_b).unwrap();

            // 4c. Folded-junction final sub-slice (`len = 35`, `bs = 8` -> `folded_junction = Some(32)`):
            //     must pause at `next_layer == 3`, then resume to `Done(Some(logits))` and capture 32.
            let prompt_c: Vec<u32> = (20..55).map(|t| (t % 55) as u32 + 1).collect();
            let seq_c = 62u32;
            let prefix_c = match inner
                .prepare_scheduled_prefix(seq_c, &prompt_c, &[], true, 1003, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            assert_eq!(prefix_c.effective_cached_prefix_len(), 0);
            inner.activate_paged_seq(seq_c).unwrap();
            let pass_c1 = inner
                .run_scheduled_prefill_pass(
                    seq_c,
                    &prompt_c,
                    &prefix_c,
                    0,
                    prompt_c.len(),
                    gpu_stream,
                    true,
                    Some(60_000.0),
                )
                .unwrap();
            assert!(
                matches!(pass_c1, ScheduledPrefillPass::Paused),
                "folded-junction sub-slice must pause before final layer"
            );
            let (s_c, e_c, nl_c, _, _, _) = inner.prefill_run_progress_for_test(seq_c).unwrap();
            assert_eq!((s_c, e_c, nl_c), (0, 35, 3));
            let pass_c2 = inner
                .run_scheduled_prefill_pass(
                    seq_c,
                    &prompt_c,
                    &prefix_c,
                    0,
                    prompt_c.len(),
                    gpu_stream,
                    true,
                    Some(60_000.0),
                )
                .unwrap();
            let logits_c = match pass_c2 {
                ScheduledPrefillPass::Done(Some(logits)) => logits,
                ScheduledPrefillPass::Done(None) => {
                    panic!("expected Done(Some(logits)), got Done(None)")
                }
                ScheduledPrefillPass::Paused => {
                    panic!("expected Done(Some(logits)), got Paused")
                }
            };
            logits_c.eval();
            assert_eq!(inner.scheduled_prefix_probe(&prompt_c, 1003), 32);
            inner.scheduled_turn_closed(seq_c);
            inner.release_scheduled_cache(seq_c).unwrap();

            // 4d. Non-capturing sub-slice (`reuse_cache = false`) must NOT pause at layer 3.
            let prompt_d: Vec<u32> = (30..102).map(|t| (t % 55) as u32 + 1).collect();
            let seq_d = 63u32;
            let prefix_d = match inner
                .prepare_scheduled_prefix(seq_d, &prompt_d, &[], false, 1004, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            inner.activate_paged_seq(seq_d).unwrap();
            let pass_d = inner
                .run_scheduled_prefill_pass(
                    seq_d,
                    &prompt_d,
                    &prefix_d,
                    0,
                    32,
                    gpu_stream,
                    true,
                    Some(60_000.0),
                )
                .unwrap();
            assert!(
                matches!(pass_d, ScheduledPrefillPass::Done(None)),
                "non-capturing sub-slice must finish in one pass without pausing before final layer"
            );
            inner.scheduled_turn_closed(seq_d);
            inner.release_scheduled_cache(seq_d).unwrap();

            let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
            drop(inner);
            let _ = std::fs::remove_dir_all(&work);
        }
    }

    #[test]
    fn contended_window_ms_carries_across_subslice_pause_resume_and_scales_tails() {
        use mlx_core::models::muse_glimmer::model::{
            contended_window_known_heavy, scaled_contended_window_ms,
        };

        // 1. Identical heavy full chunks (e.g. extreme deep-context chunk 15 -> chunk 16,
        //    both 2048 rows, 2 layers): timing carries forward verbatim so Window 0
        //    immediately knows it is heavy and does not double-queue Window 1.
        let carried_heavy = scaled_contended_window_ms(Some(210.0), 2048, 2, 2048, 2);
        assert_eq!(carried_heavy, Some(210.0));
        assert!(contended_window_known_heavy(1.0, carried_heavy, 120.0));

        // 2. Heavy full chunk -> tiny tail (2048 -> 16 rows): scales down cleanly so
        //    the tiny tail never falsely trips `known_heavy`.
        let scaled_tail_2l = scaled_contended_window_ms(Some(210.0), 2048, 2, 16, 2).unwrap();
        assert!((scaled_tail_2l - (210.0 * 16.0 / 2048.0)).abs() < 1e-9);
        assert!(!contended_window_known_heavy(
            1.0,
            Some(scaled_tail_2l),
            120.0
        ));
        let scaled_tail_4l = scaled_contended_window_ms(Some(210.0), 2048, 2, 16, 4).unwrap();
        assert!((scaled_tail_4l - (210.0 * 32.0 / 2048.0)).abs() < 1e-9);
        assert!(!contended_window_known_heavy(
            1.0,
            Some(scaled_tail_4l),
            120.0
        ));

        // 3. Tiny sub-slice -> full chunk (e.g. 16 or 128 or 256 -> 2048 rows):
        //    never extrapolates fixed overhead upward to poison a full chunk.
        assert_eq!(scaled_contended_window_ms(Some(25.0), 16, 4, 2048, 2), None);
        assert_eq!(
            scaled_contended_window_ms(Some(35.0), 128, 4, 2048, 2),
            None
        );
        assert_eq!(
            scaled_contended_window_ms(Some(50.0), 256, 2, 2048, 2),
            None
        );

        // 4. Comparable upscale (`prev_rows >= 256` and `next_rows <= 2 * prev_rows`):
        //    scales proportionally across both row count and layer window size.
        assert_eq!(
            scaled_contended_window_ms(Some(80.0), 1024, 2, 2048, 2),
            Some(160.0)
        );
        assert_eq!(
            scaled_contended_window_ms(Some(70.0), 1024, 4, 2048, 2),
            Some(70.0)
        );

        // 5. Missing / invalid / zero geometry returns None.
        assert_eq!(scaled_contended_window_ms(None, 2048, 2, 2048, 2), None);
        assert_eq!(
            scaled_contended_window_ms(Some(f64::NAN), 2048, 2, 2048, 2),
            None
        );
        assert_eq!(
            scaled_contended_window_ms(Some(0.0), 2048, 2, 2048, 2),
            None
        );
        assert_eq!(scaled_contended_window_ms(Some(140.0), 0, 2, 2048, 2), None);
        assert_eq!(
            scaled_contended_window_ms(Some(140.0), 2048, 0, 2048, 2),
            None
        );

        // 6. Live Metal pause/resume integration test:
        //    Pausing between sub-slices `[0..32)` and `[32..64)` must carry the
        //    heavy window timing into `[32..64)` so Window 0 pauses at layer 2
        //    instead of running through to completion, while a tiny tail `[32..40)`
        //    scales down and completes without a false single-window stall.
        #[cfg(target_os = "macos")]
        if mlx_core::accelerator::supports_async_overlap() {
            use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;
            use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

            let Some(mut inner) = seeded_inner(2055) else {
                return;
            };
            let _cp_guard = CheckpointIntervalGuard::set(Some(4096));
            inner.set_prefill_chunk_size_for_test(64);

            let work = std::env::temp_dir().join(format!(
                "mlx-muse-carry-window-ms-{}-{}",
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

            let gpu_stream = Stream::default(DeviceType::Gpu);

            // 6a. Identical sub-slices `[0..32)` -> `[32..64)` (inside a 72-token prompt
            //     so `junction = 64` does not split `[32..64)`): heavy timing carries forward!
            let prompt_full: Vec<u32> = (1..=72).map(|t| (t % 55) as u32 + 1).collect();
            let seq_a = 40u32;
            inner.set_seq_prefix_breakpoints(seq_a, prompt_full.len() as u32, &[32]);
            let prefix_a = match inner
                .prepare_scheduled_prefix(seq_a, &prompt_full, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            inner.activate_paged_seq(seq_a).unwrap();

            // Drive `[0..32)` with `budget_ms = Some(0.0)` until it finishes sub-slice 0
            // and pauses cleanly between sub-slices (`sub_start == 32, next_layer == 0`).
            for _ in 0..8 {
                let step = inner
                    .run_scheduled_prefill_pass(
                        seq_a,
                        &prompt_full,
                        &prefix_a,
                        0,
                        64,
                        gpu_stream,
                        true,
                        Some(0.0),
                    )
                    .unwrap();
                assert!(matches!(step, ScheduledPrefillPass::Paused));
                let (sub_start, sub_end, next_layer, last_ms, last_rows, last_layers) = inner
                    .prefill_run_progress_for_test(seq_a)
                    .expect("paused prefill run");
                if sub_start == 32 && next_layer == 0 {
                    assert_eq!(sub_end, 32);
                    assert!(last_ms.is_some());
                    assert_eq!(last_rows, 32);
                    assert_eq!(last_layers, 1);
                    break;
                }
            }
            let (sub_start, _, next_layer, _, _, _) =
                inner.prefill_run_progress_for_test(seq_a).unwrap();
            assert_eq!((sub_start, next_layer), (32, 0));

            // Inject heavy per-window timing (210 ms for 32 rows, 1 layer) and resume
            // with `budget_ms = Some(120.0)`: must pause right after Window 0 (`next_layer == 2`)
            // rather than wiping `last_window_ms` and double-queuing Window 1!
            assert!(inner.set_prefill_run_last_window_for_test(seq_a, Some(210.0), 32, 1));
            let resumed = inner
                .run_scheduled_prefill_pass(
                    seq_a,
                    &prompt_full,
                    &prefix_a,
                    0,
                    64,
                    gpu_stream,
                    true,
                    Some(120.0),
                )
                .unwrap();
            assert!(
                matches!(resumed, ScheduledPrefillPass::Paused),
                "carried heavy last_window_ms must trigger Window-0 pause on next sub-slice"
            );
            let (sub_start_after, sub_end_after, next_layer_after, _, _, _) =
                inner.prefill_run_progress_for_test(seq_a).unwrap();
            assert_eq!(
                (sub_start_after, sub_end_after, next_layer_after),
                (32, 64, 2),
                "must pause immediately at Window 0 (layer 2 of 4) without double-queuing Window 1"
            );
            inner.scheduled_turn_closed(seq_a);

            // 6b. Heavy sub-slice `[0..32)` followed by tiny tail `[32..40)` (8 rows):
            //     210 ms * (8 / 32) = 52.5 ms -> NOT heavy, so tiny tail completes cleanly!
            let prompt_tail: Vec<u32> = (10..50).map(|t| (t % 55) as u32 + 1).collect();
            let seq_b = 41u32;
            inner.set_seq_prefix_breakpoints(seq_b, prompt_tail.len() as u32, &[32]);
            let prefix_b = match inner
                .prepare_scheduled_prefix(seq_b, &prompt_tail, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            inner.activate_paged_seq(seq_b).unwrap();
            for _ in 0..8 {
                let step = inner
                    .run_scheduled_prefill_pass(
                        seq_b,
                        &prompt_tail,
                        &prefix_b,
                        0,
                        prompt_tail.len(),
                        gpu_stream,
                        true,
                        Some(0.0),
                    )
                    .unwrap();
                assert!(matches!(step, ScheduledPrefillPass::Paused));
                let (sub_start, _, next_layer, _, _, _) =
                    inner.prefill_run_progress_for_test(seq_b).unwrap();
                if sub_start == 32 && next_layer == 0 {
                    break;
                }
            }
            assert!(inner.set_prefill_run_last_window_for_test(seq_b, Some(210.0), 32, 1));
            let resumed_tail = inner
                .run_scheduled_prefill_pass(
                    seq_b,
                    &prompt_tail,
                    &prefix_b,
                    0,
                    prompt_tail.len(),
                    gpu_stream,
                    true,
                    Some(120.0),
                )
                .unwrap();
            assert!(
                matches!(resumed_tail, ScheduledPrefillPass::Done(Some(_))),
                "tiny 8-row tail must scale down 210 ms estimate to 52.5 ms and complete without false single-window pause"
            );
            inner.scheduled_turn_closed(seq_b);

            let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
            drop(inner);
            let _ = std::fs::remove_dir_all(&work);
        }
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
    fn dynamic_shared_break_mid_subslice_rejects_incomplete_dflash2_window() {
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;
        use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_dflash2_inner;
        use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;

        let Some(mut inner) = seeded_dflash2_inner(2056) else {
            return;
        };
        // `seeded_dflash2_inner` uses `bs = 8`; attach DFlash2 with `sliding_window = 16`.
        // Set `checkpoint_interval = 32` and `chunk_size = 16` -> `min_gap = min(16, 16) = 16`.
        let _cp_guard = CheckpointIntervalGuard::set(Some(32));
        inner.set_prefill_chunk_size_for_test(16);

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-shared-break-dflash2-win-{}-{}",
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

        let gpu_stream = Stream::default(DeviceType::Gpu);

        // 1. Prompt len=67 (`junction=64`) with structural break at 40:
        //    `40 - 32 = 8 < min_gap (16)` -> rolling checkpoint 32 is suppressed!
        //    Sub-slice `[16..32)` starts with frozen `dflash2_plan.fuse_from = 40 - 16 = 24`,
        //    skipping taps for `[16..24)`.
        let prompt: Vec<u32> = (1..=67).map(|t| (t % 55) as u32 + 1).collect();
        let seq = 50u32;
        inner.set_seq_prefix_breakpoints(seq, prompt.len() as u32, &[40]);
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert_eq!(inner.extra_prefill_breaks_for(seq, 67, 0), vec![40, 64]);
        inner.activate_paged_seq(seq).unwrap();

        // Finish chunk 0 `[0..16)` (no taps needed since `40 - 16 = 24 >= 16`).
        assert!(
            inner
                .run_scheduled_prefill_slice(seq, &prompt, &prefix, 0, 16, gpu_stream, true)
                .unwrap()
                .is_none()
        );

        // Start chunk 1 `[16..32)` and pause mid-flight (`budget_ms = Some(0.0)`).
        let paused = inner
            .run_scheduled_prefill_pass(seq, &prompt, &prefix, 16, 32, gpu_stream, true, Some(0.0))
            .unwrap();
        assert!(matches!(paused, ScheduledPrefillPass::Paused));

        // While `[16..32)` is paused mid-flight with frozen `fuse_from = 24`:
        // - Registering `32` (`needed_begin = 16 < 24`) MUST be rejected so we never publish
        //   a drafterless StateStore entry at 32 that downgrades followers to AR decode.
        assert!(
            !inner.register_shared_prefill_break(seq, 32),
            "dynamic shared break at suppressed rolling CP 32 must be rejected when in-flight sub-slice skipped [16..24)"
        );
        // - Registering `40` (`needed_begin = 24 == fuse_from`) and `48` (`needed_begin = 32`,
        //   entirely in future sub-slices) MUST succeed and publish complete DFlash2 windows!
        assert!(inner.register_shared_prefill_break(seq, 40));
        assert!(inner.register_shared_prefill_break(seq, 48));

        // Complete `[16..32)` and the rest of the prompt `[32..67)`.
        assert!(matches!(
            inner
                .run_scheduled_prefill_pass(seq, &prompt, &prefix, 16, 32, gpu_stream, true, None)
                .unwrap(),
            ScheduledPrefillPass::Done(None)
        ));
        assert!(matches!(
            inner
                .run_scheduled_prefill_pass(
                    seq,
                    &prompt,
                    &prefix,
                    32,
                    prompt.len(),
                    gpu_stream,
                    true,
                    None
                )
                .unwrap(),
            ScheduledPrefillPass::Done(Some(_))
        ));

        assert_eq!(
            inner.state_store_entry_has_draft_window_for_test(32),
            None,
            "suppressed CP 32 must never be published without a complete DFlash2 window"
        );
        assert_eq!(
            inner.state_store_entry_has_draft_window_for_test(40),
            Some(true),
            "structural break 40 must publish with a complete DFlash2 restore window"
        );
        assert_eq!(
            inner.state_store_entry_has_draft_window_for_test(48),
            Some(true),
            "future shared break 48 must publish with a complete DFlash2 restore window"
        );
        inner.scheduled_turn_closed(seq);

        // 2. Completed-prefix skipped-rows check:
        //    After `[0..16)` completes with `capture_taps = false` (no boundary <= 32),
        //    registering `24` (`needed_begin = 8 < completed_end 16`) must be rejected,
        //    while `32` (`needed_begin = 16 >= 16`) succeeds and publishes a complete window.
        let _cp_guard_far = CheckpointIntervalGuard::set(Some(48));
        let prompt2: Vec<u32> = (10..77).map(|t| (t % 55) as u32 + 1).collect();
        let seq2 = 51u32;
        let prefix2 = match inner
            .prepare_scheduled_prefix(seq2, &prompt2, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        inner.activate_paged_seq(seq2).unwrap();
        assert!(
            inner
                .run_scheduled_prefill_slice(seq2, &prompt2, &prefix2, 0, 16, gpu_stream, true)
                .unwrap()
                .is_none()
        );
        assert!(
            !inner.register_shared_prefill_break(seq2, 24),
            "shared break 24 needing skipped completed rows [8..16) must be rejected"
        );
        assert!(
            inner.register_shared_prefill_break(seq2, 32),
            "shared break 32 needing only unstarted rows [16..32) must be accepted"
        );
        assert!(matches!(
            inner
                .run_scheduled_prefill_pass(
                    seq2,
                    &prompt2,
                    &prefix2,
                    16,
                    prompt2.len(),
                    gpu_stream,
                    true,
                    None
                )
                .unwrap(),
            ScheduledPrefillPass::Done(Some(_))
        ));
        assert_eq!(inner.state_store_entry_has_draft_window_for_test(24), None);
        assert_eq!(
            inner.state_store_entry_has_draft_window_for_test(32),
            Some(true),
            "shared break 32 must publish with a complete DFlash2 restore window"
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

    #[cfg(target_os = "macos")]
    #[test]
    fn wave1a_scheduler_pacing_throttle_async_cold_restore_and_ram_trim_invariants() {
        use mlx_core::disk_tier::state_disk::Tick;
        use mlx_core::models::muse_glimmer::model::MuseGlimmerInner;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2061) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(64));

        // 1. Contended prefill pacing + multi-lane decode share scaling.
        assert_eq!(inner.measured_prefill_pass_ms(), 120);
        assert_eq!(inner.measured_decode_share_per_extra_lane(), 0.25);

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-wave1a-invariants-{}-{}",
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

        // 2. Prompt junction stays RAM-hot (`enqueue_write_behind: false`, `is_head: false`)
        //    while explicit structural BP1 enqueues into WriteBehind as `is_head: true`.
        let prompt: Vec<u32> = (1..=43).map(|t| (t % 55) as u32 + 1).collect();
        let seq_a = 10u32;
        inner.set_seq_prefix_breakpoints(seq_a, prompt.len() as u32, &[16]);
        let prefix_a = match inner
            .prepare_scheduled_prefix(seq_a, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        inner.activate_paged_seq(seq_a).unwrap();
        inner
            .run_scheduled_prefill_slice(
                seq_a,
                &prompt,
                &prefix_a,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap()
            .eval();
        assert_eq!(
            inner.state_store_entry_summary_for_test(),
            vec![(16, false, true), (40, false, false)]
        );
        assert_eq!(
            inner.write_behind_waiting_for_test(),
            1,
            "only explicit BP1 (not short-lived prompt junction) should enqueue into WriteBehind mid-turn"
        );

        // 3. `urgent_full` throttle: active turn with `command_pages > 0` MUST NOT bypass
        //    `ACTIVE_FULL_TICK_INTERVAL` when Group 0 has ample takeable blocks, MUST fire
        //    when `command_pages` exceeds Group 0 takeable blocks, and `scheduled_turn_closed`
        //    MUST NOT stall surviving active peers.
        let seq_b = 11u32;
        inner.set_active_scheduled_seqs(&[seq_a, seq_b]);
        let stamp_active = Instant::now();
        inner.set_last_active_disk_tick_for_test(Some(stamp_active));

        let takeable = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .takeable_blocks();
        assert!(
            takeable > 4,
            "expected ample takeable blocks, got {takeable}"
        );
        <MuseGlimmerInner as HybridSchedulerBackend>::tick_state_disk(
            &mut inner,
            Tick::Full { command_pages: 2 },
        );
        assert_eq!(
            inner.last_active_disk_tick_for_test(),
            Some(stamp_active),
            "command_pages <= takeable_blocks must stay throttled to Tick::Poll during active turns"
        );

        // Closing seq_a while seq_b stays active must NOT run an unthrottled Tick::Full.
        inner.scheduled_turn_closed(seq_a);
        assert_eq!(
            inner.last_active_disk_tick_for_test(),
            Some(stamp_active),
            "scheduled_turn_closed with surviving active peer must not force synchronous Tick::Full"
        );

        // When `command_pages > takeable_blocks`, `urgent_full` MUST fire immediately for OOM safety.
        <MuseGlimmerInner as HybridSchedulerBackend>::tick_state_disk(
            &mut inner,
            Tick::Full {
                command_pages: u64::from(takeable) + 1,
            },
        );
        assert!(
            inner.last_active_disk_tick_for_test() > Some(stamp_active),
            "command_pages > takeable_blocks must trigger urgent_full immediately"
        );

        // Closing the final active sequence (`seq_b`) runs Tick::Full immediately when idle
        // even within `ACTIVE_FULL_TICK_INTERVAL`.
        let stamp_before_last_close = Instant::now() - Duration::from_millis(50);
        inner.set_last_active_disk_tick_for_test(Some(stamp_before_last_close));
        inner.scheduled_turn_closed(seq_b);
        assert!(
            inner.last_active_disk_tick_for_test() > Some(stamp_before_last_close),
            "closing the final active turn must run Tick::Full immediately"
        );

        // 4. `will_park_async_cold_restore`: false for RAM+hot-chain hit, true after restart
        //    for both cold KV chain AND hot-chain disk-only SWA blob!
        assert!(
            !inner.will_park_async_cold_restore(20, &prompt, true, 0),
            "RAM + hot-chain hit must not report async cold restore"
        );
        assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner);

        let mut restarted = seeded_inner(2061).unwrap();
        let adopted = restarted
            .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
            .unwrap();
        assert!(
            adopted >= 2,
            "clean shutdown flush_to_disk must persist both BP1(16) and unsuperseded junction(40)"
        );
        assert!(
            !restarted.will_park_async_cold_restore(20, &prompt, false, 0),
            "reuse_cache=false must never report async cold restore"
        );
        assert!(
            restarted.will_park_async_cold_restore(20, &prompt, true, 0),
            "cold SSD KV chain + SWA blob hit must report will_park_async_cold_restore = true"
        );
        // Prime Group 0 KV chain via sync restore while keeping the entry disk-only -> still true!
        let _ = restarted
            .prepare_scheduled_prefix(20, &prompt, &[], true, 0, 8)
            .unwrap();
        restarted.scheduled_turn_closed(20);
        assert!(
            restarted.will_park_async_cold_restore(21, &prompt, true, 0),
            "hot Group 0 KV chain with disk-only SWA blob must still report will_park_async_cold_restore = true"
        );
        let _ = restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted);

        // 5. `trim_ram_to_cap` Priority 2b & Priority 4 preserve every session's newest
        //    lineage tip ahead of superseded intermediate anchors (including 2-gen
        //    `<thinking>`-branched old prompt junctions and superseded prompt heads).
        let Some(mut ram_inner) = seeded_inner(2062) else {
            return;
        };
        let work_ram = work.join("ram_trim");
        let cache_ram = work_ram.join("cache");
        let model_ram = work_ram.join("model");
        std::fs::create_dir_all(&model_ram).unwrap();
        assert_eq!(
            ram_inner
                .attach_persistent_state_disk_for_test(&cache_ram, &model_ram)
                .unwrap(),
            0
        );
        // Detach disk so Priority 4 runs deterministically under RAM-only cap
        // (same behavior as when the 1-slot SSD writer is busy).
        ram_inner.detach_state_disk_for_test();

        // Session A: Head(16, is_head=true) -> J1(24) -> E1_thinking(32, dead leaf)
        //                                             -> J2(40) -> E2_tip(48, Session A latest tip)
        // Session B: B_tip(32, distinct lineage, Session B latest tip)
        let sess_a_t1: Vec<u32> = (1..=32).map(|t| (t % 50) as u32 + 1).collect();
        let mut sess_a_t2: Vec<u32> = sess_a_t1[..24].to_vec();
        sess_a_t2.extend((25..=48).map(|t| ((t * 2 + 5) % 50) as u32 + 1));
        let sess_b: Vec<u32> = (1..=32).map(|t| ((t * 3 + 11) % 50) as u32 + 1).collect();

        let (id_a_head, _) = ram_inner
            .capture_ordinary_anchor_for_test(100, &sess_a_t1, 16, true)
            .unwrap();
        let (id_a_j1, _) = ram_inner
            .capture_ordinary_anchor_for_test(101, &sess_a_t1, 24, false)
            .unwrap();
        let (id_a_e1, _) = ram_inner
            .capture_ordinary_anchor_for_test(102, &sess_a_t1, 32, false)
            .unwrap();
        let (id_b_tip, _) = ram_inner
            .capture_ordinary_anchor_for_test(200, &sess_b, 32, false)
            .unwrap();
        let (id_a_j2, _) = ram_inner
            .capture_ordinary_anchor_for_test(103, &sess_a_t2, 40, false)
            .unwrap();
        let (id_a_e2, single_bytes) = ram_inner
            .capture_ordinary_anchor_for_test(104, &sess_a_t2, 48, false)
            .unwrap();

        // Cap RAM to hold 3 anchors: Priority 2b must prune `id_a_j1` (2-gen `<thinking>`-branched
        // old junction) and `id_a_j2` (superseded), and Priority 4 must prune `id_a_head`
        // (intermediate head with deeper descendant `id_a_e2`) BEFORE ever erasing Session B's
        // latest tip `id_b_tip` or Session A's latest tip `id_a_e2`!
        ram_inner.trim_state_store_ram_cap_for_test(single_bytes * 3);
        assert!(
            !ram_inner.state_store_contains_for_test(id_a_j1),
            "2-gen `<thinking>`-branched old junction must be pruned first"
        );
        assert!(
            !ram_inner.state_store_contains_for_test(id_a_j2),
            "superseded intermediate junction must be pruned before any lineage tip"
        );
        assert!(
            !ram_inner.state_store_contains_for_test(id_a_head),
            "intermediate head covered by deeper descendant must yield before distinct session tips"
        );
        assert!(
            ram_inner.state_store_contains_for_test(id_b_tip),
            "idle Session B's unspilled newest lineage tip must be preserved!"
        );
        assert!(
            ram_inner.state_store_contains_for_test(id_a_e2),
            "Session A's unspilled newest lineage tip must be preserved!"
        );
        assert!(
            ram_inner.state_store_contains_for_test(id_a_e1),
            "remaining 3rd slot holds the surviving tip without evicting active session tips"
        );

        drop(ram_inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn clean_shutdown_falls_back_to_prompt_junction_when_tip_exceeds_ssd_tier_limit() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2071) else {
            return;
        };
        let _guard = CheckpointIntervalGuard::set(Some(64));

        // Account for default 16 KiB-aligned segmented KV storage (`16 KiB` segment header +
        // `16 KiB` per tiny KV block): `junction_seg_bytes` fits 4 KV blocks + state blob, while
        // `limit_bytes` (5 aligned KV slots + header + state) is strictly below BOTH:
        // - Case A: a 7-block (56-token) turn-end tip's segmented on-disk footprint (writer quota refusal), and
        // - Case B: a 56-block (448-token) turn-end tip's upfront `point_fits` / `entry_fits_tier_limit`.
        let junction_min = inner.estimate_entry_ssd_bytes_for_test(32).unwrap();
        let seg_align = 16 * 1024u64;
        let limit_bytes = junction_min + seg_align * 6;

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-shutdown-junction-fallback-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir_a = work.join("cache_a");
        let model_dir_a = work.join("model_a");
        std::fs::create_dir_all(&model_dir_a).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_with_limit_for_test(
                    &cache_dir_a,
                    &model_dir_a,
                    limit_bytes,
                )
                .unwrap(),
            0
        );

        // Case A: Real scheduled prefill + decode + turn-end where the 56-token (7-block) tip
        // exceeds the segmented SSD quota on write while the RAM-only 32-token (4-block) prompt
        // junction fits cleanly.
        let prompt: Vec<u32> = (1..=35).map(|t| (t % 55) as u32 + 1).collect();
        let seq = 10u32;
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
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
        assert_eq!(
            inner.state_store_entry_summary_for_test(),
            vec![(32, false, false)]
        );
        assert_eq!(
            inner.write_behind_waiting_for_test(),
            0,
            "prompt junction must stay RAM-only mid-turn"
        );

        for step in 0..21u32 {
            let logits = inner
                .paged_decode_step_for_test(seq, ((step * 5 + 3) % 55) + 1)
                .unwrap();
            logits.eval();
        }
        let end_boundary = inner.publish_turn_end_for_test(seq, 0).unwrap();
        assert_eq!(end_boundary, 56);
        assert_eq!(
            inner.state_store_entry_summary_for_test(),
            vec![(32, false, false), (56, false, false)]
        );
        assert_eq!(inner.write_behind_waiting_for_test(), 1);
        assert_eq!(
            inner.entry_superseded_and_fits_limit_for_test(32),
            Some((true, true)),
            "prompt junction must be superseded in RAM by the tip and fit within the SSD tier limit"
        );
        inner.scheduled_turn_closed(seq);

        assert!(
            inner.flush_state_disk_for_test(Instant::now() + Duration::from_secs(10)),
            "flush_to_disk must settle the writer-refused tip and fall back cleanly to the prompt junction"
        );
        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);

        let mut restarted_a = seeded_inner(2071).unwrap();
        let adopted_a = restarted_a
            .attach_persistent_state_disk_with_limit_for_test(
                &cache_dir_a,
                &model_dir_a,
                limit_bytes,
            )
            .unwrap();
        assert_eq!(
            adopted_a, 1,
            "clean shutdown must fall back and persist the prompt junction when the tip fails SSD quota"
        );
        assert_eq!(
            restarted_a.state_store_entry_summary_for_test(),
            vec![(32, false, true)]
        );

        // Verify the adopted prompt junction restores cleanly on a follow-up turn.
        let mut followup = prompt.clone();
        followup.extend([7u32, 11u32, 13u32]);
        let seq2 = 20u32;
        let restored = match restarted_a
            .prepare_scheduled_prefix(seq2, &followup, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert_eq!(
            restored.effective_cached_prefix_len(),
            32,
            "restarted prompt junction must restore 32 cached prefix tokens from SSD"
        );
        assert!(
            restarted_a.state_disk_counters_for_test().ssd_hits >= 1,
            "restored prompt junction must come from SSD"
        );
        restarted_a.activate_paged_seq(seq2).unwrap();
        let logits = restarted_a
            .run_scheduled_prefill_slice(
                seq2,
                &followup,
                &restored,
                restored.effective_cached_prefix_len(),
                followup.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .expect("suffix prefill must return logits");
        logits.eval();
        restarted_a.scheduled_turn_closed(seq2);
        let _ = restarted_a.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted_a);

        // Case B: Upfront `point_fits` / `entry_fits_tier_limit` refusal — a 56-block (448-token)
        // turn-end tip exceeds `tier.limit` directly in `point_fits`, while its superseded 32-token
        // RAM-only prompt junction fits and persists cleanly on shutdown.
        let mut inner_b = seeded_inner(2071).unwrap();
        inner_b
            .expand_tiny_paged_runtime_for_test(128, 1024)
            .unwrap();
        let cache_dir_b = work.join("cache_b");
        let model_dir_b = work.join("model_b");
        std::fs::create_dir_all(&model_dir_b).unwrap();
        let tip448_bytes = inner_b.estimate_entry_ssd_bytes_for_test(448).unwrap();
        assert!(
            tip448_bytes > limit_bytes,
            "expected 448-token tip ({tip448_bytes}B) to exceed tier limit ({limit_bytes}B) upfront"
        );
        assert_eq!(
            inner_b
                .attach_persistent_state_disk_with_limit_for_test(
                    &cache_dir_b,
                    &model_dir_b,
                    limit_bytes,
                )
                .unwrap(),
            0
        );
        let mut long_lineage = prompt.clone();
        long_lineage.extend((36..=448u32).map(|t| ((t * 3 + 7) % 55) + 1));
        let _ = inner_b
            .capture_ordinary_anchor_for_test(30, &long_lineage[..35], 32, false)
            .unwrap();
        inner_b.release_scheduled_cache(30).unwrap();
        let _ = inner_b
            .capture_write_behind_anchor_for_test(31, &long_lineage, 448, 0.0)
            .unwrap();
        assert_eq!(
            inner_b.entry_superseded_and_fits_limit_for_test(32),
            Some((true, true))
        );
        assert_eq!(
            inner_b.entry_superseded_and_fits_limit_for_test(448),
            Some((false, false)),
            "448-token tip must fail upfront entry_fits_tier_limit"
        );
        assert!(inner_b.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner_b);

        let mut restarted_b = seeded_inner(2071).unwrap();
        restarted_b
            .expand_tiny_paged_runtime_for_test(128, 1024)
            .unwrap();
        let adopted_b = restarted_b
            .attach_persistent_state_disk_with_limit_for_test(
                &cache_dir_b,
                &model_dir_b,
                limit_bytes,
            )
            .unwrap();
        assert_eq!(
            adopted_b, 1,
            "upfront point_fits refusal on tip must fall back to persisting the 32-token prompt junction"
        );
        assert_eq!(
            restarted_b.state_store_entry_summary_for_test(),
            vec![(32, false, true)]
        );
        let _ = restarted_b.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted_b);

        // Case C: Divergent sibling tips sharing both the 32-token prompt junction `J` AND the
        // first block beyond `J` (block 4, tokens 32..40), diverging at block 5 (tokens 40..48):
        // - `E_short` (48 tokens, 6 blocks) fits and becomes durable on SSD.
        // - `E_long` (640 tokens, 80 blocks) exceeds `tier.limit` upfront and is refused.
        // Because both siblings share block 4, `J` is `superseded == true` in RAM; shutdown
        // fallback must inspect `E_long`'s own lineage path and STILL persist `J (32)` alongside
        // `E_short (48)` so `E_long`'s branch restores from `J` on restart.
        let mut inner_c = seeded_inner(2071).unwrap();
        inner_c
            .expand_tiny_paged_runtime_for_test(128, 1024)
            .unwrap();
        let cache_dir_c = work.join("cache_c");
        let model_dir_c = work.join("model_c");
        std::fs::create_dir_all(&model_dir_c).unwrap();
        // Size the tier so BOTH `J (32)` and `E_short (48)` (6 shared/unique aligned KV slots +
        // 16 KiB segment header + 2 state blobs) fit together, while `E_long (640)` fails upfront.
        let limit_c = junction_min * 2 + seg_align * 9;
        let tip640_bytes = inner_c.estimate_entry_ssd_bytes_for_test(640).unwrap();
        assert!(
            tip640_bytes > limit_c,
            "expected 640-token tip ({tip640_bytes}B) to exceed tier limit ({limit_c}B) upfront"
        );
        assert_eq!(
            inner_c
                .attach_persistent_state_disk_with_limit_for_test(
                    &cache_dir_c,
                    &model_dir_c,
                    limit_c,
                )
                .unwrap(),
            0
        );
        // Shared prefix: 32 junction tokens + shared block 4 (tokens 32..40).
        let shared_40: Vec<u32> = (1..=40).map(|t| (t % 55) as u32 + 1).collect();
        let mut sibling_short = shared_40.clone();
        sibling_short.extend((41..=48u32).map(|t| ((t * 2 + 1) % 55) + 1));
        let mut sibling_long = shared_40.clone();
        sibling_long.extend((41..=640u32).map(|t| ((t * 5 + 9) % 55) + 1));
        assert_ne!(
            sibling_short[40..48],
            sibling_long[40..48],
            "siblings must diverge at block 5 while sharing block 4"
        );

        let _ = inner_c
            .capture_ordinary_anchor_for_test(40, &shared_40[..35], 32, false)
            .unwrap();
        inner_c.release_scheduled_cache(40).unwrap();
        let _ = inner_c
            .capture_write_behind_anchor_for_test(41, &sibling_short, 48, 0.0)
            .unwrap();
        let _ = inner_c
            .capture_write_behind_anchor_for_test(42, &sibling_long, 640, 0.0)
            .unwrap();
        assert_eq!(
            inner_c.entry_superseded_and_fits_limit_for_test(32),
            Some((true, true)),
            "shared junction must be superseded (both siblings share block 4) and fit"
        );
        assert_eq!(
            inner_c.entry_superseded_and_fits_limit_for_test(48),
            Some((false, true)),
            "short sibling must fit"
        );
        assert_eq!(
            inner_c.entry_superseded_and_fits_limit_for_test(640),
            Some((false, false)),
            "long sibling must exceed tier limit upfront"
        );
        assert!(inner_c.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner_c);

        let mut restarted_c = seeded_inner(2071).unwrap();
        restarted_c
            .expand_tiny_paged_runtime_for_test(128, 1024)
            .unwrap();
        let adopted_c = restarted_c
            .attach_persistent_state_disk_with_limit_for_test(&cache_dir_c, &model_dir_c, limit_c)
            .unwrap();
        assert_eq!(
            adopted_c, 2,
            "divergent durable sibling (48) must NOT suppress fallback persistence of shared junction (32) for refused sibling (640)"
        );
        assert_eq!(
            restarted_c.state_store_entry_summary_for_test(),
            vec![(32, false, true), (48, false, true)]
        );
        let mut long_branch_followup = sibling_long[..52].to_vec();
        long_branch_followup.push(17);
        let restored_c = match restarted_c
            .prepare_scheduled_prefix(50, &long_branch_followup, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert_eq!(
            restored_c.effective_cached_prefix_len(),
            32,
            "follow-up on refused sibling's branch must restore 32 cached prefix tokens from fallback junction"
        );
        restarted_c.scheduled_turn_closed(50);
        let _ = restarted_c.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted_c);

        // Case D: Reclaimed *disk-only* tip (`ram().is_none()`, `chain_owed == true`) whose KV
        // chain write is refused by segmented SSD quota during flush alongside a durable divergent
        // sibling (`E_short`, 48 tokens). When the disk-only tip fails and is removed from
        // `self.store`, `E_short` still marks the shared 32-token junction `J` as `superseded`;
        // `flush_to_disk` must use its pre-flush lineage snapshot to fall back and persist `J`!
        let mut inner_d = seeded_inner(2071).unwrap();
        inner_d
            .expand_tiny_paged_runtime_for_test(128, 1024)
            .unwrap();
        let cache_dir_d = work.join("cache_d");
        let model_dir_d = work.join("model_d");
        std::fs::create_dir_all(&model_dir_d).unwrap();
        // Exact tight quota: fits `seg-1` (16 KiB header + 6 aligned KV blocks of `E_short`)
        // plus two state blobs (`E_short` + `J`, or `E_short` + `reclaimed`'s state blob), while
        // refusing `reclaimed`'s first unique 16 KiB KV block (`b5_B`) with zero evictions.
        let state_48_est = inner_d.estimate_entry_ssd_bytes_for_test(0).unwrap() + 48 * 4;
        let limit_d = seg_align * 7 + state_48_est * 2 + 1024;
        assert!(
            seg_align > state_48_est + 1024,
            "expected 16 KiB aligned KV slot ({seg_align}B) > state blob + margin ({}B)",
            state_48_est + 1024
        );
        assert_eq!(
            inner_d
                .attach_persistent_state_disk_with_limit_for_test(
                    &cache_dir_d,
                    &model_dir_d,
                    limit_d,
                )
                .unwrap(),
            0
        );
        let sibling_reclaimed = sibling_long[..64].to_vec();
        let (j_d_id, _) = inner_d
            .capture_ordinary_anchor_for_test(60, &shared_40[..35], 32, false)
            .unwrap();
        inner_d.release_scheduled_cache(60).unwrap();
        let e_short_id = inner_d
            .capture_write_behind_anchor_for_test(61, &sibling_short, 48, 0.0)
            .unwrap();
        // Make divergent sibling `E_short (48)` durable on SSD first (leaving `J (32)` RAM-only
        // and `superseded == true`).
        assert!(inner_d.flush_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        assert_eq!(
            inner_d.entry_disk_state_for_test(j_d_id),
            Some((true, None)),
            "shared junction must stay RAM-only while E_short is the only descendant"
        );
        // Now publish and reclaim the divergent 64-token tip (`keep_ram = false` -> disk-only,
        // `chain_owed == true`) and flush.
        let (reclaimed_id, _) = inner_d
            .capture_ordinary_anchor_for_test(62, &sibling_reclaimed, 64, false)
            .unwrap();
        inner_d.release_scheduled_cache(62).unwrap();
        assert!(
            inner_d.stage_reclaim_disk_only_for_test(reclaimed_id),
            "reclaimed divergent tip must stage with keep_ram=false"
        );
        assert_eq!(
            inner_d.entry_disk_state_for_test(reclaimed_id),
            Some((false, Some((false, true)))),
            "reclaimed tip must be disk-only with chain_owed=true before flush_to_disk"
        );
        assert!(
            inner_d.flush_state_disk_for_test(Instant::now() + Duration::from_secs(10)),
            "flush_to_disk must recover cleanly after reclaimed disk-only tip fails and is removed"
        );
        assert!(
            !inner_d.state_store_contains_for_test(reclaimed_id),
            "failed reclaimed disk-only tip must have been removed from store"
        );
        assert_eq!(
            inner_d.entry_disk_state_for_test(e_short_id),
            Some((true, Some((true, false)))),
            "durable divergent sibling E_short must survive failed reclaimed tip without zombie-block eviction"
        );
        assert_eq!(
            inner_d.entry_disk_state_for_test(j_d_id),
            Some((true, Some((true, false)))),
            "shared junction must fall back and become durable even after reclaimed disk-only tip was removed"
        );
        let _ = inner_d.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner_d);

        let mut restarted_d = seeded_inner(2071).unwrap();
        restarted_d
            .expand_tiny_paged_runtime_for_test(128, 1024)
            .unwrap();
        let adopted_d = restarted_d
            .attach_persistent_state_disk_with_limit_for_test(&cache_dir_d, &model_dir_d, limit_d)
            .unwrap();
        assert_eq!(
            adopted_d, 2,
            "removed reclaimed disk-only tip must still trigger fallback persistence of shared junction (32) alongside durable sibling (48)"
        );
        assert_eq!(
            restarted_d.state_store_entry_summary_for_test(),
            vec![(32, false, true), (48, false, true)]
        );
        let _ = restarted_d.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted_d);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn flush_to_disk_lineage_fallback_handles_preflush_reclaim_deadline_and_below_min_tokens() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::models::muse_glimmer::state_disk::{
            ReclaimOutcome, WRITE_BEHIND_MIN_TOKENS_OVERRIDE,
        };

        struct WriteBehindMinTokensGuard(Option<usize>);
        impl WriteBehindMinTokensGuard {
            fn set(min_tokens: Option<usize>) -> Self {
                let prev = WRITE_BEHIND_MIN_TOKENS_OVERRIDE.with(|c| c.replace(min_tokens));
                Self(prev)
            }
        }
        impl Drop for WriteBehindMinTokensGuard {
            fn drop(&mut self) {
                WRITE_BEHIND_MIN_TOKENS_OVERRIDE.with(|c| c.set(self.0));
            }
        }

        let Some(probe) = seeded_inner(2073) else {
            return;
        };
        let junction_min = probe.estimate_entry_ssd_bytes_for_test(32).unwrap();
        let state_48_est = probe.estimate_entry_ssd_bytes_for_test(0).unwrap() + 48 * 4;
        drop(probe);
        let seg_align = 16 * 1024u64;

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-fallback-edge-cases-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));

        let shared_40: Vec<u32> = (1..=40).map(|t| (t % 55) as u32 + 1).collect();
        let mut sibling_short = shared_40.clone();
        sibling_short.extend((41..=48u32).map(|t| ((t * 2 + 1) % 55) + 1));
        let mut sibling_long = shared_40.clone();
        sibling_long.extend((41..=640u32).map(|t| ((t * 5 + 9) % 55) + 1));

        // -----------------------------------------------------------------
        // 1. Pre-flush reclaim of an oversized tip with a durable divergent
        //    sibling (`allow_wait = true` and `allow_wait = false`) ->
        //    `flush_to_disk` still falls back to and persists the fitting
        //    shared prompt junction `J (32)`!
        // -----------------------------------------------------------------
        let limit_reclaim = junction_min * 2 + seg_align * 9;
        for (case_tag, allow_wait) in [("wait", true), ("nowait", false)] {
            let mut inner = seeded_inner(2073).unwrap();
            inner.expand_tiny_paged_runtime_for_test(128, 1024).unwrap();
            let cache_dir = work.join(format!("cache_reclaim_{case_tag}"));
            let model_dir = work.join(format!("model_reclaim_{case_tag}"));
            std::fs::create_dir_all(&model_dir).unwrap();
            assert!(
                inner.estimate_entry_ssd_bytes_for_test(640).unwrap() > limit_reclaim,
                "640-token tip must exceed tier limit upfront"
            );
            assert_eq!(
                inner
                    .attach_persistent_state_disk_with_limit_for_test(
                        &cache_dir,
                        &model_dir,
                        limit_reclaim,
                    )
                    .unwrap(),
                0
            );
            let (j_id, _) = inner
                .capture_ordinary_anchor_for_test(10, &shared_40[..35], 32, false)
                .unwrap();
            inner.release_scheduled_cache(10).unwrap();
            let _ = inner
                .capture_write_behind_anchor_for_test(11, &sibling_short, 48, 0.0)
                .unwrap();
            // Make divergent sibling `E_short (48)` durable first so `J (32)` stays RAM-only and
            // `superseded == true`.
            assert!(inner.flush_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
            assert_eq!(inner.entry_disk_state_for_test(j_id), Some((true, None)));

            // Capture oversized divergent sibling `E_long (640)` and reclaim it BEFORE
            // `flush_to_disk`: `reclaim_entry_with_options` refuses & erases `E_long`, recording
            // its lineage in `failed_spill_lineages`.
            let (long_id, _) = inner
                .capture_ordinary_anchor_for_test(12, &sibling_long, 640, false)
                .unwrap();
            inner.release_scheduled_cache(12).unwrap();
            assert_eq!(
                inner.reclaim_state_entry_for_test(long_id, allow_wait),
                Some(ReclaimOutcome::Erased),
                "oversized tip must be erased on pre-flush reclaim (allow_wait={allow_wait})"
            );
            assert!(
                !inner.state_store_contains_for_test(long_id),
                "reclaimed oversized tip must be gone from store before flush_to_disk"
            );
            assert_eq!(
                inner.entry_superseded_and_fits_limit_for_test(32),
                Some((true, true)),
                "shared junction must remain superseded by durable sibling E_short"
            );
            assert!(
                inner.flush_state_disk_for_test(Instant::now() + Duration::from_secs(10)),
                "flush_to_disk must persist fallback junction from pre-flush reclaimed lineage"
            );
            assert_eq!(
                inner.entry_disk_state_for_test(j_id),
                Some((true, Some((true, false)))),
                "shared junction must become durable on SSD (allow_wait={allow_wait})"
            );
            assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
            drop(inner);

            let mut restarted = seeded_inner(2073).unwrap();
            restarted
                .expand_tiny_paged_runtime_for_test(128, 1024)
                .unwrap();
            let adopted = restarted
                .attach_persistent_state_disk_with_limit_for_test(
                    &cache_dir,
                    &model_dir,
                    limit_reclaim,
                )
                .unwrap();
            assert_eq!(
                adopted, 2,
                "restart must adopt both durable sibling (48) and fallback junction (32) (allow_wait={allow_wait})"
            );
            assert_eq!(
                restarted.state_store_entry_summary_for_test(),
                vec![(32, false, true), (48, false, true)]
            );
            let _ = restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
            drop(restarted);
        }

        // -----------------------------------------------------------------
        // 2. Deadline hit right after failed reclaimed disk-only tip removal
        //    must NOT falsely return `true` when fallback is pending, and a
        //    follow-up `flush_to_disk` completes the fallback cleanly!
        // -----------------------------------------------------------------
        {
            let mut inner = seeded_inner(2073).unwrap();
            inner.expand_tiny_paged_runtime_for_test(128, 1024).unwrap();
            let cache_dir = work.join("cache_deadline");
            let model_dir = work.join("model_deadline");
            std::fs::create_dir_all(&model_dir).unwrap();
            let limit_d = seg_align * 7 + state_48_est * 2 + 1024;
            assert_eq!(
                inner
                    .attach_persistent_state_disk_with_limit_for_test(
                        &cache_dir, &model_dir, limit_d
                    )
                    .unwrap(),
                0
            );
            // Divergent 48-token sibling sharing `b0..b4` with `E_short (48)` and differing at
            // `b5_B` (1 unique missing KV block so `chain_step` enqueues exactly `b5_B`).
            let sibling_reclaimed = sibling_long[..48].to_vec();
            let (j_id, _) = inner
                .capture_ordinary_anchor_for_test(20, &shared_40[..35], 32, false)
                .unwrap();
            inner.release_scheduled_cache(20).unwrap();
            let _ = inner
                .capture_write_behind_anchor_for_test(21, &sibling_short, 48, 0.0)
                .unwrap();
            assert!(inner.flush_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
            assert_eq!(inner.entry_disk_state_for_test(j_id), Some((true, None)));

            let (reclaimed_id, _) = inner
                .capture_ordinary_anchor_for_test(22, &sibling_reclaimed, 48, false)
                .unwrap();
            inner.release_scheduled_cache(22).unwrap();
            assert!(inner.stage_reclaim_disk_only_for_test(reclaimed_id));

            // Wait until the state blob lands (while `chain_owed == true`), then enqueue its
            // failing unique KV block (`b5_B`) via `chain_step`.
            let wait_deadline = Instant::now() + Duration::from_secs(10);
            while inner.entry_disk_state_for_test(reclaimed_id)
                == Some((false, Some((false, true))))
            {
                assert!(
                    Instant::now() < wait_deadline,
                    "timed out waiting for reclaimed state blob landing"
                );
                let _ = inner.await_state_disk_landing_for_test(wait_deadline);
                let _ = inner.poll_state_disk_offload_for_test();
            }
            assert_eq!(
                inner.entry_disk_state_for_test(reclaimed_id),
                Some((false, Some((true, true)))),
                "reclaimed tip state blob must land before chain_step enqueues failing KV block"
            );
            assert!(
                inner.chain_step_state_disk_for_test(wait_deadline),
                "chain_step must enqueue reclaimed tip's failing KV block"
            );

            // Wait for the failed KV block landing and enter `flush_to_disk` with an already
            // expired deadline: `poll_offload` removes `reclaimed_id` during the very first loop
            // iteration, leaving `check_clean(self) == true` while `J (32)` fallback is still
            // pending -> `flush_to_disk` MUST return `false`!
            let mut saw_removal_return_false = false;
            while Instant::now() < wait_deadline {
                let _ = inner.await_state_disk_landing_for_test(wait_deadline);
                let past_deadline = Instant::now() - Duration::from_millis(1);
                let flushed = inner.flush_state_disk_for_test(past_deadline);
                if !inner.state_store_contains_for_test(reclaimed_id) {
                    assert!(
                        !flushed,
                        "deadline hit right after failed tip removal must NOT falsely return true while fallback junction J(32) is pending"
                    );
                    assert_eq!(
                        inner.entry_disk_state_for_test(j_id),
                        Some((true, None)),
                        "J(32) must still be RAM-only right after deadline exit"
                    );
                    saw_removal_return_false = true;
                    break;
                }
                assert!(
                    !flushed,
                    "expired deadline must not return true while reclaimed tip still owes chain"
                );
            }
            assert!(
                saw_removal_return_false,
                "expected reclaimed tip failure to be processed during expired-deadline flush"
            );

            // Follow-up `flush_to_disk` must recover the saved lineage from
            // `failed_spill_lineages`, persist `J (32)`, and return `true`!
            assert!(
                inner.flush_state_disk_for_test(Instant::now() + Duration::from_secs(10)),
                "follow-up flush_to_disk must complete the pending fallback junction"
            );
            assert_eq!(
                inner.entry_disk_state_for_test(j_id),
                Some((true, Some((true, false)))),
                "follow-up flush_to_disk must persist shared junction J(32) to SSD"
            );
            // `close_within` drains the writer channel and honestly reports `false` because
            // `reclaimed`'s KV block write failed quota earlier; `flush_to_disk` above already
            // verified clean fallback completion, and restart adoption below verifies durability.
            let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
            drop(inner);

            let mut restarted = seeded_inner(2073).unwrap();
            restarted
                .expand_tiny_paged_runtime_for_test(128, 1024)
                .unwrap();
            let adopted = restarted
                .attach_persistent_state_disk_with_limit_for_test(&cache_dir, &model_dir, limit_d)
                .unwrap();
            assert_eq!(
                restarted.state_store_entry_summary_for_test(),
                vec![(32, false, true), (48, false, true)],
                "adopted={adopted}"
            );
            assert_eq!(adopted, 2);
            let _ = restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
            drop(restarted);
        }

        // -----------------------------------------------------------------
        // 3. Fitting prompt junction below `write_behind_min_tokens` still
        //    serves as fallback when its qualifying deeper tip fails SSD
        //    limit, while a standalone short non-head tip still obeys
        //    `write_behind_min_tokens`!
        // -----------------------------------------------------------------
        {
            let _min_guard = WriteBehindMinTokensGuard::set(Some(64));
            let limit_small = junction_min + seg_align * 6;

            // 3a. Qualifying tip (448 >= 64) fails SSD limit -> falls back to J (32 < 64)!
            let mut inner = seeded_inner(2073).unwrap();
            inner.expand_tiny_paged_runtime_for_test(128, 1024).unwrap();
            let cache_dir_fb = work.join("cache_below_min_fallback");
            let model_dir_fb = work.join("model_below_min_fallback");
            std::fs::create_dir_all(&model_dir_fb).unwrap();
            assert_eq!(
                inner
                    .attach_persistent_state_disk_with_limit_for_test(
                        &cache_dir_fb,
                        &model_dir_fb,
                        limit_small,
                    )
                    .unwrap(),
                0
            );
            let (j_id, _) = inner
                .capture_ordinary_anchor_for_test(30, &sibling_long[..35], 32, false)
                .unwrap();
            inner.release_scheduled_cache(30).unwrap();
            let _ = inner
                .capture_write_behind_anchor_for_test(31, &sibling_long[..448], 448, 0.0)
                .unwrap();
            assert_eq!(
                inner.entry_superseded_and_fits_limit_for_test(448),
                Some((false, false))
            );
            assert!(inner.flush_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
            assert_eq!(
                inner.entry_disk_state_for_test(j_id),
                Some((true, Some((true, false)))),
                "prompt junction below write_behind_min_tokens (32 < 64) must persist as fallback when qualifying deeper tip (448) fails SSD limit"
            );
            assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
            drop(inner);

            let mut restarted_fb = seeded_inner(2073).unwrap();
            restarted_fb
                .expand_tiny_paged_runtime_for_test(128, 1024)
                .unwrap();
            let adopted_fb = restarted_fb
                .attach_persistent_state_disk_with_limit_for_test(
                    &cache_dir_fb,
                    &model_dir_fb,
                    limit_small,
                )
                .unwrap();
            assert_eq!(adopted_fb, 1);
            assert_eq!(
                restarted_fb.state_store_entry_summary_for_test(),
                vec![(32, false, true)]
            );
            let _ =
                restarted_fb.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
            drop(restarted_fb);

            // 3b. Standalone unsuperseded short non-head tip (32 < 64) WITHOUT any failed
            //     qualifying deeper tip still obeys `write_behind_min_tokens` (not persisted).
            let mut inner_short = seeded_inner(2073).unwrap();
            let cache_dir_short = work.join("cache_below_min_standalone");
            let model_dir_short = work.join("model_below_min_standalone");
            std::fs::create_dir_all(&model_dir_short).unwrap();
            assert_eq!(
                inner_short
                    .attach_persistent_state_disk_with_limit_for_test(
                        &cache_dir_short,
                        &model_dir_short,
                        limit_small,
                    )
                    .unwrap(),
                0
            );
            let (short_id, _) = inner_short
                .capture_ordinary_anchor_for_test(32, &sibling_long[..35], 32, false)
                .unwrap();
            inner_short.release_scheduled_cache(32).unwrap();
            assert!(
                inner_short.flush_state_disk_for_test(Instant::now() + Duration::from_secs(10))
            );
            assert_eq!(
                inner_short.entry_disk_state_for_test(short_id),
                Some((true, None)),
                "standalone non-head tip below write_behind_min_tokens (32 < 64) must remain RAM-only"
            );
            assert!(
                inner_short.close_state_disk_for_test(Instant::now() + Duration::from_secs(10))
            );
            drop(inner_short);
        }

        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn active_turn_throttled_ticks_advance_inflight_write_behind_kv_chain_without_bypassing_new_copy_throttle()
     {
        use mlx_core::disk_tier::state_disk::Tick;
        use mlx_core::models::muse_glimmer::model::MuseGlimmerInner;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2072) else {
            return;
        };
        // Expand Group 0 to 128 blocks (1,024 tokens) so we can publish a 72-block (576-token)
        // chain (> 2x MUSE_COLD_QUEUE_DEPTH = 64) alongside a second queued write-behind entry
        // while keeping ample takeable blocks.
        inner.expand_tiny_paged_runtime_for_test(128, 1024).unwrap();

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-inflight-chain-throttle-{}-{}",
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

        let long_tokens: Vec<u32> = (0..576u32).map(|i| (i % 55) + 1).collect();
        let other_tokens: Vec<u32> = (0..32u32).map(|i| ((i * 7 + 13) % 55) + 1).collect();
        let long_id = inner
            .capture_write_behind_anchor_for_test(10, &long_tokens, 576, -100.0)
            .unwrap();
        let other_id = inner
            .capture_write_behind_anchor_for_test(11, &other_tokens, 32, -100.0)
            .unwrap();
        assert_eq!(inner.write_behind_waiting_for_test(), 2);
        let takeable = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .takeable_blocks();
        assert!(
            takeable > 32,
            "expected ample free Group 0 blocks, got {takeable}"
        );

        // Start only the first long persistent write-behind entry on an idle Tick::Full.
        // Unthrottled Tick::Full uses the full 32-block queue budget (1 state blob + 32 blocks).
        <MuseGlimmerInner as HybridSchedulerBackend>::tick_state_disk(
            &mut inner,
            Tick::Full { command_pages: 0 },
        );
        assert_eq!(
            inner.state_disk_enqueued_count_for_test(),
            33,
            "unthrottled Tick::Full must enqueue 1 state blob + full 32-block batch"
        );
        assert_eq!(
            inner.entry_disk_state_for_test(long_id),
            Some((true, Some((false, true))))
                .or(Some((true, Some((true, true)))))
                .filter(|_| {
                    matches!(
                        inner.entry_disk_state_for_test(long_id),
                        Some((true, Some((_, true))))
                    )
                }),
            "72-block write-behind chain must remain RAM-resident with remaining chain_owed after 1 batch"
        );
        assert_eq!(
            inner.state_disk_landing_pages_for_test(),
            0,
            "RAM-resident write-behind entry must have landing_pages == 0"
        );
        assert_eq!(
            inner.entry_disk_state_for_test(other_id),
            Some((true, None)),
            "second queued entry must not have started yet"
        );

        // Activate a peer turn and lock the 1s active-turn Tick::Full throttle to now.
        inner.set_active_scheduled_seqs(&[999]);
        let stamp_active = Instant::now();
        inner.set_last_active_disk_tick_for_test(Some(stamp_active));

        // Let the initial 32-block batch finish draining on the background writer via pure
        // `Tick::Poll` (which never captures blocks) so all 32 queue slots are free while 40
        // blocks still remain uncaptured.
        let drain_deadline = stamp_active + Duration::from_millis(400);
        while Instant::now() < drain_deadline {
            <MuseGlimmerInner as HybridSchedulerBackend>::tick_state_disk(&mut inner, Tick::Poll);
            if inner.state_disk_chain_in_flight_for_test() == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            inner.state_disk_chain_in_flight_for_test(),
            0,
            "initial 32-block batch should drain cleanly before measuring bounded throttled capture"
        );

        // First throttled active-turn Tick::Full { command_pages: 1 } with ample free queue
        // slots MUST capture at most 4 blocks (bounded active-turn cap), NOT the full 32!
        let before_first_throttled = inner.state_disk_enqueued_count_for_test();
        <MuseGlimmerInner as HybridSchedulerBackend>::tick_state_disk(
            &mut inner,
            Tick::Full { command_pages: 1 },
        );
        let first_throttled_delta =
            inner.state_disk_enqueued_count_for_test() - before_first_throttled;
        assert_eq!(
            first_throttled_delta, 4,
            "throttled active-turn tick must cap chain progress to 4 blocks/tick even when 32 queue slots are free"
        );
        assert_eq!(inner.last_active_disk_tick_for_test(), Some(stamp_active));
        assert_eq!(
            inner.entry_disk_state_for_test(other_id),
            Some((true, None))
        );

        // Repeated active-turn Tick::Full { command_pages: 1 } calls MUST stay throttled for
        // starting new write-behind copies (`other_id` stays disk == None, `last_active_disk_tick`
        // unchanged), cap each tick to <= 4 blocks, and still finish the 72-block chain well
        // under the 1s throttle window!
        let mut landed_all = false;
        let mut max_throttled_delta = first_throttled_delta;
        let deadline = stamp_active + Duration::from_millis(800);
        while Instant::now() < deadline {
            let before = inner.state_disk_enqueued_count_for_test();
            <MuseGlimmerInner as HybridSchedulerBackend>::tick_state_disk(
                &mut inner,
                Tick::Full { command_pages: 1 },
            );
            let delta = inner.state_disk_enqueued_count_for_test() - before;
            max_throttled_delta = max_throttled_delta.max(delta);
            assert!(
                delta <= 4,
                "every throttled active-turn tick must enqueue at most 4 blocks, got {delta}"
            );
            assert_eq!(
                inner.last_active_disk_tick_for_test(),
                Some(stamp_active),
                "in-flight chain progress must not bypass the 1s Tick::Full throttle"
            );
            assert_eq!(
                inner.entry_disk_state_for_test(other_id),
                Some((true, None)),
                "second queued write-behind entry must not start while 1s throttle is active"
            );
            if matches!(
                inner.entry_disk_state_for_test(long_id),
                Some((true, Some((true, false))))
            ) {
                landed_all = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(max_throttled_delta, 4);
        assert_eq!(
            inner.state_disk_enqueued_count_for_test(),
            73,
            "all 72 KV blocks + 1 state blob must be enqueued cleanly"
        );
        assert!(
            landed_all,
            "72-block in-flight write-behind KV chain must finish via bounded completion ticks within 800ms while Tick::Full is throttled; state={:?}",
            inner.entry_disk_state_for_test(long_id)
        );
        assert!(
            stamp_active.elapsed() < Duration::from_secs(1),
            "chain completion must occur strictly inside the 1s throttle window"
        );

        // One more throttled tick after the first chain completes still must NOT start `other_id`.
        <MuseGlimmerInner as HybridSchedulerBackend>::tick_state_disk(
            &mut inner,
            Tick::Full { command_pages: 1 },
        );
        assert_eq!(inner.last_active_disk_tick_for_test(), Some(stamp_active));
        assert_eq!(
            inner.entry_disk_state_for_test(other_id),
            Some((true, None)),
            "starting a new write-behind copy must still wait for the 1s throttle"
        );

        // Once the 1s throttle interval elapses, Tick::Full settles `long_id` and starts `other_id`.
        inner.set_last_active_disk_tick_for_test(Some(Instant::now() - Duration::from_secs(2)));
        <MuseGlimmerInner as HybridSchedulerBackend>::tick_state_disk(
            &mut inner,
            Tick::Full { command_pages: 1 },
        );
        assert!(inner.last_active_disk_tick_for_test() > Some(stamp_active));
        assert!(
            matches!(
                inner.entry_disk_state_for_test(other_id),
                Some((_, Some(_)))
            ),
            "second queued write-behind entry must start once the 1s interval elapses"
        );

        inner.set_active_scheduled_seqs(&[]);
        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn will_park_async_cold_restore_requires_group0_destination_headroom() {
        use mlx_core::models::muse_glimmer::model::spec_paged_settle_tests::maybe_tiny_inner_sized;

        let Some(mut inner) = maybe_tiny_inner_sized(16) else {
            return;
        };
        let work = std::env::temp_dir().join(format!(
            "mlx-muse-cold-restore-headroom-{}-{}",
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

        // Persist a 40-token (5-block) Ordinary anchor onto SSD, then restart with cold Group 0.
        let prompt: Vec<u32> = (1..=43).map(|t| (t % 55) as u32 + 1).collect();
        let _ = inner
            .capture_ordinary_anchor_for_test(10, &prompt, 40, false)
            .unwrap();
        assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner);

        let mut restarted = maybe_tiny_inner_sized(16).unwrap();
        let adopted = restarted
            .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
            .unwrap();
        assert_eq!(adopted, 1);

        // With 16 free Group 0 blocks (>= 5 needed), async cold restore can park immediately.
        assert_eq!(
            restarted
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .full_adapter()
                .takeable_blocks(),
            16
        );
        assert!(
            restarted.will_park_async_cold_restore(20, &prompt, true, 0),
            "must return true when Group 0 has >= 5 takeable destination blocks"
        );

        // Pin 12 Group 0 blocks across two active peers so only 4 takeable blocks remain (< 5).
        let peer1_tokens: Vec<u32> = (100..188).map(|t| (t % 55) as u32 + 1).collect(); // 88 tok = 11 blocks
        let peer2_tokens: Vec<u32> = (200..208).map(|t| (t % 55) as u32 + 1).collect(); // 8 tok = 1 block
        restarted
            .reserve_swa_blocks_for_peer_for_test(1, &peer1_tokens)
            .unwrap();
        restarted
            .reserve_swa_blocks_for_peer_for_test(2, &peer2_tokens)
            .unwrap();
        let takeable_short = restarted
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .takeable_blocks();
        assert_eq!(takeable_short, 4);
        assert!(
            !restarted.will_park_async_cold_restore(20, &prompt, true, 0),
            "must return false when Group 0 takeable_blocks (4) < cold chain blocks (5)"
        );

        // Releasing peer 2 restores exactly 5 takeable blocks (== cold chain blocks) -> returns true
        // and parks async restore without needing pool growth.
        restarted.release_scheduled_cache(2).unwrap();
        let takeable_exact = restarted
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .takeable_blocks();
        assert_eq!(takeable_exact, 5);
        assert!(
            restarted.will_park_async_cold_restore(20, &prompt, true, 0),
            "must return true once Group 0 takeable_blocks (5) reaches cold chain blocks (5)"
        );
        let admission = restarted
            .prepare_contended_prefix(20, &prompt, &[], true, 0, 8)
            .unwrap();
        assert!(
            matches!(admission, ScheduledPrefixAdmission::Waiting { .. }),
            "contended admission with exact destination headroom must park Waiting cleanly"
        );

        restarted.release_scheduled_cache(1).unwrap();
        let _ = restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted);
        let _ = std::fs::remove_dir_all(&work);
    }

    /// Regression test for Issue 1 (Bug 2a + 2b):
    /// 1. `install_state_hit_with_anchor` with deep `depth` where `depth / block_size`
    ///    exceeds Group 1 SWA `max_total_blocks` (analogous to `depth = 36,320` -> `2,270`
    ///    logical blocks vs `128` live SWA blocks) must request `live_swa_blocks(depth)`
    ///    instead of `depth / block_size`, and must NOT skip headroom/reclaim!
    /// 2. When Group 1 is short, `ensure_swa_headroom_for_blocks` must prune safe live
    ///    peers' deferred expired SWA blocks (while never pruning a peer in `prefill_runs`)
    ///    and reclaim idle owners when needed so the state hit installs cleanly.
    #[cfg(target_os = "macos")]
    #[test]
    fn install_state_hit_deep_depth_uses_live_swa_blocks_and_prunes_safe_peer() {
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::models::muse_glimmer::state_disk::MuseStateGeometry;

        // Sanity-check production 30B geometry math (`depth = 36,320`, `bs = 16`, `sw = 2048`):
        // logical blocks = 2,270 >> old max_blocks (657), while live_swa_blocks(36,320) == 128.
        let prod_geom = MuseStateGeometry {
            swa_layers: 39,
            max_swa_blocks: 128,
            swa_key_blob_bytes: 8192,
            swa_value_blob_bytes: 8192,
            swa_span_bytes: 39 * 128 * 16_384,
            draft_window_width: 0,
            draft_window_slots: 0,
            draft_window_span_bytes: 0,
            block_size: 16,
            sliding_window: 2048,
            kv_format: mlx_core::transformer::KvFormat::Int8,
            global_block_bytes: 109_824,
        };
        assert_eq!(prod_geom.live_swa_blocks(36_320), 128);

        let Some(mut inner) = seeded_inner(2074) else {
            return;
        };
        inner
            .expand_tiny_paged_runtime_with_swa_for_test(128, 64, 1024)
            .unwrap();
        let work = std::env::temp_dir().join(format!(
            "mlx-muse-deep-swa-headroom-{}-{}",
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

        // Persist an Ordinary anchor at `depth = 80` (`bs = 8`, `sliding_window = 16`):
        // `depth / bs = 10` logical blocks, `live_swa_blocks(80) = 2`.
        let prompt: Vec<u32> = (1..=85).map(|t| (t % 55) as u32 + 1).collect();
        let _ = inner
            .capture_ordinary_anchor_for_test(10, &prompt, 80, false)
            .unwrap();
        assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner);

        // Restart with a tiny Group 1 SWA pool (`swa_blocks = 8`: 1 null + 7 usable) so
        // `depth / bs = 10 > usable_max = 7` (exact structural reproduction of `depth = 36,320`
        // overflowing Group 1 `max_blocks`), while `live_swa_blocks(80) = 2 <= 7`.
        let mut restarted = seeded_inner(2074).unwrap();
        restarted
            .expand_tiny_paged_runtime_with_swa_for_test(128, 8, 1024)
            .unwrap();
        let adopted = restarted
            .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
            .unwrap();
        assert_eq!(adopted, 1);

        // Part A: Active safe peer `seq = 1` holds 6 unpruned SWA blocks (48 tokens =
        // 4 expired + 2 live window blocks), leaving only 1 free block (< live_swa_blocks = 2).
        // Because `seq = 1` is active (in `active_scheduled_seqs`), it cannot be evicted as idle,
        // so `install_state_hit_with_anchor` MUST prune peer 1's 4 expired SWA blocks and install
        // the full `depth = 80` cached prefix cleanly!
        let peer_tokens: Vec<u32> = (100..148).map(|t| (t % 55) as u32 + 1).collect();
        restarted
            .reserve_swa_blocks_for_peer_for_test(1, &peer_tokens)
            .unwrap();
        assert_eq!(
            restarted
                .swa_block_telemetry_for_test()
                .unwrap()
                .free_blocks,
            1
        );
        let admission_a = restarted
            .prepare_scheduled_prefix(20, &prompt, &[], true, 0, 8)
            .unwrap();
        match admission_a {
            ScheduledPrefixAdmission::Ready(prefix) => {
                assert_eq!(
                    prefix.effective_cached_prefix_len(),
                    80,
                    "deep state hit must prune safe active peer's deferred expired SWA blocks and install cleanly"
                );
            }
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("expected synchronous Ready install after pruning safe peer")
            }
        }
        assert_eq!(
            restarted.request_token_counts_for_test(1),
            (48, 48),
            "safe active peer must remain live with its 2 in-window blocks after expired-block prune"
        );
        assert_eq!(
            restarted
                .swa_block_telemetry_for_test()
                .unwrap()
                .free_blocks,
            3,
            "7 usable - 2 peer live - 2 restored live == 3 free blocks"
        );

        // Part B: 3 idle owners (NOT in `active_scheduled_seqs`) each hold 2 live non-prunable
        // blocks (6 blocks total, 1 free < 2). Because `depth / bs = 10 > usable_max = 7` while
        // `live_swa_blocks(80) = 2 <= 7`, headroom must reclaim one idle owner instead of
        // skipping the reclaim loop!
        restarted.release_scheduled_cache(20).unwrap();
        restarted.release_scheduled_cache(1).unwrap();
        for (idx, idle_seq) in [2u32, 3, 4].into_iter().enumerate() {
            let idle_toks: Vec<u32> = (0..16u32)
                .map(|t| ((t + (idx as u32 + 1) * 11) % 55) + 1)
                .collect();
            restarted
                .reserve_swa_blocks_for_peer_for_test(idle_seq, &idle_toks)
                .unwrap();
        }
        restarted.set_active_scheduled_seqs(&[21]);
        assert_eq!(
            restarted
                .swa_block_telemetry_for_test()
                .unwrap()
                .free_blocks,
            1
        );
        let admission_b = restarted
            .prepare_scheduled_prefix(21, &prompt, &[], true, 0, 8)
            .unwrap();
        match admission_b {
            ScheduledPrefixAdmission::Ready(prefix) => {
                assert_eq!(
                    prefix.effective_cached_prefix_len(),
                    80,
                    "deep state hit with depth/bs > swa_max_blocks must reclaim idle SWA owner using live_swa_blocks(depth)"
                );
            }
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("expected synchronous Ready install after reclaiming idle SWA owner")
            }
        }

        // Part C: An active peer currently paused inside `prefill_runs` MUST NOT have its
        // SWA blocks pruned by `ensure_swa_headroom_for_blocks`.
        restarted.release_scheduled_cache(21).unwrap();
        for seq in [2u32, 3, 4] {
            let _ = restarted.release_scheduled_cache(seq);
        }
        restarted.set_active_scheduled_seqs(&[5]);
        let prefill_prompt: Vec<u32> = (200..248).map(|t| (t % 55) as u32 + 1).collect();
        let prefill_prefix = match restarted
            .prepare_scheduled_prefix(5, &prefill_prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        restarted.activate_paged_seq(5).unwrap();
        let step = restarted
            .run_scheduled_prefill_pass(
                5,
                &prefill_prompt,
                &prefill_prefix,
                0,
                prefill_prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
                Some(0.0),
            )
            .unwrap();
        assert!(matches!(step, ScheduledPrefillPass::Paused));
        assert!(restarted.has_active_prefill_run_for_test(5));
        let free_before_unsafe_peer = restarted
            .swa_block_telemetry_for_test()
            .unwrap()
            .free_blocks;
        assert_eq!(free_before_unsafe_peer, 1);
        restarted.set_active_scheduled_seqs(&[5, 22]);
        let err = restarted.prepare_scheduled_prefix(22, &prompt, &[], true, 0, 8);
        assert!(
            err.is_err(),
            "active peer paused inside prefill_runs must NOT be pruned by ensure_swa_headroom_for_blocks"
        );
        assert_eq!(
            restarted
                .swa_block_telemetry_for_test()
                .unwrap()
                .free_blocks,
            1,
            "paused prefill_runs peer must retain all 6 of its SWA blocks"
        );

        restarted.scheduled_turn_closed(5);
        let _ = restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted);
        let _ = std::fs::remove_dir_all(&work);
    }

    /// Regression test for Issue 1 (Bug 3):
    /// `land_parked_restore` must stay parked preserving `MuseBlobRestore::Ready` (zero SSD
    /// re-read!) when active peers transiently hold all Group 1 SWA blocks, then land cleanly
    /// with the full cached prefix as soon as a peer frees SWA — and only fall back to cold
    /// prefill if solo or once `swa_wait_since` exceeds `RESOURCE_WAIT_SECONDS`.
    #[cfg(target_os = "macos")]
    #[test]
    fn land_parked_restore_preserves_ready_blob_on_transient_swa_block_and_lands_after_peer_frees()
    {
        use mlx_core::models::muse_glimmer::model::MuseGlimmerInner;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::models::muse_glimmer::state_disk::{MuseBlobRestore, MuseRestorePhase};
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

        let Some(mut inner) = seeded_inner(2075) else {
            return;
        };
        inner
            .expand_tiny_paged_runtime_with_swa_for_test(128, 64, 1024)
            .unwrap();
        let work = std::env::temp_dir().join(format!(
            "mlx-muse-parked-swa-wait-{}-{}",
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

        let prompt: Vec<u32> = (1..=85).map(|t| (t % 55) as u32 + 1).collect();
        let _ = inner
            .capture_ordinary_anchor_for_test(10, &prompt, 80, false)
            .unwrap();
        assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner);

        // Restart fresh with `swa_blocks = 7` (1 null + 6 usable blocks) and seat 3 active
        // peers holding 2 live non-prunable SWA blocks each (6/6 usable blocks occupied, 0 free).
        let mut restarted = seeded_inner(2075).unwrap();
        restarted
            .expand_tiny_paged_runtime_with_swa_for_test(128, 7, 1024)
            .unwrap();
        let adopted = restarted
            .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
            .unwrap();
        assert_eq!(adopted, 1);

        for (idx, peer_seq) in [1u32, 2, 3].into_iter().enumerate() {
            let peer_toks: Vec<u32> = (0..16u32)
                .map(|t| ((t + (idx as u32 + 1) * 13) % 55) + 1)
                .collect();
            restarted
                .reserve_swa_blocks_for_peer_for_test(peer_seq, &peer_toks)
                .unwrap();
        }
        assert_eq!(
            restarted
                .swa_block_telemetry_for_test()
                .unwrap()
                .free_blocks,
            0
        );

        // Part A (`MuseRestorePhase::Landed` + `MuseBlobRestore::Ready`):
        let mut restore = match restarted
            .prepare_contended_prefix(30, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("contended cold SSD restore must park in WaitingForSsd")
            }
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !MuseGlimmerInner::scheduled_restore_lands(&restore) {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for off-thread KV + SWA blob restore"
            );
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(30, &mut restore, &mut budget, &prompt, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(matches!(restore.phase, MuseRestorePhase::Landed(_)));
        assert!(matches!(restore.blob, MuseBlobRestore::Ready { .. }));
        let counters_before = restarted.state_disk_counters_for_test();
        assert_eq!(counters_before.async_blob_reads, 1);
        assert_eq!(counters_before.sync_blob_reads, 0);
        assert_eq!(counters_before.ssd_hits, 0);

        // Sync active peers + parked seq, then attempt landing twice while peers hold all 6 SWA blocks:
        // must stay parked, keep `MuseBlobRestore::Ready`, arm `swa_retry_after`, and perform
        // ZERO Group 0 installs and ZERO SSD re-reads!
        restarted.set_active_scheduled_seqs(&[1, 2, 3, 30]);
        for attempt in 1..=2 {
            let landed = restarted
                .land_scheduled_restore(30, &mut restore, &prompt, &[], false)
                .unwrap();
            assert!(
                landed.is_none(),
                "attempt {attempt}: transient SWA exhaustion with active peers must stay parked instead of nuking to cold"
            );
            assert!(
                matches!(restore.phase, MuseRestorePhase::Landed(_)),
                "attempt {attempt}: phase must remain Landed while waiting for peer SWA"
            );
            assert!(
                matches!(restore.blob, MuseBlobRestore::Ready { .. }),
                "attempt {attempt}: already-loaded SSD anchor must remain preserved in MuseBlobRestore::Ready"
            );
            assert!(
                !MuseGlimmerInner::scheduled_restore_lands(&restore),
                "attempt {attempt}: swa_retry_after backoff must prevent per-pass land_restores churn"
            );
            assert!(restore.swa_wait_since.is_some());
            assert!(restore.swa_retry_after.is_some());
            assert_eq!(restarted.state_hit_group0_attempts_for_test(), 0);
            let counters = restarted.state_disk_counters_for_test();
            assert_eq!(counters.async_blob_reads, 1);
            assert_eq!(counters.sync_blob_reads, 0);
            assert_eq!(counters.ssd_hits, 0);
        }

        // Peer 3 finishes and frees its 2 SWA blocks -> a single `poll_scheduled_restore`
        // wakes the ticket immediately (without waiting out the 25ms backoff) and
        // `land_scheduled_restore` succeeds with full 80-token prefix and ZERO SSD re-reads!
        restarted.release_scheduled_cache(3).unwrap();
        restarted.set_active_scheduled_seqs(&[1, 2, 30]);
        let mut wake_budget = RestoreUploadBudget::unlimited();
        assert!(
            restarted
                .poll_scheduled_restore(30, &mut restore, &mut wake_budget, &prompt, &[], false)
                .unwrap()
                .is_none()
        );
        assert!(
            MuseGlimmerInner::scheduled_restore_lands(&restore),
            "poll_scheduled_restore must wake ticket immediately once peer frees SWA headroom"
        );
        let landed = restarted
            .land_scheduled_restore(30, &mut restore, &prompt, &[], false)
            .unwrap()
            .expect("parked restore must land cleanly once peer frees SWA blocks");
        assert_eq!(landed.prefix.effective_cached_prefix_len(), 80);
        assert_eq!(landed.prefix.prefix_match_source(), Some("ssd_state"));
        assert_eq!(restarted.state_hit_group0_attempts_for_test(), 1);
        let counters_after = restarted.state_disk_counters_for_test();
        assert_eq!(
            counters_after.async_blob_reads, 1,
            "landing after transient SWA wait must reuse the preserved Ready blob with zero SSD re-reads"
        );
        assert_eq!(counters_after.sync_blob_reads, 0);
        assert_eq!(counters_after.ssd_hits, 1);
        restarted.scheduled_turn_closed(30);
        restarted.release_scheduled_cache(30).unwrap();

        // Part B (`MuseRestorePhase::StagingReady` + timeout cold fallback):
        // Group 0 chain is now hot in RAM while the SWA blob remains disk-only.
        let peer3_toks: Vec<u32> = (0..16u32).map(|t| ((t + 39) % 55) + 1).collect();
        restarted
            .reserve_swa_blocks_for_peer_for_test(3, &peer3_toks)
            .unwrap();
        let mut restore_b = match restarted
            .prepare_contended_prefix(31, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("hot-chain disk-only blob restore must still park for off-thread read")
            }
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !MuseGlimmerInner::scheduled_restore_lands(&restore_b) {
            assert!(Instant::now() < deadline);
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(31, &mut restore_b, &mut budget, &prompt, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(matches!(restore_b.phase, MuseRestorePhase::StagingReady));
        assert!(matches!(restore_b.blob, MuseBlobRestore::Ready { .. }));

        restarted.set_active_scheduled_seqs(&[1, 2, 3, 31]);
        assert!(
            restarted
                .land_scheduled_restore(31, &mut restore_b, &prompt, &[], false)
                .unwrap()
                .is_none(),
            "StagingReady restore must also stay parked preserving Ready blob while peers hold SWA"
        );
        assert!(matches!(restore_b.phase, MuseRestorePhase::StagingReady));
        assert!(matches!(restore_b.blob, MuseBlobRestore::Ready { .. }));
        assert!(restore_b.swa_wait_since.is_some());
        assert!(!MuseGlimmerInner::scheduled_restore_lands(&restore_b));
        assert_eq!(restarted.state_hit_group0_attempts_for_test(), 1);

        // Once `swa_wait_since` exceeds `RESOURCE_WAIT_SECONDS`, `scheduled_restore_lands`
        // wakes immediately and falls back cleanly to Cold without touching Group 0.
        restore_b.swa_wait_since = Some(Instant::now() - Duration::from_secs(60));
        assert!(MuseGlimmerInner::scheduled_restore_lands(&restore_b));
        let timed_out = restarted
            .land_scheduled_restore(31, &mut restore_b, &prompt, &[], false)
            .unwrap()
            .expect("restore past RESOURCE_WAIT_SECONDS must fall back cleanly to cold");
        assert_eq!(timed_out.prefix.effective_cached_prefix_len(), 0);
        assert_eq!(timed_out.prefix.prefix_match_source(), Some("none"));
        assert_eq!(restarted.state_hit_group0_attempts_for_test(), 1);
        let counters_final = restarted.state_disk_counters_for_test();
        assert_eq!(counters_final.async_blob_reads, 2);
        assert_eq!(counters_final.sync_blob_reads, 0);

        for seq in [1u32, 2, 3, 31] {
            let _ = restarted.release_scheduled_cache(seq);
        }
        let _ = restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted);
        let _ = std::fs::remove_dir_all(&work);
    }

    /// Regression test for adversarial review Findings 1 & 2:
    /// 1. Decoded `MuseBlobRestore::Ready` anchors retained across SWA waits are charged
    ///    into `HostBudgetAccount` (`CacheLimitCoordinator::registered_pool_bytes`) and
    ///    `memory_accounts().states`, bounded to at most 1 retained SWA-wait anchor
    ///    (`MAX_RETAINED_SWA_WAIT_BLOBS = 1`); a 2nd concurrent SWA-blocked ticket drops
    ///    its decoded buffer (`DeferredForSwa`), never thrashes SSD while blocked, and
    ///    re-reads off-thread once SWA frees up.
    /// 2. Repeated scheduler passes while SWA remains full do ZERO Group 0 prefix installs
    ///    (`state_hit_group0_attempts == 0`) — both during the `swa_retry_after` backoff
    ///    and when the backoff elapses — and land immediately once a peer frees SWA.
    #[cfg(target_os = "macos")]
    #[test]
    fn swa_blocked_parked_restores_bound_host_budget_and_skip_group0_work_during_backoff() {
        use std::sync::Arc;

        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::models::muse_glimmer::model::MuseGlimmerInner;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::models::muse_glimmer::state_disk::{MuseBlobRestore, MuseRestorePhase};
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

        let Some(mut inner) = seeded_inner(2076) else {
            return;
        };
        inner
            .expand_tiny_paged_runtime_with_swa_for_test(128, 64, 1024)
            .unwrap();
        let work = std::env::temp_dir().join(format!(
            "mlx-muse-swa-budget-backoff-{}-{}",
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

        let prompt_a: Vec<u32> = (1..=85).map(|t| (t % 55) as u32 + 1).collect();
        let prompt_b: Vec<u32> = (1..=85).map(|t| ((t * 3 + 7) % 55) as u32 + 1).collect();
        let _ = inner
            .capture_ordinary_anchor_for_test(10, &prompt_a, 80, false)
            .unwrap();
        let _ = inner
            .capture_ordinary_anchor_for_test(11, &prompt_b, 80, false)
            .unwrap();
        assert!(inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10)));
        drop(inner);

        let mut restarted = seeded_inner(2076).unwrap();
        restarted
            .expand_tiny_paged_runtime_with_swa_for_test(128, 7, 1024)
            .unwrap();
        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        restarted.attach_host_budget_to_for_test(Arc::clone(&hc));
        let adopted = restarted
            .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
            .unwrap();
        assert_eq!(adopted, 2);

        let baseline_host = restarted.host_resident_bytes_for_test();
        assert_eq!(hc.registered_pool_bytes(), baseline_host);
        assert_eq!(restarted.retained_restore_bytes_for_test(), 0);
        assert_eq!(restarted.retained_swa_wait_slots_for_test(), 0);
        let baseline_states = restarted.memory_accounts().unwrap().states;

        for (idx, peer_seq) in [1u32, 2, 3].into_iter().enumerate() {
            let peer_toks: Vec<u32> = (0..16u32)
                .map(|t| ((t + (idx as u32 + 1) * 13) % 55) + 1)
                .collect();
            restarted
                .reserve_swa_blocks_for_peer_for_test(peer_seq, &peer_toks)
                .unwrap();
        }
        assert_eq!(
            restarted
                .swa_block_telemetry_for_test()
                .unwrap()
                .free_blocks,
            0
        );

        // Ticket 1 (`seq 30`, `prompt_a`) reads off-thread -> `Ready` is charged into host budget.
        let mut restore_a = match restarted
            .prepare_contended_prefix(30, &prompt_a, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => panic!("expected Waiting for ticket A"),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !MuseGlimmerInner::scheduled_restore_lands(&restore_a) {
            assert!(Instant::now() < deadline);
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(30, &mut restore_a, &mut budget, &prompt_a, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let one_anchor_bytes = restarted.retained_restore_bytes_for_test();
        assert!(one_anchor_bytes > 0);
        assert_eq!(
            hc.registered_pool_bytes(),
            baseline_host + one_anchor_bytes,
            "Ready restore anchor must be charged into CacheLimitCoordinator host pool"
        );
        assert_eq!(
            restarted.host_resident_bytes_for_test(),
            baseline_host + one_anchor_bytes
        );
        assert_eq!(
            restarted.memory_accounts().unwrap().states,
            baseline_states + one_anchor_bytes,
            "Ready restore anchor must be visible in Governor memory_accounts().states"
        );

        // Attempt landing Ticket 1 while peers hold all 6 SWA blocks:
        // claims the 1 retained SWA-wait slot, keeps `Ready`, skips Group 0, and arms backoff.
        restarted.set_active_scheduled_seqs(&[1, 2, 3, 30]);
        assert!(
            restarted
                .land_scheduled_restore(30, &mut restore_a, &prompt_a, &[], false)
                .unwrap()
                .is_none()
        );
        assert!(matches!(restore_a.blob, MuseBlobRestore::Ready { .. }));
        assert_eq!(restarted.retained_swa_wait_slots_for_test(), 1);
        assert_eq!(restarted.state_hit_group0_attempts_for_test(), 0);
        assert!(!MuseGlimmerInner::scheduled_restore_lands(&restore_a));

        // 10 consecutive passes while SWA stays 0 must neither wake nor rebuild Group 0.
        for _ in 0..10 {
            let mut budget = RestoreUploadBudget::unlimited();
            assert!(
                restarted
                    .poll_scheduled_restore(30, &mut restore_a, &mut budget, &prompt_a, &[], false)
                    .unwrap()
                    .is_none()
            );
            assert!(!MuseGlimmerInner::scheduled_restore_lands(&restore_a));
            assert!(
                restarted
                    .land_scheduled_restore(30, &mut restore_a, &prompt_a, &[], false)
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(restarted.state_hit_group0_attempts_for_test(), 0);
        assert_eq!(restarted.state_disk_counters_for_test().async_blob_reads, 1);

        // Even when the 25ms retry backoff expires while SWA is still 0, the SWA pre-check
        // re-arms the backoff without ever rebuilding Group 0!
        restore_a.swa_retry_after = Some(Instant::now() - Duration::from_millis(1));
        assert!(MuseGlimmerInner::scheduled_restore_lands(&restore_a));
        assert!(
            restarted
                .land_scheduled_restore(30, &mut restore_a, &prompt_a, &[], false)
                .unwrap()
                .is_none()
        );
        assert_eq!(restarted.state_hit_group0_attempts_for_test(), 0);
        assert!(!MuseGlimmerInner::scheduled_restore_lands(&restore_a));

        // Ticket 2 (`seq 31`, `prompt_b`) concurrently hits SWA exhaustion while Ticket 1 holds
        // the single retained-anchor slot: Ticket 2 must drop its decoded anchor (`DeferredForSwa`),
        // keeping host-pool bytes capped to 1 anchor and performing zero SSD thrash!
        let mut restore_b = match restarted
            .prepare_contended_prefix(31, &prompt_b, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => panic!("expected Waiting for ticket B"),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !MuseGlimmerInner::scheduled_restore_lands(&restore_b) {
            assert!(Instant::now() < deadline);
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(31, &mut restore_b, &mut budget, &prompt_b, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(restarted.state_disk_counters_for_test().async_blob_reads, 2);
        assert_eq!(
            hc.registered_pool_bytes(),
            baseline_host + 2 * one_anchor_bytes,
            "both Ready blobs are charged into host budget before Ticket 2 parks"
        );

        restarted.set_active_scheduled_seqs(&[1, 2, 3, 30, 31]);
        assert!(
            restarted
                .land_scheduled_restore(31, &mut restore_b, &prompt_b, &[], false)
                .unwrap()
                .is_none()
        );
        assert!(
            matches!(restore_b.blob, MuseBlobRestore::DeferredForSwa { .. }),
            "2nd concurrent SWA-blocked ticket must drop its decoded anchor into DeferredForSwa"
        );
        assert_eq!(restarted.retained_swa_wait_slots_for_test(), 1);
        assert_eq!(
            restarted.retained_restore_bytes_for_test(),
            one_anchor_bytes
        );
        assert_eq!(
            hc.registered_pool_bytes(),
            baseline_host + one_anchor_bytes,
            "host budget must drop immediately back to 1 retained anchor once Ticket 2 defers"
        );
        assert_eq!(restarted.state_hit_group0_attempts_for_test(), 0);

        // Even after Ticket 2's retry backoff elapses while SWA is still 0, Ticket 2 must
        // NOT re-read SSD or touch Group 0!
        restore_b.swa_retry_after = Some(Instant::now() - Duration::from_millis(1));
        assert!(
            restarted
                .land_scheduled_restore(31, &mut restore_b, &prompt_b, &[], false)
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            restore_b.blob,
            MuseBlobRestore::DeferredForSwa { .. }
        ));
        assert_eq!(restarted.state_disk_counters_for_test().async_blob_reads, 2);
        assert_eq!(restarted.state_hit_group0_attempts_for_test(), 0);

        // Peer 3 frees 2 SWA blocks -> Ticket 1 wakes immediately and lands with 0 SSD re-reads,
        // releasing its retained host-budget charge and SWA-wait slot!
        restarted.release_scheduled_cache(3).unwrap();
        restarted.set_active_scheduled_seqs(&[1, 2, 30, 31]);
        let mut wake_budget = RestoreUploadBudget::unlimited();
        let _ = restarted
            .poll_scheduled_restore(30, &mut restore_a, &mut wake_budget, &prompt_a, &[], false)
            .unwrap();
        assert!(MuseGlimmerInner::scheduled_restore_lands(&restore_a));
        let landed_a = restarted
            .land_scheduled_restore(30, &mut restore_a, &prompt_a, &[], false)
            .unwrap()
            .expect("Ticket 1 must land immediately once Peer 3 frees SWA");
        assert_eq!(landed_a.prefix.effective_cached_prefix_len(), 80);
        assert_eq!(restarted.state_hit_group0_attempts_for_test(), 1);
        assert_eq!(restarted.retained_swa_wait_slots_for_test(), 0);
        assert_eq!(restarted.retained_restore_bytes_for_test(), 0);
        assert_eq!(hc.registered_pool_bytes(), baseline_host);
        assert_eq!(restarted.state_disk_counters_for_test().async_blob_reads, 2);

        // Peer 2 frees 2 SWA blocks -> Ticket 2 wakes immediately, starts ONE off-thread blob
        // read (`async_blob_reads == 3`) while PRESERVING its original `swa_wait_since` deadline!
        let orig_b_wait_since = restore_b
            .swa_wait_since
            .expect("Ticket 2 must record original swa_wait_since");
        restarted.release_scheduled_cache(2).unwrap();
        restarted.set_active_scheduled_seqs(&[1, 30, 31]);
        let _ = restarted
            .poll_scheduled_restore(31, &mut restore_b, &mut wake_budget, &prompt_b, &[], false)
            .unwrap();
        assert!(MuseGlimmerInner::scheduled_restore_lands(&restore_b));
        assert!(
            restarted
                .land_scheduled_restore(31, &mut restore_b, &prompt_b, &[], false)
                .unwrap()
                .is_none(),
            "DeferredForSwa ticket must launch off-thread blob read once SWA headroom returns"
        );
        assert_eq!(restarted.state_disk_counters_for_test().async_blob_reads, 3);
        assert_eq!(
            restore_b.swa_wait_since,
            Some(orig_b_wait_since),
            "deferred reread must preserve original swa_wait_since absolute deadline"
        );
        assert_eq!(restore_b.swa_deferred_rereads, 1);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !MuseGlimmerInner::scheduled_restore_lands(&restore_b) {
            assert!(Instant::now() < deadline);
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(31, &mut restore_b, &mut budget, &prompt_b, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(matches!(restore_b.phase, MuseRestorePhase::Landed(_)));
        assert_eq!(
            restore_b.swa_wait_since,
            Some(orig_b_wait_since),
            "original swa_wait_since must remain intact after deferred reread completes"
        );

        // If SWA headroom is snatched again before Ticket 2 lands, re-parking MUST keep the
        // original `swa_wait_since` (never resetting the 30s clock); once expired, it falls
        // back cleanly to cold without rereading SSD!
        let peer4_toks: Vec<u32> = (0..16u32).map(|t| ((t + 51) % 55) + 1).collect();
        restarted
            .reserve_swa_blocks_for_peer_for_test(4, &peer4_toks)
            .unwrap();
        restarted.set_active_scheduled_seqs(&[1, 4, 30, 31]);
        assert!(
            restarted
                .land_scheduled_restore(31, &mut restore_b, &prompt_b, &[], false)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            restore_b.swa_wait_since,
            Some(orig_b_wait_since),
            "re-parking after a deferred reread loses SWA headroom must preserve original deadline"
        );

        // Releasing peer 4 lets Ticket 2 land cleanly with its preserved Ready blob (0 extra SSD reads).
        restarted.release_scheduled_cache(4).unwrap();
        restarted.set_active_scheduled_seqs(&[1, 30, 31]);
        let _ = restarted
            .poll_scheduled_restore(31, &mut restore_b, &mut wake_budget, &prompt_b, &[], false)
            .unwrap();
        assert!(MuseGlimmerInner::scheduled_restore_lands(&restore_b));
        let landed_b = restarted
            .land_scheduled_restore(31, &mut restore_b, &prompt_b, &[], false)
            .unwrap()
            .expect("Ticket 2 must land cleanly with full cached prefix after deferred re-read");
        assert_eq!(landed_b.prefix.effective_cached_prefix_len(), 80);
        assert_eq!(restarted.state_hit_group0_attempts_for_test(), 2);
        assert_eq!(restarted.retained_restore_bytes_for_test(), 0);
        assert_eq!(restarted.retained_swa_wait_slots_for_test(), 0);
        assert_eq!(hc.registered_pool_bytes(), baseline_host);
        assert_eq!(restarted.state_disk_counters_for_test().async_blob_reads, 3);
        assert_eq!(restarted.state_disk_counters_for_test().sync_blob_reads, 0);

        // If a `DeferredForSwa` ticket's original `swa_wait_since` deadline has ALREADY expired
        // when SWA headroom opens up, it must fall back directly to cold with ZERO SSD reread.
        restarted.release_scheduled_cache(30).unwrap();
        restarted.release_scheduled_cache(31).unwrap();
        let mut restore_c = match restarted
            .prepare_contended_prefix(32, &prompt_b, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => panic!("expected Waiting for ticket C"),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !MuseGlimmerInner::scheduled_restore_lands(&restore_c) {
            assert!(Instant::now() < deadline);
            let mut budget = RestoreUploadBudget::unlimited();
            let _ = restarted
                .poll_scheduled_restore(32, &mut restore_c, &mut budget, &prompt_b, &[], false)
                .unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(restarted.state_disk_counters_for_test().async_blob_reads, 4);
        let ready_id = match restore_c.blob {
            MuseBlobRestore::Ready { id, depth, .. } => (id, depth),
            _ => panic!("expected Ready blob for ticket C"),
        };
        // Simulate ticket C already deferred for SWA and past its 30s absolute deadline:
        restore_c.blob = MuseBlobRestore::DeferredForSwa {
            id: ready_id.0,
            depth: ready_id.1,
        };
        restore_c.swa_wait_since = Some(Instant::now() - Duration::from_secs(60));
        restarted.set_active_scheduled_seqs(&[1, 32]);
        let expired_c = restarted
            .land_scheduled_restore(32, &mut restore_c, &prompt_b, &[], false)
            .unwrap()
            .expect("expired DeferredForSwa ticket must fall back directly to cold");
        assert_eq!(expired_c.prefix.effective_cached_prefix_len(), 0);
        assert_eq!(expired_c.prefix.prefix_match_source(), Some("none"));
        assert_eq!(
            restarted.state_disk_counters_for_test().async_blob_reads,
            4,
            "expired DeferredForSwa must NOT launch an SSD reread before falling back to cold"
        );
        assert_eq!(restarted.state_disk_counters_for_test().sync_blob_reads, 0);

        for seq in [1u32, 32] {
            let _ = restarted.release_scheduled_cache(seq);
        }
        let _ = restarted.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(restarted);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn muse_victim_units_and_take_victim_reclaim_swa_tail_extents_and_respect_guards() {
        use mlx_core::engine::governor::ledger::{
            CertainReuse, FreeOutcome, Need, Reserves, TakeRights, UnitKey, VictimQuery,
        };
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledPrefillPass, ScheduledPrefixAdmission,
        };
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::stream::{DeviceType, Stream};

        let Some(mut inner) = seeded_inner(3091) else {
            return;
        };
        inner
            .expand_tiny_paged_runtime_with_swa_for_test(16, 20, 256)
            .unwrap();

        let (swa_free, full_free) = {
            let rt = inner.paged.as_mut().unwrap();
            {
                let full = rt.coordinator.full_adapter_mut();
                full.set_extent_growth(4);
                full.set_extent_runway_blocks(4);
            }
            {
                let swa = rt.coordinator.sliding_adapter_mut().unwrap();
                swa.set_extent_growth(4);
                swa.set_extent_runway_blocks(4);
            }
            let swa_free = rt
                .coordinator
                .sliding_adapter()
                .unwrap()
                .free_extent_bytes(false);
            let full_free = rt.coordinator.full_adapter().free_extent_bytes(false);
            (swa_free, full_free)
        };
        assert!(swa_free > 0, "SWA group must expose free tail extent bytes");
        assert!(
            full_free > 0,
            "Full group must expose free tail extent bytes"
        );

        let query = VictimQuery {
            rights: TakeRights {
                units: true,
                waits_for_writes: false,
                waits_for_landings: false,
                in_use: false,
                certain_reuse: CertainReuse::None,
                reserves: Reserves::NextExtent,
                rebuilt_pools: false,
            },
            need: Need {
                bytes: swa_free + full_free,
                host_refused: false,
                pages: 0,
                kv: true,
            },
        };

        // 1. Both groups contribute to `UnitKey::Extent`.
        let runs = HybridSchedulerBackend::victim_units(&inner, &query, &[]);
        let extent = runs
            .ahead
            .iter()
            .find(|v| v.key == UnitKey::Extent)
            .expect("UnitKey::Extent must be reported in ahead run");
        assert_eq!(
            extent.bytes,
            swa_free + full_free,
            "UnitKey::Extent must sum Group 1 (SWA) + Group 0 (Full) free tail extents"
        );

        // 2. Per-group `growth_hold` excludes only that group's free tail bytes.
        inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .sliding_adapter_mut()
            .unwrap()
            .set_growth_hold(true);
        let runs_swa_held = HybridSchedulerBackend::victim_units(&inner, &query, &[]);
        let extent_swa_held = runs_swa_held
            .ahead
            .iter()
            .find(|v| v.key == UnitKey::Extent)
            .expect("Full group extent should still be reported when only SWA holds growth");
        assert_eq!(extent_swa_held.bytes, full_free);

        inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .full_adapter_mut()
            .set_growth_hold(true);
        let runs_both_held = HybridSchedulerBackend::victim_units(&inner, &query, &[]);
        assert!(
            runs_both_held
                .ahead
                .iter()
                .all(|v| v.key != UnitKey::Extent),
            "UnitKey::Extent must be suppressed when both groups have growth_hold"
        );
        let taken_held = HybridSchedulerBackend::take_victim(&mut inner, &query, extent, &[]);
        assert_eq!(taken_held.now_bytes, 0);

        // Release both holds.
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .sliding_adapter_mut()
                .unwrap()
                .set_growth_hold(false);
            rt.coordinator.full_adapter_mut().set_growth_hold(false);
        }

        // 3. Active mid-step `prefill_runs` suppresses `UnitKey::Extent` in BOTH
        //    `victim_units` and `take_victim`.
        let prefill_prompt: Vec<u32> = (1..=32).collect();
        let prefill_prefix = match inner
            .prepare_scheduled_prefix(7, &prefill_prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        inner.activate_paged_seq(7).unwrap();
        let pass = inner
            .run_scheduled_prefill_pass(
                7,
                &prefill_prompt,
                &prefill_prefix,
                0,
                prefill_prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
                Some(0.0),
            )
            .unwrap();
        assert!(matches!(pass, ScheduledPrefillPass::Paused));
        assert!(inner.has_active_prefill_run_for_test(7));

        let runs_paused = HybridSchedulerBackend::victim_units(&inner, &query, &[]);
        assert!(
            runs_paused.ahead.iter().all(|v| v.key != UnitKey::Extent),
            "active prefill_runs must suppress UnitKey::Extent in victim_units"
        );
        let taken_paused = HybridSchedulerBackend::take_victim(&mut inner, &query, extent, &[]);
        assert_eq!(
            taken_paused.now_bytes, 0,
            "active prefill_runs must block UnitKey::Extent in take_victim"
        );

        // Clean up paused prefill run and sequence so both pools are completely free again.
        inner.release_scheduled_cache(7).unwrap();
        assert!(!inner.has_active_prefill_run_for_test(7));

        // 4. `take_victim(UnitKey::Extent)` reclaims Group 1 (SWA) FIRST, then Group 0 (Full)
        //    for any remaining bytes.
        let mut swa_only_victim = extent.clone();
        swa_only_victim.bytes = swa_free;
        let full_cap_before = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .block_capacity();
        let swa_cap_before = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .sliding_adapter()
            .unwrap()
            .block_capacity();
        let taken_swa =
            HybridSchedulerBackend::take_victim(&mut inner, &query, &swa_only_victim, &[]);
        assert_eq!(taken_swa.outcome, FreeOutcome::Met);
        assert_eq!(taken_swa.now_bytes, swa_free);
        let swa_cap_after = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .sliding_adapter()
            .unwrap()
            .block_capacity();
        let full_cap_after_swa = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .block_capacity();
        assert!(
            swa_cap_after < swa_cap_before,
            "Group 1 (SWA) must shrink first on UnitKey::Extent reclaim"
        );
        assert_eq!(
            full_cap_after_swa, full_cap_before,
            "Group 0 (Full) must remain untouched when SWA tail extents satisfy victim.bytes"
        );

        // Now reclaim remaining Group 0 (Full) tail extents.
        let taken_full = HybridSchedulerBackend::take_victim(&mut inner, &query, extent, &[]);
        assert_eq!(taken_full.outcome, FreeOutcome::Met);
        assert_eq!(taken_full.now_bytes, full_free);
        let full_cap_after = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .block_capacity();
        assert!(
            full_cap_after < full_cap_before,
            "Group 0 (Full) must shrink for remaining bytes after SWA tail is exhausted"
        );
    }

    #[test]
    fn reset_caches_command_vs_prefix_miss_lifecycle() {
        use mlx_core::engine::backend::{ChatBackend, ResetScope};
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(3092) else {
            return;
        };
        inner
            .expand_tiny_paged_runtime_with_swa_for_test(16, 16, 256)
            .unwrap();

        // Populate a live peer (seq 1) and active_scheduled_seqs, plus exclusive_turn_active.
        let peer_tokens: Vec<u32> = (1..=24).collect();
        inner
            .reserve_swa_blocks_for_peer_for_test(1, &peer_tokens)
            .unwrap();
        inner.set_active_scheduled_seqs(&[1]);
        inner.cached_token_history = vec![1, 2, 3, 4];

        // 1. PrefixMiss is lightweight: clears cached_token_history for active_paged_seq
        //    without purging peer 1's live blocks or clearing active_scheduled_seqs.
        ChatBackend::reset_caches(&mut inner, ResetScope::PrefixMiss).unwrap();
        assert!(inner.cached_token_history.is_empty());
        assert_eq!(
            inner.request_token_counts_for_test(1),
            (24, 24),
            "ResetScope::PrefixMiss must leave other peers' paged blocks intact"
        );

        // 2. ResetScope::Command purges all paged blocks on both Group 0 and Group 1.
        ChatBackend::reset_caches(&mut inner, ResetScope::Command).unwrap();
        assert_eq!(inner.request_token_counts_for_test(1), (0, 0));
        let rt = inner.paged.as_ref().unwrap();
        let full_tel = rt.coordinator.full_adapter().block_telemetry().unwrap();
        assert_eq!(full_tel.allocated_blocks, 0);
        assert_eq!(full_tel.free_blocks, full_tel.total_blocks);
        let swa_tel = rt
            .coordinator
            .sliding_adapter()
            .unwrap()
            .block_telemetry()
            .unwrap();
        assert_eq!(swa_tel.free_blocks, swa_tel.total_blocks - 1);
    }

    #[test]
    fn reset_caches_command_fails_closed_on_gpu_sync_failure() {
        use mlx_core::engine::backend::{ChatBackend, ResetScope};
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(3093) else {
            return;
        };
        inner
            .expand_tiny_paged_runtime_with_swa_for_test(16, 16, 256)
            .unwrap();

        let seq_id = 1u32;
        let peer_tokens: Vec<u32> = (1..=24).collect();
        inner
            .reserve_swa_blocks_for_peer_for_test(seq_id, &peer_tokens)
            .unwrap();
        inner.set_active_scheduled_seqs(&[seq_id]);

        let (full_alloc_before, full_free_before, swa_alloc_before, swa_free_before) = {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            let full_tel = full.block_telemetry().unwrap();
            let swa_tel = swa.block_telemetry().unwrap();
            assert!(full_tel.allocated_blocks > 0);
            assert!(swa_tel.allocated_blocks > 0);
            assert!(!full.is_gpu_sync_faulted_for_test());
            assert!(!swa.is_gpu_sync_faulted_for_test());
            (
                full_tel.allocated_blocks,
                full_tel.free_blocks,
                swa_tel.allocated_blocks,
                swa_tel.free_blocks,
            )
        };

        let err = {
            let _fail = mlx_core::array::fail_native_call_at(
                "muse_reset_caches",
                "simulated reset_caches gpu sync failure",
            );
            ChatBackend::reset_caches(&mut inner, ResetScope::Command)
                .expect_err("reset_caches(Command) must fail closed on GPU sync error")
        };
        assert!(
            err.reason
                .contains("simulated reset_caches gpu sync failure"),
            "unexpected error: {}",
            err.reason
        );

        assert_eq!(inner.request_token_counts_for_test(seq_id), (24, 24));
        {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            let full_tel = full.block_telemetry().unwrap();
            let swa_tel = swa.block_telemetry().unwrap();
            assert_eq!(
                full_tel.allocated_blocks, full_alloc_before,
                "Group 0 active blocks must remain allocated on sync failure"
            );
            assert_eq!(
                full_tel.free_blocks, full_free_before,
                "Group 0 active blocks must NOT return to free_blocks on sync failure"
            );
            assert_eq!(
                swa_tel.allocated_blocks, swa_alloc_before,
                "Group 1 active blocks must remain allocated on sync failure"
            );
            assert_eq!(
                swa_tel.free_blocks, swa_free_before,
                "Group 1 active blocks must NOT return to free_blocks on sync failure"
            );
            assert!(
                full.is_gpu_sync_faulted_for_test(),
                "Group 0 adapter must be marked gpu_sync_faulted"
            );
            assert!(
                swa.is_gpu_sync_faulted_for_test(),
                "Group 1 adapter must be marked gpu_sync_faulted"
            );
        }

        // Recovery: once GPU sync succeeds again, a subsequent Command reset purges
        // active blocks and clears the fault latch on both groups.
        ChatBackend::reset_caches(&mut inner, ResetScope::Command).unwrap();
        assert_eq!(inner.request_token_counts_for_test(seq_id), (0, 0));
        {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            assert!(!full.is_gpu_sync_faulted_for_test());
            assert!(!swa.is_gpu_sync_faulted_for_test());
            assert_eq!(full.block_telemetry().unwrap().allocated_blocks, 0);
            let swa_tel = swa.block_telemetry().unwrap();
            assert_eq!(swa_tel.free_blocks, swa_tel.total_blocks - 1);
        }
    }

    #[test]
    fn persistent_last_contended_prefill_window_seeds_fresh_run_and_skips_errors() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let Some(mut inner) = seeded_inner(2056) else {
            return;
        };

        // 1. Recorder rejects short tails (< 256 rows) and invalid values, and accepts >= 256 rows.
        assert_eq!(inner.last_contended_prefill_window_for_test(), None);
        inner.record_contended_prefill_window_for_test(90.0, 255, 4);
        assert_eq!(inner.last_contended_prefill_window_for_test(), None);
        inner.record_contended_prefill_window_for_test(f64::NAN, 256, 4);
        inner.record_contended_prefill_window_for_test(0.0, 256, 4);
        inner.record_contended_prefill_window_for_test(-1.0, 256, 4);
        inner.record_contended_prefill_window_for_test(90.0, 256, 0);
        assert_eq!(inner.last_contended_prefill_window_for_test(), None);
        inner.record_contended_prefill_window_for_test(95.0, 256, 4);
        assert_eq!(
            inner.last_contended_prefill_window_for_test(),
            Some((95.0, 256, 4))
        );
        // Short tails must never overwrite an established full-chunk timing.
        inner.record_contended_prefill_window_for_test(4.0, 32, 4);
        assert_eq!(
            inner.last_contended_prefill_window_for_test(),
            Some((95.0, 256, 4))
        );

        // 2. Live Metal seeding + publishing + fail-closed error preservation.
        #[cfg(target_os = "macos")]
        if mlx_core::accelerator::supports_async_overlap() {
            use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;
            use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_d128_tree_inner;

            let gpu_stream = Stream::default(DeviceType::Gpu);
            let prompt_32: Vec<u32> = (1..=32).map(|t| (t % 55) as u32 + 1).collect();

            // Seed a heavy timing on `inner` and start a brand-new `MusePrefillRun`:
            // Window 0 must inherit the seeded timing and pause immediately at layer 2
            // instead of double-buffering Window 1.
            inner.set_last_contended_prefill_window_for_test(Some((210.0, 32, 1)));
            let seq_seed = 42u32;
            let prefix_seed = match inner
                .prepare_scheduled_prefix(seq_seed, &prompt_32, &[], false, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
            };
            inner.activate_paged_seq(seq_seed).unwrap();
            let step = inner
                .run_scheduled_prefill_pass(
                    seq_seed,
                    &prompt_32,
                    &prefix_seed,
                    0,
                    prompt_32.len(),
                    gpu_stream,
                    true,
                    Some(120.0),
                )
                .unwrap();
            assert!(
                matches!(step, ScheduledPrefillPass::Paused),
                "fresh MusePrefillRun seeded from last_contended_prefill_window must pause at Window 0"
            );
            let (sub_start, sub_end, next_layer, _, _, _) =
                inner.prefill_run_progress_for_test(seq_seed).unwrap();
            assert_eq!(
                (sub_start, sub_end, next_layer),
                (0, 32, 2),
                "seeded fresh run must pause at Window 0 (layer 2 of 4)"
            );
            // The 32-row window (< 256) must not overwrite `last_contended_prefill_window`.
            assert_eq!(
                inner.last_contended_prefill_window_for_test(),
                Some((210.0, 32, 1))
            );
            inner.scheduled_turn_closed(seq_seed);

            // A real >=256-row contended pass publishes measured `(ms, 256, 1)` on `Paused`/`Done`,
            // while a pass returning `Err` must never mutate `last_contended_prefill_window`.
            if let Some(mut d128) = seeded_d128_tree_inner(2057, false, false) {
                let prompt_256: Vec<u32> = (1..=256).map(|t| (t % 55) as u32 + 1).collect();
                let seq_pub = 43u32;
                let prefix_pub = match d128
                    .prepare_scheduled_prefix(seq_pub, &prompt_256, &[], false, 0, 8)
                    .unwrap()
                {
                    ScheduledPrefixAdmission::Ready(p) => p,
                    ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
                };
                d128.activate_paged_seq(seq_pub).unwrap();
                let paused = d128
                    .run_scheduled_prefill_pass(
                        seq_pub,
                        &prompt_256,
                        &prefix_pub,
                        0,
                        prompt_256.len(),
                        gpu_stream,
                        true,
                        Some(0.0),
                    )
                    .unwrap();
                assert!(matches!(paused, ScheduledPrefillPass::Paused));
                let (pub_ms, pub_rows, pub_layers) = d128
                    .last_contended_prefill_window_for_test()
                    .expect("256-row contended pause must publish last_contended_prefill_window");
                assert!(pub_ms.is_finite() && pub_ms > 0.0);
                assert_eq!((pub_rows, pub_layers), (256, 1));
                d128.scheduled_turn_closed(seq_pub);

                // Error path must NEVER publish/overwrite `last_contended_prefill_window`.
                let sentinel = Some((123.45, 256, 4));
                d128.set_last_contended_prefill_window_for_test(sentinel);
                let seq_err = 44u32;
                let prefix_err = match d128
                    .prepare_scheduled_prefix(seq_err, &prompt_256, &[], false, 0, 8)
                    .unwrap()
                {
                    ScheduledPrefixAdmission::Ready(p) => p,
                    ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
                };
                d128.activate_paged_seq(seq_err).unwrap();
                let res = {
                    let _fail = mlx_core::array::fail_native_call_at(
                        "muse_prefill_pass_pause",
                        "simulated contended prefill pause failure",
                    );
                    d128.run_scheduled_prefill_pass(
                        seq_err,
                        &prompt_256,
                        &prefix_err,
                        0,
                        prompt_256.len(),
                        gpu_stream,
                        true,
                        Some(0.0),
                    )
                };
                assert!(res.is_err(), "injected pause fault must fail pass");
                assert_eq!(
                    d128.last_contended_prefill_window_for_test(),
                    sentinel,
                    "failed prefill pass must never overwrite last_contended_prefill_window"
                );
                d128.scheduled_turn_closed(seq_err);
            }
        }
    }

    #[test]
    fn batched_greedy_decode_matches_batched_logits_argmax_single_and_multi_lane() {
        use mlx_core::array::DType;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;

        let (Some(mut ref_inner), Some(mut greedy_inner)) =
            (seeded_inner(2058), seeded_inner(2058))
        else {
            return;
        };
        assert!(HybridSchedulerBackend::supports_greedy_scheduled_decode(
            &greedy_inner
        ));

        let gpu_stream = Stream::default(DeviceType::Gpu);
        let prompt1: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let prompt2: Vec<u32> = vec![15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4];
        let (seq1, seq2) = (50u32, 51u32);

        for inner in [&mut ref_inner, &mut greedy_inner] {
            for (seq, prompt) in [(seq1, &prompt1), (seq2, &prompt2)] {
                let prefix = match inner
                    .prepare_scheduled_prefix(seq, prompt, &[], false, 0, 16)
                    .unwrap()
                {
                    ScheduledPrefixAdmission::Ready(p) => p,
                    ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
                };
                inner.activate_paged_seq(seq).unwrap();
                let logits = inner
                    .run_scheduled_prefill_slice(
                        seq,
                        prompt,
                        &prefix,
                        0,
                        prompt.len(),
                        gpu_stream,
                        true,
                    )
                    .unwrap()
                    .expect("final prefill slice logits");
                logits.eval();
            }
        }

        // 1. Single-row (B = 1) greedy decode parity.
        let ref_logits1 = ref_inner
            .run_paged_decode_step_batched(&[(seq1, 11)])
            .unwrap();
        let ref_ids1 = ref_logits1
            .argmax(-1, Some(false))
            .unwrap()
            .astype(DType::Int32)
            .unwrap();
        ref_ids1.eval();
        let greedy_ids1 = greedy_inner
            .run_paged_decode_step_batched_greedy(&[(seq1, 11)])
            .unwrap();
        greedy_ids1.eval();
        assert_eq!(greedy_ids1.dtype().unwrap(), DType::Int32);
        assert_eq!(greedy_ids1.shape().unwrap().as_ref(), &[1]);
        let got1 = greedy_ids1.to_int32().unwrap();
        let want1 = ref_ids1.to_int32().unwrap();
        assert_eq!(
            got1.as_ref(),
            want1.as_ref(),
            "B=1 run_paged_decode_step_batched_greedy must match logits argmax"
        );
        ref_inner
            .finish_scheduled_decode_batch(&[(seq1, 11)])
            .unwrap();
        greedy_inner
            .finish_scheduled_decode_batch(&[(seq1, 11)])
            .unwrap();

        // 2. Multi-lane (B = 2) greedy decode parity via HybridSchedulerBackend hook.
        let next_tok1 = got1[0] as u32;
        let batch = [(seq1, next_tok1), (seq2, 16)];
        let ref_logits2 =
            HybridSchedulerBackend::run_paged_decode_step_batched(&mut ref_inner, &batch).unwrap();
        let ref_ids2 = ref_logits2
            .argmax(-1, Some(false))
            .unwrap()
            .astype(DType::Int32)
            .unwrap();
        ref_ids2.eval();
        let greedy_ids2 =
            HybridSchedulerBackend::run_scheduled_decode_greedy(&mut greedy_inner, &batch).unwrap();
        greedy_ids2.eval();
        assert_eq!(greedy_ids2.dtype().unwrap(), DType::Int32);
        assert_eq!(greedy_ids2.shape().unwrap().as_ref(), &[2]);
        assert_eq!(
            greedy_ids2.to_int32().unwrap().as_ref(),
            ref_ids2.to_int32().unwrap().as_ref(),
            "B=2 run_scheduled_decode_greedy must match batched logits argmax"
        );
        ref_inner.finish_scheduled_decode_batch(&batch).unwrap();
        greedy_inner.finish_scheduled_decode_batch(&batch).unwrap();

        for inner in [&mut ref_inner, &mut greedy_inner] {
            inner.release_scheduled_cache(seq1).unwrap();
            inner.release_scheduled_cache(seq2).unwrap();
        }
    }
}
