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
        let logits_step = inner
            .paged_decode_step_for_test(seq_id, next_tok)
            .unwrap();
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

        // Non-multiple prompt (6607, bs=16 -> junction=6592) with BP1=2112 under Measured cuts.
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
            vec![6592, 6607]
        );

        // Single whole-prompt Measured slice with BP1=2112 + BP2=5120 hits every boundary in order.
        let bps = [2112u32, 5120u32];
        assert_eq!(
            prefill_sub_boundaries_with_extra(0, 6607, 6607, 16, Some(bps.iter())),
            vec![2112, 4096, 5120, 6592, 6607]
        );

        // Exact block-size multiple (6608, bs=16 -> junction=6608-16=6592 < 6608) leaves >=1 token
        // for final logits instead of capturing at prompt end.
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

        // Verify BP1(16) and junction(40) are durable Ordinary heads while 24 is a Checkpoint.
        assert_eq!(
            inner.state_store_entry_summary_for_test(),
            vec![
                (16, false, true),
                (24, true, false),
                (40, false, true),
            ]
        );

        // Closing the turn clears per-sequence structural breakpoints cleanly.
        inner.scheduled_turn_closed(seq);
        assert!(inner.seq_prefix_breakpoints_for_test(seq).is_empty());

        // Exact block-size multiple edge case: len=32, bs=8 -> junction=24 (NOT 32!).
        let prompt_exact: Vec<u32> = (10..42).map(|t| (t % 55) as u32 + 2).collect();
        let seq_exact = 11u32;
        let prefix_exact = match inner
            .prepare_scheduled_prefix(seq_exact, &prompt_exact, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("cold exact prompt must admit Ready"),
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
            24,
            "exact block-multiple prompt must capture junction = len - block_size (24), not len (32)"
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
            "restart must adopt BP1(16), junction(40), and exact-prompt junction(24) from SSD; got {adopted}"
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
        assert_eq!(inner.resolved_int8_query_from_for_test(Activations::Bf16), None);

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

    #[cfg(target_os = "macos")]
    #[test]
    fn waiting_for_ssd_reads_swa_blob_off_model_thread_for_cold_and_hot_chains() {
        use std::sync::{Arc, Barrier};
        use mlx_core::models::muse_glimmer::model::MuseGlimmerInner;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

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
        use std::sync::{Arc, Barrier};
        use mlx_core::models::muse_glimmer::model::MuseGlimmerInner;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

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
}
