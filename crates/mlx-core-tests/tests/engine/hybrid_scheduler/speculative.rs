pub(super) mod tests {
    use std::collections::{HashMap, VecDeque};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    use mlx_core::array::MxArray;
    use mlx_core::decode_profiler::DecodeProfiler;
    use mlx_core::engine;
    use mlx_core::engine::backend::{
        ChunkSink, DsparkProposal, PagedBackend, PagedPrefix, ResetScope, StreamEmitter,
        ThinkEndResolution, ThinkingSetup,
    };
    use mlx_core::engine::governor::governor::{ClaimHandle, Failure, Governor};
    use mlx_core::engine::governor::ledger::{
        Need, UnitKey as LedgerKey, Victim, VictimQuery, VictimSource,
    };
    use mlx_core::engine::hybrid_scheduler::speculative::{
        TEST_DRAFT_EVAL_COUNT, TEST_DRAFT_EVAL_OVERRIDE, TEST_DRAFT_OVERRIDE,
        TEST_POST_BATCH_PROPOSAL_HOOK, TEST_SOLO_PROPOSAL_HOOK, TEST_VERIFY_EVAL_COUNT,
        collect_proposal_device_arrays,
        thinking_budget_wave_limit_for_test as thinking_budget_wave_limit,
    };
    use mlx_core::engine::hybrid_scheduler::*;
    use mlx_core::engine::penalties::{ReasoningClose, ReasoningTracker};
    use mlx_core::engine::scheduler::{
        PreemptionReplay, Scheduler, SchedulerAction, StepKind, StepPlan, TurnState,
    };
    use mlx_core::engine::types::{ChatConfig, ChatResult};
    use mlx_core::models::gemma4::dspark_decode::tests::{
        seeded_tiny_paged_inner_with_draft, tiny_qwen_tokenizer, tiny_turn_config,
    };
    use mlx_core::stream::{DeviceType, Stream};
    use mlx_core::tokenizer::Qwen3Tokenizer;
    use mlx_core::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
    use napi::bindgen_prelude::{Error, Result};
    use rand::SeedableRng;

    pub(crate) fn request<B: HybridSchedulerBackend>(
        inner: &mut B,
        seq: u32,
        prompt: Vec<u32>,
        speculative: bool,
        cancel: Arc<AtomicBool>,
    ) -> TurnState<ScheduledTurn<B::PrefixState>> {
        request_reusing(inner, seq, prompt, speculative, cancel, false)
    }

    /// [`request`] whose prompt reuses the cache when `reuse`.
    pub(crate) fn request_reusing<B: HybridSchedulerBackend>(
        inner: &mut B,
        seq: u32,
        prompt: Vec<u32>,
        speculative: bool,
        cancel: Arc<AtomicBool>,
        reuse: bool,
    ) -> TurnState<ScheduledTurn<B::PrefixState>> {
        let config = tiny_turn_config(Some(3), 20);
        let params = inner.resolve_params(&config);
        let thinking = inner.thinking_setup(&config);
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], reuse, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(prefix) => prefix,
            _ => unreachable!(),
        };
        // The prompt's own blocks, as its prefill slices' claims book them.
        if let Some(adapter) = inner.paged_adapter_mut() {
            let booked = adapter.current_token_count_for(seq).unwrap_or(0);
            adapter
                .reserve_rows_for(seq, (prompt.len() as u32).saturating_sub(booked))
                .unwrap();
        }
        let (reply, _) = tokio::sync::oneshot::channel();
        let requested_tokens = engine::scheduler::scheduled_materialized_tokens(
            prompt.len() as u32,
            params.max_new_tokens.max(0) as u32,
        );
        let payload = ScheduledTurn::new_for_test(
            format!("owner-{seq}"),
            speculative.then(|| rand::rngs::StdRng::seed_from_u64(u64::from(seq))),
            tiny_qwen_tokenizer(),
            999,
            config,
            params,
            thinking,
            prompt.clone(),
            prefix,
            reuse,
            ScheduledReply::Sync(reply),
            engine::penalties::ReasoningTracker::new(thinking.enabled, thinking.budget, &[]),
            Stream::default(DeviceType::Gpu),
            DecodeProfiler::new("scheduled-test", "Gemma4"),
            requested_tokens,
        );
        let cached = if reuse {
            payload.prefix.effective_cached_prefix_len() as u32
        } else {
            0
        };
        let mut turn =
            TurnState::new(seq, prompt, cached, Vec::new(), Some(cancel), payload).unwrap();
        turn.decode_draft_allowance = if speculative { 3 } else { 0 };
        turn
    }

    fn run(speculate: bool, cancel_first: bool) -> (Vec<(u32, Vec<u32>)>, usize) {
        static AR: std::sync::OnceLock<(Vec<(u32, Vec<u32>)>, usize)> = std::sync::OnceLock::new();
        static SPEC: std::sync::OnceLock<(Vec<(u32, Vec<u32>)>, usize)> =
            std::sync::OnceLock::new();
        match (speculate, cancel_first) {
            (false, false) => AR
                .get_or_init(|| {
                    run_with(
                        seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                        false,
                        false,
                    )
                })
                .clone(),
            (true, false) => SPEC
                .get_or_init(|| {
                    run_with(
                        seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                        true,
                        false,
                    )
                })
                .clone(),
            _ => run_with(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                speculate,
                cancel_first,
            ),
        }
    }

    fn run_with<B: HybridSchedulerBackend>(
        inner: B,
        speculate: bool,
        cancel_first: bool,
    ) -> (Vec<(u32, Vec<u32>)>, usize) {
        run_with_sampling(inner, speculate, cancel_first, false)
    }

    fn run_with_sampling<B: HybridSchedulerBackend>(
        inner: B,
        speculate: bool,
        cancel_first: bool,
        sampled: bool,
    ) -> (Vec<(u32, Vec<u32>)>, usize) {
        run_modes(inner, speculate, cancel_first, sampled, false, false)
    }

    fn run_modes<B: HybridSchedulerBackend>(
        mut inner: B,
        speculate: bool,
        cancel_first: bool,
        sampled: bool,
        adaptive: bool,
        fixed_zero_peer: bool,
    ) -> (Vec<(u32, Vec<u32>)>, usize) {
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut first = request(
            &mut inner,
            41,
            vec![0, 1, 2, 3, 4, 5, 6],
            speculate,
            Arc::clone(&cancel),
        );
        let mut second = request(
            &mut inner,
            42,
            vec![4, 5, 6, 7, 8, 9, 10, 11, 12],
            speculate,
            Arc::new(AtomicBool::new(false)),
        );
        for turn in [&mut first, &mut second] {
            turn.payload.params.mtp_adaptive_depth = adaptive;
        }
        if fixed_zero_peer {
            second.payload.params.mtp_adaptive_depth = false;
            second.decode_draft_allowance = 0;
        }
        if sampled {
            for turn in [&mut first, &mut second] {
                turn.payload
                    .params
                    .sampling_config
                    .as_mut()
                    .unwrap()
                    .temperature = Some(0.8);
                turn.payload.params.repetition_penalty = 1.1;
                turn.payload.params.presence_penalty = 0.2;
                turn.payload.params.frequency_penalty = 0.1;
            }
        }
        scheduler.enqueue_turn(first).unwrap();
        scheduler.enqueue_turn(second).unwrap();
        let mut completed = Vec::new();
        let mut measured_adaptive_wave = false;
        let mut fixed_peer_waves = 0;
        for step in 0..100 {
            if cancel_first && step == 4 {
                cancel.store(true, Ordering::Relaxed);
            }
            let action = scheduler
                .drive_once(&mut HybridStepExecutor::new(&mut inner))
                .unwrap();
            measured_adaptive_wave |= inner
                .scheduled_verification_budget()
                .is_some_and(|policy| policy.has_measurements());
            if let SchedulerAction::Stepped {
                plan,
                completed: turns,
                ..
            } = action
            {
                if fixed_zero_peer
                    && plan
                        .rows
                        .iter()
                        .filter(|row| row.kind == StepKind::Decode)
                        .count()
                        == 2
                    && !turns.iter().any(|turn| turn.seq_id == 42)
                {
                    fixed_peer_waves += 1;
                    assert!(
                        !inner
                            .scheduled_verification_budget()
                            .unwrap()
                            .has_measurements(),
                        "a live zero-cap fixed speculator entered adaptive calibration"
                    );
                }
                for turn in turns {
                    assert!(
                        turn.payload.failure.is_none(),
                        "owner {} failed: {:?}",
                        turn.seq_id,
                        turn.payload.failure
                    );
                    let generated = turn.payload.generated_tokens;
                    let mut expected = turn.payload.prompt_tokens;
                    expected.extend_from_slice(&generated[..generated.len().saturating_sub(1)]);
                    assert_eq!(
                        inner
                            .paged_adapter()
                            .unwrap()
                            .request_tokens_for(turn.seq_id)
                            .unwrap(),
                        expected,
                        "owner {} committed a rejected/final token",
                        turn.seq_id
                    );
                    inner.release_scheduled_speculation(turn.seq_id);
                    completed.push((turn.seq_id, generated));
                }
            }
            if completed.len() == 2 {
                break;
            }
        }
        assert_eq!(completed.len(), 2);
        if adaptive && !fixed_zero_peer {
            assert!(measured_adaptive_wave);
        }
        if fixed_zero_peer {
            assert!(fixed_peer_waves > 0);
        }
        completed.sort_by_key(|(seq, _)| *seq);
        (completed, scheduler.stats().max_batch_occupancy)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn concurrent_dflash_matches_ar_tokens_and_isolates_cancelled_owner() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
        let (ar, _) = run_with(seeded_inner(1908).unwrap(), false, false);
        let (spec, occupancy) = run_with(seeded_inner(1908).unwrap(), true, false);
        assert_eq!(ar, spec);
        assert_eq!(occupancy, 2);
        let (cancelled, _) = run_with(seeded_inner(1908).unwrap(), true, true);
        assert_eq!(cancelled[1], spec[1]);
        assert!(cancelled[0].1.len() < spec[0].1.len());
    }

    /// Two owners cut at a thinking budget of 2 with the end `[13, 14]`; owner
    /// 42 speculates when `speculate_second`.
    fn run_ending(speculate_second: bool) -> Vec<(u32, Vec<u32>)> {
        run_ending_with(speculate_second, &[13, 14]).0
    }

    /// [`run_ending`] with `end`; also owner 42's generated length after each
    /// step.
    fn run_ending_with(speculate_second: bool, end: &[u32]) -> (Vec<(u32, Vec<u32>)>, Vec<usize>) {
        run_ending_stopped(speculate_second, end, None, None, &[])
    }

    /// [`run_ending_with`] with a `max_new_tokens`, an EOS id and extra EOS
    /// ids of its own.
    fn run_ending_stopped(
        speculate_second: bool,
        end: &[u32],
        max_new_tokens: Option<i32>,
        eos: Option<u32>,
        extra: &[u32],
    ) -> (Vec<(u32, Vec<u32>)>, Vec<usize>) {
        let mut inner = seeded_tiny_paged_inner_with_draft(1729).unwrap();
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
        for (seq, prompt, speculate) in [
            (41, vec![0, 1, 2, 3, 4, 5, 6], false),
            (42, vec![4, 5, 6, 7, 8, 9, 10, 11, 12], speculate_second),
        ] {
            let mut turn = request(
                &mut inner,
                seq,
                prompt,
                speculate,
                Arc::new(AtomicBool::new(false)),
            );
            turn.payload.reasoning_tracker =
                engine::penalties::ReasoningTracker::new(true, Some(2), end);
            if let Some(max) = max_new_tokens {
                turn.payload.params.max_new_tokens = max;
            }
            if let Some(eos) = eos {
                turn.payload.eos_id = eos;
            }
            turn.payload.params.extra_eos_ids = extra.to_vec();
            turn.payload.extra_eos_ids = extra.to_vec();
            scheduler.enqueue_turn(turn).unwrap();
        }
        let mut completed = Vec::new();
        let mut lengths = Vec::new();
        for _ in 0..100 {
            if let SchedulerAction::Stepped {
                completed: turns, ..
            } = scheduler
                .drive_once(&mut HybridStepExecutor::new(&mut inner))
                .unwrap()
            {
                for turn in turns {
                    assert!(turn.payload.failure.is_none(), "{:?}", turn.payload.failure);
                    inner.release_scheduled_speculation(turn.seq_id);
                    if turn.seq_id == 42 {
                        lengths.push(turn.payload.generated_tokens.len());
                    }
                    completed.push((turn.seq_id, turn.payload.generated_tokens));
                }
            }
            if let Some(turn) = scheduler.running().iter().find(|turn| turn.seq_id == 42) {
                lengths.push(turn.payload.generated_tokens.len());
            }
            if completed.len() == 2 {
                break;
            }
        }
        completed.sort_by_key(|(seq, _)| *seq);
        (completed, lengths)
    }

    #[test]
    fn scheduled_rows_end_thinking_with_the_whole_close() {
        let ar = run_ending(false);
        let mixed = run_ending(true);
        for (seq, generated) in &ar {
            assert_eq!(&generated[2..4], &[13, 14], "owner {seq}: {generated:?}");
        }
        assert_eq!(ar, mixed, "a speculative row commits the end exactly as AR");
    }

    #[test]
    fn a_scheduled_end_is_drafted() {
        let mut end = vec![13; 8];
        end.push(14);
        let (ar, _) = run_ending_with(false, &end);
        let (mixed, lengths) = run_ending_with(true, &end);
        for (seq, generated) in &ar {
            assert_eq!(
                &generated[2..11],
                end.as_slice(),
                "owner {seq}: {generated:?}"
            );
        }
        assert_eq!(ar, mixed, "a speculative row commits the end exactly as AR");
        let stretch = 2..2 + end.len();
        let mut before = 0;
        let mut steps = 0;
        for &now in &lengths {
            if (before..now).any(|n| stretch.contains(&n)) {
                steps += 1;
            }
            before = now;
        }
        assert!(
            steps <= 1 + (end.len() - 1).div_ceil(4),
            "{steps} steps grew the end: {lengths:?}"
        );
    }

    /// `max_new_tokens` reached inside the end text ends a speculative row
    /// where it ends an AR row.
    #[test]
    fn a_scheduled_end_cut_by_max_new_tokens_matches_ar() {
        let mut end = vec![13; 8];
        end.push(14);
        for inside in [1, 5] {
            let max = Some(2 + inside as i32);
            let (ar, _) = run_ending_stopped(false, &end, max, None, &[]);
            let (mixed, _) = run_ending_stopped(true, &end, max, None, &[]);
            for (seq, generated) in &ar {
                assert_eq!(generated.len(), 2 + inside, "owner {seq}: {generated:?}");
                assert_eq!(&generated[2..], &end[..inside], "owner {seq}");
            }
            assert_eq!(ar, mixed, "inside={inside}");
        }
    }

    /// An EOS, or an extra EOS id, inside the end text stops a speculative
    /// row on it, as it stops an AR row.
    #[test]
    fn a_scheduled_eos_inside_the_end_stops_the_row() {
        let end = [13, 14, 13, 13, 13, 13, 9];
        for (label, eos, extra) in [("eos", Some(14), vec![]), ("extra eos", None, vec![14])] {
            let (ar, _) = run_ending_stopped(false, &end, None, eos, &extra);
            let (mixed, _) = run_ending_stopped(true, &end, None, eos, &extra);
            for (seq, generated) in &ar {
                assert_eq!(
                    &generated[2..],
                    &[13, 14],
                    "{label}: owner {seq}: {generated:?}"
                );
            }
            assert_eq!(ar, mixed, "{label}");
        }
    }

    #[test]
    fn concurrent_dspark_matches_ar_tokens_and_isolates_cancelled_owner() {
        let (ar, _) = run(false, false);
        let (spec, occupancy) = run(true, false);
        assert_eq!(ar, spec, "packed speculative output must match greedy AR");
        assert_eq!(
            occupancy, 2,
            "requests must share real target forward waves"
        );
        let (cancelled, _) = run(true, true);
        assert_eq!(
            cancelled[1], spec[1],
            "cancellation changed the other owner"
        );
        assert!(cancelled[0].1.len() < spec[0].1.len());
    }

    #[test]
    fn adaptive_dspark_calibration_and_fallback_preserve_owner_outputs() {
        let (ar, _) = run(false, false);
        let (adaptive, occupancy) = run_modes(
            seeded_tiny_paged_inner_with_draft(1729).unwrap(),
            true,
            false,
            false,
            true,
            false,
        );
        assert_eq!(occupancy, 2);
        assert_eq!(ar, adaptive);
        let (cancelled, _) = run_modes(
            seeded_tiny_paged_inner_with_draft(1729).unwrap(),
            true,
            true,
            false,
            true,
            false,
        );
        assert_eq!(cancelled[1], adaptive[1]);
        assert!(cancelled[0].1.len() < adaptive[0].1.len());
    }

    #[test]
    fn a_zero_draft_fixed_peer_cannot_enter_adaptive_fallback() {
        let (ar, _) = run(false, false);
        let (mixed, occupancy) = run_modes(
            seeded_tiny_paged_inner_with_draft(1729).unwrap(),
            true,
            false,
            false,
            true,
            true,
        );
        assert_eq!(occupancy, 2);
        assert_eq!(ar, mixed);
    }

    #[test]
    fn invalid_speculative_prefill_mass_fails_before_recording_a_sentinel_token() {
        let mut inner = seeded_tiny_paged_inner_with_draft(1729).unwrap();
        let poisoned = inner
            .embed_tokens
            .get_weight()
            .mul_scalar(f64::NAN)
            .unwrap();
        inner.lm_head = Some(
            mlx_core::models::gemma4::quantized_linear::LinearProj::Standard(
                mlx_core::nn::Linear::from_weights(&poisoned, None).unwrap(),
            ),
        );
        let mut turn = request(
            &mut inner,
            41,
            vec![0, 1, 2, 3, 4, 5, 6],
            true,
            Arc::new(AtomicBool::new(false)),
        );
        turn.payload
            .params
            .sampling_config
            .as_mut()
            .unwrap()
            .temperature = Some(0.8);
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
        scheduler.enqueue_turn(turn).unwrap();
        let SchedulerAction::Stepped { completed, .. } = scheduler
            .drive_once(&mut HybridStepExecutor::new(&mut inner))
            .unwrap()
        else {
            panic!("expected failed prefill step");
        };
        assert_eq!(completed.len(), 1);
        let turn = &completed[0];
        assert!(
            turn.payload
                .failure
                .as_ref()
                .unwrap()
                .reason
                .contains("valid probability mass")
        );
        assert!(turn.payload.generated_tokens.is_empty());
        assert!(!turn.token_history.contains(&u32::MAX));
        assert!(
            !inner
                .paged_adapter()
                .unwrap()
                .request_tokens_for(41)
                .unwrap()
                .contains(&u32::MAX)
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sampled_dspark_and_dflash_keep_per_owner_rng_and_committed_history() {
        fn check<B: HybridSchedulerBackend>(build: impl Fn() -> B) {
            let (complete, occupancy) = run_with_sampling(build(), true, false, true);
            assert_eq!(occupancy, 2);
            let (cancelled, _) = run_with_sampling(build(), true, true, true);
            assert_eq!(
                cancelled[1], complete[1],
                "cancellation changed the peer's sampled trajectory"
            );
            assert!(cancelled[0].1.len() < complete[0].1.len());
        }
        check(|| seeded_tiny_paged_inner_with_draft(1729).unwrap());
        check(|| {
            mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner(1908)
                .unwrap()
        });
    }
    #[test]
    fn native_mtp_scheduler_commits_owner_history_and_isolates_cancellation() {
        if mlx_core::test_support::paged_prefill_unsupported(
            "native_mtp_scheduler_commits_owner_history_and_isolates_cancellation",
        ) {
            return;
        }
        fn check<B: HybridSchedulerBackend>(build: impl Fn() -> B) {
            let (ar, _) = run_with(build(), false, false);
            let (spec, occupancy) = run_with(build(), true, false);
            assert_eq!(occupancy, 2);
            assert_eq!(
                spec, ar,
                "greedy native MTP differs from AR on tiny fixture"
            );
            let (cancelled, _) = run_with_sampling(build(), true, true, false);
            assert_eq!(
                cancelled[1], spec[1],
                "cancellation changed native MTP peer"
            );
            assert!(cancelled[0].1.len() < spec[0].1.len());
            let (complete, _) = run_with_sampling(build(), true, false, true);
            let (cancelled, _) = run_with_sampling(build(), true, true, true);
            assert_eq!(
                cancelled[1], complete[1],
                "cancellation changed native MTP peer"
            );
            assert!(cancelled[0].1.len() < complete[0].1.len());
        }
        check(|| mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_inner(8107));
        check(|| mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_moe_inner(8107));
    }

    /// A native error at the greedy verify eval fails the speculative row with
    /// MLX's text instead of the per-row acceptance reading what the failed
    /// command wrote. Mutation F1_VERIFY_GREEDY (the eval's error is ignored)
    /// → red.
    #[test]
    fn a_native_error_at_the_greedy_verify_fails_the_row() {
        if mlx_core::test_support::paged_prefill_unsupported(
            "a_native_error_at_the_greedy_verify_fails_the_row",
        ) {
            return;
        }
        const OOM: &str = "[malloc] Unable to allocate 1073741824 bytes.";
        let mut inner = mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_inner(8107);
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
        let turn = request(
            &mut inner,
            41,
            vec![0, 1, 2, 3, 4, 5, 6],
            true,
            Arc::new(AtomicBool::new(false)),
        );
        scheduler.enqueue_turn(turn).unwrap();
        let _armed = mlx_core::array::fail_native_call_at("scheduled_verify_greedy", OOM);
        let mut failure = None;
        for _ in 0..100 {
            let action = scheduler
                .drive_once(&mut HybridStepExecutor::new(&mut inner))
                .unwrap();
            if let SchedulerAction::Stepped { completed, .. } = action
                && let Some(turn) = completed.into_iter().next()
            {
                failure = Some(turn.payload.failure);
                break;
            }
        }
        let Some(Some(error)) = failure else {
            panic!("the native error fails the row: {failure:?}");
        };
        assert_eq!(
            error.reason,
            format!(
                "MLX eval failed in scheduled_verify_greedy while materializing 1 arrays: {OOM}"
            )
        );
    }

    #[test]
    fn cached_speculative_starts_and_preemption_replay_keep_scheduled_ar() {
        if mlx_core::test_support::paged_prefill_unsupported(
            "cached_speculative_starts_and_preemption_replay_keep_scheduled_ar",
        ) {
            return;
        }
        use mlx_core::models::qwen3_5::scheduled_mtp::ScheduledMtpTarget;

        fn check<B: HybridSchedulerBackend>(
            mut inner: B,
            replay: bool,
            has_draft_owner: impl Fn(&B, u32) -> bool,
        ) {
            let source = (0..12).chain([15; 4]).collect::<Vec<u32>>();
            let mut warm = request(
                &mut inner,
                41,
                source.clone(),
                true,
                Arc::new(AtomicBool::new(false)),
            );
            // Replay must also discard a draft owner from the earlier wave.
            if replay {
                assert!(inner.begin_scheduled_speculation(41, 0).unwrap());
                assert!(has_draft_owner(&inner, 41));
            }
            // Materialize a target prefix as after a warm/SSD hit or replay.
            // Keep the remaining suffix split across chunks.
            if let Some(logits) = inner
                .run_scheduled_prefill_slice(
                    41,
                    &source,
                    &warm.payload.prefix,
                    0,
                    8,
                    warm.payload.generation_stream,
                    true,
                )
                .unwrap()
            {
                logits.eval();
            }
            warm.payload.prefix = inner.build_scheduled_prefix(
                &warm.payload.prefix,
                8,
                source.len() - 8,
                source.clone(),
                false,
            );
            warm.num_computed_tokens = 8;
            warm.pinned_prefill_breaks = vec![12, 16];
            warm.recurrent_state_bytes =
                inner.recurrent_state_bytes() + inner.scheduled_draft_state_bytes(36);
            if replay {
                // The final generated token was already emitted before
                // preemption but has not yet been materialized into KV.
                warm.payload.prompt_tokens.truncate(12);
                warm.payload.generated_tokens = vec![15; 5];
                warm.payload.pending_token_emitted = true;
                warm.token_history.push(15);
                warm.num_tokens += 1;
                warm.payload.preemption_replay = Some(PreemptionReplay {
                    tokens: source,
                    cached_prefix: 8,
                    suppress_sample: true,
                });
            }
            let peer = request(
                &mut inner,
                42,
                vec![4, 5, 6, 7, 8, 9, 10, 11, 12],
                true,
                Arc::new(AtomicBool::new(false)),
            );
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            scheduler.enqueue_turn(warm).unwrap();
            scheduler.enqueue_turn(peer).unwrap();
            let mut completed = 0;
            for _ in 0..100 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap();
                assert!(
                    !has_draft_owner(&inner, 41),
                    "{} cached target prefix must not create an unseeded draft owner",
                    B::SCHEDULER_NAME
                );
                if let SchedulerAction::Stepped {
                    completed: turns, ..
                } = action
                {
                    for turn in turns {
                        assert!(turn.payload.failure.is_none(), "{:?}", turn.payload.failure);
                        let mut expected = turn.payload.prompt_tokens.clone();
                        let generated = &turn.payload.generated_tokens;
                        assert_eq!(generated.len(), 20);
                        expected.extend_from_slice(&generated[..generated.len() - 1]);
                        assert_eq!(
                            inner
                                .paged_adapter()
                                .unwrap()
                                .request_tokens_for(turn.seq_id)
                                .unwrap(),
                            expected,
                            "fallback duplicated a pending token or lost committed history"
                        );
                        if turn.seq_id == 41 {
                            assert!(turn.payload.scheduled_speculation.is_none());
                            assert_eq!(turn.decode_draft_allowance, 0);
                            assert_eq!(turn.recurrent_state_bytes, inner.recurrent_state_bytes());
                        } else {
                            assert!(turn.payload.scheduled_speculation.is_some());
                        }
                        inner.release_scheduled_speculation(turn.seq_id);
                        completed += 1;
                    }
                }
                if completed == 2 {
                    break;
                }
            }
            assert_eq!(completed, 2);
            assert_eq!(scheduler.stats().max_batch_occupancy, 2);
        }
        for replay in [false, true] {
            check(
                mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_inner(8107),
                replay,
                |inner, seq| inner.mtp_state().owners.contains_key(&seq),
            );
            check(
                mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_moe_inner(8107),
                replay,
                |inner, seq| inner.mtp_state().owners.contains_key(&seq),
            );
            check(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                replay,
                |inner, seq| inner.scheduled_dspark_states.contains_key(&seq),
            );
            check(
                mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner(1908)
                    .unwrap(),
                replay,
                |inner, seq| inner.has_scheduled_dflash_state(seq),
            );
        }
    }

    struct EmitClock {
        inner: Box<dyn StreamEmitter>,
        first_emit_done: Arc<std::sync::Mutex<Option<Instant>>>,
    }

    impl StreamEmitter for EmitClock {
        fn on_token_id(
            &mut self,
            token_id: u32,
            token_text: &str,
            is_reasoning: bool,
            include_reasoning: bool,
            sink: &dyn ChunkSink,
        ) {
            self.inner
                .on_token_id(token_id, token_text, is_reasoning, include_reasoning, sink);
            self.first_emit_done
                .lock()
                .unwrap()
                .get_or_insert_with(Instant::now);
        }

        fn on_token_text(
            &mut self,
            token_text: &str,
            is_reasoning: bool,
            include_reasoning: bool,
            sink: &dyn ChunkSink,
        ) {
            self.inner
                .on_token_text(token_text, is_reasoning, include_reasoning, sink);
        }

        fn on_residual(
            &mut self,
            residual: &str,
            is_reasoning: bool,
            include_reasoning: bool,
            sink: &dyn ChunkSink,
        ) {
            self.inner
                .on_residual(residual, is_reasoning, include_reasoning, sink);
        }

        fn finish(&mut self, result: &ChatResult, sink: &dyn ChunkSink) {
            self.inner.finish(result, sink);
        }
    }

    /// The reported TTFT must cover the first token's delivery to the
    /// stream, not only its sample: the prefill-sampled token is emitted one
    /// decode forward later, on both the AR and the speculative seed paths.
    ///
    /// MUTATION: stamp `first_token_instant` right after `sampled.eval()` in
    /// `execute_prefill` (the pre-fix site) and drop the stamp in
    /// `finish_decode_row` — both arms fail: the stamp precedes the emit.
    #[test]
    fn reported_ttft_is_not_earlier_than_the_first_streamed_token() {
        for speculate in [false, true] {
            let mut inner = seeded_tiny_paged_inner_with_draft(1729).unwrap();
            let mut turn = request(
                &mut inner,
                41,
                vec![0, 1, 2, 3, 4, 5, 6],
                speculate,
                Arc::new(AtomicBool::new(false)),
            );
            let (stream_tx, mut stream_rx) = mlx_core::model_thread::stream_channel(64);
            let first_emit_done = Arc::new(std::sync::Mutex::new(None));
            turn.payload.response = ScheduledReply::Stream(stream_tx);
            turn.payload.emitter = Some(Box::new(EmitClock {
                inner: Box::new(engine::backend::DefaultStreamEmitter),
                first_emit_done: Arc::clone(&first_emit_done),
            }));
            turn.payload.params.include_reasoning = true;
            assert!(turn.payload.params.report_performance);
            let generation_start = Instant::now();
            turn.payload.generation_start = Some(generation_start);
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            scheduler.enqueue_turn(turn).unwrap();
            let mut finished = None;
            for _ in 0..100 {
                if let SchedulerAction::Stepped { mut completed, .. } = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap()
                    && let Some(turn) = completed.pop()
                {
                    finished = Some(turn);
                    break;
                }
            }
            let turn = finished.expect("the turn completes");
            assert!(turn.payload.failure.is_none(), "{:?}", turn.payload.failure);
            assert!(
                turn.payload.generated_tokens.len() > 1,
                "speculate={speculate}: the turn must decode past its first token"
            );
            assert!(
                stream_rx.try_recv().is_ok_and(|chunk| chunk.is_ok()),
                "speculate={speculate}: the first token reached the stream"
            );
            let emitted = first_emit_done
                .lock()
                .unwrap()
                .expect("the first token was emitted");
            let stamped = turn
                .payload
                .first_token_instant
                .expect("report_performance stamps the first token");
            assert!(
                stamped >= emitted,
                "speculate={speculate}: TTFT stamped {:?} before the first emit",
                emitted.duration_since(stamped)
            );
            let metrics = engine::finalize::compute_performance_metrics(
                turn.payload.generation_start,
                turn.payload.first_token_instant,
                turn.payload.prompt_tokens.len(),
                turn.payload.generated_tokens.len(),
            )
            .unwrap();
            let emitted_ms = emitted.duration_since(generation_start).as_secs_f64() * 1000.0;
            assert!(
                metrics.ttft_ms >= emitted_ms,
                "speculate={speculate}: reported ttft {} ms < first emit {} ms",
                metrics.ttft_ms,
                emitted_ms
            );
        }
    }

    /// A speculative decode row's draft-state growth is a bytes claim under
    /// its request's claim (Splash: state is an allocation of bytes, never
    /// of pool pages): with room one byte short of the growth it is denied
    /// with the growth's bytes and no blocks, though the pool has free
    /// blocks; for a bytes need the idle owner's parked row is a unit and
    /// its blocks are not, for a blocks need its blocks are.
    /// Mutation D1: the draft need counts the pool's free blocks → red (the
    /// row is granted).
    #[test]
    fn draft_state_is_a_bytes_claim() {
        use crate::hybrid_scheduler::tests::mtp_step_state_with;
        use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, model, stats};
        use mlx_core::engine::governor::ledger::TakeRights;
        let Some((mut state, _)) = mtp_step_state_with(64, 64) else {
            return;
        };
        let cancel = Arc::new(AtomicBool::new(false));
        drop(request(
            &mut state.inner,
            2,
            (0..40).map(|token| 500 + token).collect(),
            false,
            Arc::clone(&cancel),
        ));
        state.owner_sequences.insert("idle".into(), 2);
        let mut turn = request(
            &mut state.inner,
            1,
            (0..40).map(|token| token % 16).collect(),
            true,
            cancel,
        );
        turn.num_computed_tokens = 40;
        turn.token_history.push(3);
        turn.num_tokens = 41;
        let growth = state.inner.scheduled_draft_state_held_bytes(44)
            - state.inner.scheduled_draft_state_held_bytes(40);
        assert!(growth > 0);
        let io = FakeIo::new(
            stats(0),
            host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
        );
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
        state.inner.memory_registration = Some(
            governor
                .register_model(model(growth - 1, 0))
                .expect("register"),
        );
        {
            let units = SchedUnits {
                state: &mut state,
                claimant: 1,
                kept: &[],
            };
            let query = |need: Need| VictimQuery {
                rights: TakeRights {
                    units: true,
                    certain_reuse: mlx_core::engine::governor::ledger::CertainReuse::All,
                    ..TakeRights::default()
                },
                need,
            };
            let owner = |units: Vec<Victim>| {
                units
                    .into_iter()
                    .find(|unit| unit.key == LedgerKey::Owner(2))
                    .expect("the idle owner is a unit")
            };
            let bytes = owner(units.units(&query(Need {
                bytes: growth,
                ..Need::default()
            })));
            assert!(bytes.bytes > 0);
            assert_eq!(bytes.pages, 0);
            let pages = owner(units.units(&query(Need {
                pages: 1,
                kv: true,
                ..Need::default()
            })));
            assert!(pages.pages > 0);
        }
        state.scheduler.reinstate_running(turn);
        let plan = StepPlan {
            global_step: 0,
            rows: vec![engine::scheduler::StepRow {
                seq_id: 1,
                kind: StepKind::Decode,
                token_start: 40,
                num_tokens: 4,
                cancel_snapshot: false,
            }],
            contended: false,
            leader_cut: None,
            prefill_pass_ms: None,
        };
        let claims = state.claim_rows_in_order(&plan);
        let denial = claims.grants[0].expect("the draft growth is refused");
        assert_eq!(denial.failure, Some(Failure::EngineBudget));
        assert!(denial.blocks.is_none());
        let claim = state
            .scheduler
            .running_turn_mut(1)
            .and_then(|turn| turn.payload.claim.as_ref().map(ClaimHandle::id))
            .expect("the row's claim");
        let refusal = governor.ledger(|ledger| ledger.claim(claim).map(|state| state.refusal));
        assert_eq!(refusal.map(|need| need.bytes), Some(growth));
    }

    /// An MTP prefill slice grows the draft K/V of its rows (Splash
    /// `Engine::growLane` claims a lane's state to its work end for every
    /// row): with room one byte short of that growth the slice is denied
    /// with its bytes and no blocks, though its KV rows are booked.
    /// Mutation MP1: only decode rows claim draft state → red (the slice
    /// is granted).
    #[test]
    fn an_mtp_prefill_slice_claims_its_draft_growth() {
        use crate::hybrid_scheduler::tests::mtp_step_state_with;
        use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, model, stats};
        let Some((mut state, _)) = mtp_step_state_with(64, 64) else {
            return;
        };
        let turn = request(
            &mut state.inner,
            1,
            (0..40).map(|token| token % 16).collect(),
            true,
            Arc::new(AtomicBool::new(false)),
        );
        let growth = state.inner.scheduled_draft_state_held_bytes(16)
            - state.inner.scheduled_draft_state_held_bytes(0);
        assert!(growth > 0);
        let io = FakeIo::new(
            stats(0),
            host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
        );
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
        state.inner.memory_registration = Some(
            governor
                .register_model(model(growth - 1, 0))
                .expect("register"),
        );
        state.scheduler.reinstate_running(turn);
        let plan = StepPlan {
            global_step: 0,
            rows: vec![engine::scheduler::StepRow {
                seq_id: 1,
                kind: StepKind::Prefill,
                token_start: 0,
                num_tokens: 16,
                cancel_snapshot: false,
            }],
            contended: false,
            leader_cut: None,
            prefill_pass_ms: None,
        };
        let claims = state.claim_rows_in_order(&plan);
        let denial = claims.grants[0].expect("the draft growth is refused");
        assert_eq!(denial.failure, Some(Failure::EngineBudget));
        assert!(denial.blocks.is_none());
        let claim = state
            .scheduler
            .running_turn_mut(1)
            .and_then(|turn| turn.payload.claim.as_ref().map(ClaimHandle::id))
            .expect("the row's claim");
        let refusal = governor.ledger(|ledger| ledger.claim(claim).map(|state| state.refusal));
        assert_eq!(refusal.map(|need| need.bytes), Some(growth));
    }

    /// Pre-verify per-row validation isolates a single lane whose target
    /// frontier is mismatched so ONLY that lane fails while its healthy peer in
    /// the same 2-lane speculative wave completes normally with exact output.
    #[test]
    fn mismatched_frontier_row_fails_in_isolation_without_killing_healthy_peer() {
        let (baseline, _) = run(true, false);
        let mut inner = seeded_tiny_paged_inner_with_draft(1729).unwrap();
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
        let first = request(
            &mut inner,
            41,
            vec![0, 1, 2, 3, 4, 5, 6],
            true,
            Arc::new(AtomicBool::new(false)),
        );
        let second = request(
            &mut inner,
            42,
            vec![4, 5, 6, 7, 8, 9, 10, 11, 12],
            true,
            Arc::new(AtomicBool::new(false)),
        );
        scheduler.enqueue_turn(first).unwrap();
        scheduler.enqueue_turn(second).unwrap();

        let _guard = mlx_core::engine::hybrid_scheduler::set_test_validate_scheduled_verify_row(
            Arc::new(|adapter, row| {
                let frontier = adapter
                    .and_then(|a| a.current_token_count_for(row.seq_id))
                    .ok_or_else(|| {
                        Error::from_reason("scheduled verifier has no target frontier")
                    })?;
                if u64::from(frontier) != u64::from(row.first_position) {
                    return Err(Error::from_reason(
                        "scheduled verifier target frontier mismatch",
                    ));
                }
                Ok(())
            }),
        );

        let mut injected = false;
        let mut lane_41_failure = None;
        let mut lane_42_tokens = None;
        for _ in 0..100 {
            // Once both lanes have finished prefill and are ready to enter a
            // 2-lane decode verify wave, desync ONLY lane 41's target frontier.
            if !injected
                && scheduler.running().len() == 2
                && scheduler
                    .running()
                    .iter()
                    .all(|t| t.num_computed_tokens >= t.payload.prompt_tokens.len() as u32)
            {
                inner
                    .paged_adapter_mut()
                    .unwrap()
                    .rollback_last_tokens_for(41, 1)
                    .unwrap();
                injected = true;
            }
            let action = scheduler
                .drive_once(&mut HybridStepExecutor::new(&mut inner))
                .unwrap();
            if let SchedulerAction::Stepped { completed, .. } = action {
                for turn in completed {
                    inner.release_scheduled_speculation(turn.seq_id);
                    if turn.seq_id == 41 {
                        lane_41_failure = turn.payload.failure;
                    } else if turn.seq_id == 42 {
                        assert!(
                            turn.payload.failure.is_none(),
                            "healthy peer lane 42 must not fail: {:?}",
                            turn.payload.failure
                        );
                        lane_42_tokens = Some(turn.payload.generated_tokens);
                    }
                }
            }
            if lane_41_failure.is_some() && lane_42_tokens.is_some() {
                break;
            }
        }
        assert!(injected, "both lanes must reach decode wave");
        let err = lane_41_failure.expect("mismatched lane 41 must fail");
        assert!(
            err.reason
                .contains("scheduled verifier target frontier mismatch"),
            "unexpected lane 41 error: {}",
            err.reason
        );
        assert_eq!(
            lane_42_tokens.expect("healthy peer lane 42 must finish"),
            baseline[1].1,
            "healthy peer lane 42 output must match baseline exactly"
        );
    }

    struct DynamicThinkTestGuards;
    impl Drop for DynamicThinkTestGuards {
        fn drop(&mut self) {
            TEST_DRAFT_OVERRIDE.with(|slot| *slot.borrow_mut() = None);
        }
    }

    /// Drive a single request (greedy) with optional dynamic open-token thinking
    /// setup and optional wave-1 draft override, returning `(generated, per_wave_lens, outcome)`.
    fn run_single_dynamic_thinking(
        prompt: Vec<u32>,
        speculate: bool,
        budget: Option<i32>,
        close: Option<ThinkEndResolution>,
        draft_allowance: usize,
        max_new_tokens: i32,
        wave1_drafts: Option<Vec<i32>>,
    ) -> (Vec<u32>, Vec<usize>, engine::penalties::ReasoningOutcome) {
        let _guards = DynamicThinkTestGuards;
        if let Some(drafts) = wave1_drafts {
            let mut fired = false;
            TEST_DRAFT_OVERRIDE.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |_seq, _anchor, cap| {
                    if fired {
                        return None;
                    }
                    fired = true;
                    Some(drafts[..drafts.len().min(cap)].to_vec())
                }));
            });
        }

        let mut inner = seeded_tiny_paged_inner_with_draft(1729).unwrap();
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 16).unwrap();
        let mut turn = request(
            &mut inner,
            41,
            prompt,
            speculate,
            Arc::new(AtomicBool::new(false)),
        );
        turn.payload.params.max_new_tokens = max_new_tokens;
        turn.decode_draft_allowance = if speculate { draft_allowance as u32 } else { 0 };
        if let Some(ref close) = close {
            turn.payload.thinking = ThinkingSetup {
                enabled: true,
                budget,
                cycle_guard: false,
            };
            turn.payload.reasoning_tracker =
                ReasoningTracker::from_setup(&turn.payload.thinking, close);
            turn.payload.last_is_reasoning = false;
        }
        scheduler.enqueue_turn(turn).unwrap();

        let mut wave_lens = Vec::new();
        let mut prev_len = 0usize;
        let mut finished: Option<(Vec<u32>, engine::penalties::ReasoningOutcome)> = None;
        for _ in 0..100 {
            let action = scheduler
                .drive_once(&mut HybridStepExecutor::new(&mut inner))
                .unwrap();
            if let SchedulerAction::Stepped { completed, .. } = action {
                for turn in completed {
                    assert!(
                        turn.payload.failure.is_none(),
                        "owner {} failed: {:?}",
                        turn.seq_id,
                        turn.payload.failure
                    );
                    let generated = turn.payload.generated_tokens;
                    if generated.len() > prev_len {
                        wave_lens.push(generated.len() - prev_len);
                        prev_len = generated.len();
                    }
                    let mut expected = turn.payload.prompt_tokens;
                    expected.extend_from_slice(&generated[..generated.len().saturating_sub(1)]);
                    assert_eq!(
                        inner
                            .paged_adapter()
                            .unwrap()
                            .request_tokens_for(turn.seq_id)
                            .unwrap(),
                        expected,
                        "KV/request history must match committed tokens after wave rollback"
                    );
                    let outcome = turn.payload.reasoning_tracker.outcome();
                    inner.release_scheduled_speculation(turn.seq_id);
                    finished = Some((generated, outcome));
                }
            }
            if let Some(running_turn) = scheduler.running().iter().find(|t| t.seq_id == 41) {
                let len = running_turn.payload.generated_tokens.len();
                if len > prev_len {
                    wave_lens.push(len - prev_len);
                    prev_len = len;
                }
            }
            if finished.is_some() {
                break;
            }
        }
        let (generated, outcome) = finished.expect("single turn must finish");
        (generated, wave_lens, outcome)
    }

    /// Find a deterministic prompt whose greedy baseline produces a fresh token
    /// at index `open_idx` (`1 <= open_idx <= 2`) that did NOT appear in
    /// `baseline[..open_idx]`, so the seed emitted from prefill (`baseline[0]`)
    /// leaves the turn outside thinking and Wave 1 dynamically opens thinking.
    fn pick_dynamic_open_baseline(max_new: i32) -> (Vec<u32>, Vec<u32>, usize) {
        let candidates = [
            vec![0, 1, 2, 3, 4, 5, 6],
            vec![4, 5, 6, 7, 8, 9, 10, 11, 12],
            vec![1, 3, 5, 7, 2, 4, 6],
            vec![6, 5, 4, 3, 2, 1, 0],
            vec![2, 0, 4, 1, 6, 3, 5],
        ];
        for prompt in candidates {
            let (baseline, _, _) =
                run_single_dynamic_thinking(prompt.clone(), false, None, None, 0, max_new, None);
            if let Some(open_idx) = (1..=2)
                .find(|&idx| idx < baseline.len() && !baseline[..idx].contains(&baseline[idx]))
            {
                return (prompt, baseline, open_idx);
            }
        }
        panic!("no candidate prompt produced a fresh dynamic open token in Wave 1");
    }

    /// Zero-budget open-token suppression: when `budget == Some(0)` on a dynamic
    /// open-token turn, `open_id` is masked to `-INFINITY` in target logits so
    /// neither AR nor speculative decoding emits `open_id` (preventing the
    /// `<|message_model|><|content_thinking|><|end_message|>` loop), while
    /// preserving exact speculative-vs-AR parity and zero reasoning tokens.
    #[test]
    fn dynamic_open_zero_budget_speculative_wave_never_commits_thought_tokens() {
        let (prompt, baseline, open_idx) = pick_dynamic_open_baseline(10);
        assert!(baseline.len() >= open_idx + 5);
        let open_id = baseline[open_idx];
        let close_ids: Vec<u32> = (0..16u32)
            .filter(|t| !baseline[..open_idx + 5].contains(t))
            .take(2)
            .collect();
        assert_eq!(
            close_ids.len(),
            2,
            "tiny vocab must have 2 unused close ids"
        );
        let close = ThinkEndResolution::with_open_token(open_id, Arc::from(close_ids.as_slice()));

        let (ar_tokens, _, ar_outcome) = run_single_dynamic_thinking(
            prompt.clone(),
            false,
            Some(0),
            Some(close.clone()),
            0,
            10,
            None,
        );
        // Prefill produces seed `baseline[0]` (outside thinking); Wave 1 drafts
        // `[baseline[1], ..., open_id, t1, t2, t3]`. Masking `open_id` to -inf
        // forces both AR and speculative verify to reject `open_id` cleanly.
        let draft_len = open_idx + 3;
        let wave1_drafts: Vec<i32> = baseline[1..1 + draft_len]
            .iter()
            .map(|&t| t as i32)
            .collect();
        let (spec_tokens, _wave_lens, spec_outcome) = run_single_dynamic_thinking(
            prompt,
            true,
            Some(0),
            Some(close),
            draft_len,
            10,
            Some(wave1_drafts),
        );

        assert_eq!(
            spec_tokens, ar_tokens,
            "speculative output must match greedy AR with open_id masked under budget=0"
        );
        assert!(
            !spec_tokens.contains(&open_id) && !ar_tokens.contains(&open_id),
            "budget=0 logit masking must prevent open_id ({open_id}) from ever being emitted: spec={spec_tokens:?} ar={ar_tokens:?}"
        );
        assert_ne!(
            spec_tokens[open_idx], open_id,
            "position {open_idx} must select the next-best non-open token"
        );
        assert_eq!(spec_outcome, ar_outcome);
        assert_eq!(spec_outcome.tokens, 0);
        assert_eq!(spec_outcome.close, None);
        assert_eq!(spec_outcome.cut_at, None);
    }

    /// Finding 1 regression (tight non-zero budget): a dynamic open-token
    /// speculative wave starting outside thinking (`thinking_cut() == None`)
    /// that proposes `[..., open_marker, t1, t2, t3, t4]` (all matching target
    /// argmax) under `budget == 2` must truncate right after `t2`, drop `t3`/`t4`,
    /// roll back KV/draft cleanly, force the close sequence on the next wave,
    /// and match greedy AR bit-for-bit.
    #[test]
    fn dynamic_open_tight_budget_crossed_mid_wave_truncates_and_matches_ar() {
        let (prompt, baseline, open_idx) = pick_dynamic_open_baseline(12);
        assert!(baseline.len() >= open_idx + 6);
        let open_id = baseline[open_idx];
        let close_ids: Vec<u32> = (0..16u32)
            .filter(|t| !baseline[..open_idx + 6].contains(t))
            .take(2)
            .collect();
        assert_eq!(
            close_ids.len(),
            2,
            "tiny vocab must have 2 unused close ids"
        );
        let close = ThinkEndResolution::with_open_token(open_id, Arc::from(close_ids.as_slice()));

        let (ar_tokens, _, ar_outcome) = run_single_dynamic_thinking(
            prompt.clone(),
            false,
            Some(2),
            Some(close.clone()),
            0,
            12,
            None,
        );
        // Prefill produces seed `baseline[0]` (outside thinking); Wave 1 verifies
        // `[baseline[0], ..., open_id, t1, t2, t3, t4]` so greedy verification
        // accepts 2 extra thought tokens past budget=2 before budget truncation.
        let draft_len = open_idx + 4;
        let wave1_drafts: Vec<i32> = baseline[1..1 + draft_len]
            .iter()
            .map(|&t| t as i32)
            .collect();
        let (spec_tokens, wave_lens, spec_outcome) = run_single_dynamic_thinking(
            prompt,
            true,
            Some(2),
            Some(close),
            draft_len,
            12,
            Some(wave1_drafts),
        );

        assert_eq!(
            wave_lens[0],
            open_idx + 3,
            "Step 1 (seed + Wave 1) under budget=2 must stop right after [open_id, t1, t2] (lens={wave_lens:?})"
        );
        assert_eq!(
            spec_tokens, ar_tokens,
            "speculative output must match greedy AR when budget=2 is crossed mid-wave"
        );
        assert_eq!(spec_tokens[open_idx], open_id);
        assert_eq!(
            &spec_tokens[open_idx + 1..open_idx + 3],
            &baseline[open_idx + 1..open_idx + 3]
        );
        assert_eq!(
            &spec_tokens[open_idx + 3..open_idx + 5],
            close_ids.as_slice(),
            "close sequence must immediately follow the 2 allowed thought tokens"
        );
        assert_eq!(spec_outcome, ar_outcome);
        assert_eq!(spec_outcome.close, Some(ReasoningClose::Budget));
        assert_eq!(spec_outcome.cut_at, Some(2));
    }

    /// Unit tests for `thinking_budget_wave_limit` edge cases: reopening a
    /// second thought block within the same wave after crossing budget,
    /// immediate model self-close under budget=0, and partial multi-token end.
    #[test]
    fn thinking_budget_wave_limit_handles_reopen_self_close_and_multitoken_end() {
        const OPEN: u32 = 50;
        const END0: u32 = 51;
        const CLOSE: u32 = 52;
        let close = ThinkEndResolution::with_open_token(OPEN, Arc::from([END0, CLOSE]));

        // 1. Re-opening thinking in the same wave hits budget=2 on the second block.
        let setup_2 = ThinkingSetup {
            enabled: true,
            budget: Some(2),
            cycle_guard: false,
        };
        let tracker_2 = ReasoningTracker::from_setup(&setup_2, &close);
        assert_eq!(
            thinking_budget_wave_limit(&tracker_2, setup_2, &close, &[OPEN, 1, CLOSE, OPEN, 2, 3]),
            5,
            "must drop token `3` after 2 cumulative thought tokens across two blocks"
        );

        // 2. Model immediately emits the full end sequence under budget=0 -> no truncation.
        let setup_0 = ThinkingSetup {
            enabled: true,
            budget: Some(0),
            cycle_guard: false,
        };
        let tracker_0 = ReasoningTracker::from_setup(&setup_0, &close);
        assert_eq!(
            thinking_budget_wave_limit(&tracker_0, setup_0, &close, &[OPEN, END0, CLOSE, 99]),
            4,
            "matching forced end tokens must not be truncated"
        );

        // 3. Partial match of multi-token end followed by a stray thought token truncates before stray.
        assert_eq!(
            thinking_budget_wave_limit(&tracker_0, setup_0, &close, &[OPEN, END0, 77]),
            2,
            "stray thought token after partial multi-token end must be truncated"
        );
    }

    struct DeviceEvalTestGuards;
    impl Drop for DeviceEvalTestGuards {
        fn drop(&mut self) {
            TEST_POST_BATCH_PROPOSAL_HOOK.with(|slot| *slot.borrow_mut() = None);
            TEST_SOLO_PROPOSAL_HOOK.with(|slot| *slot.borrow_mut() = None);
            TEST_DRAFT_EVAL_OVERRIDE.with(|slot| *slot.borrow_mut() = None);
        }
    }

    /// Finding 2 regression: when batched evaluation of deferred device-backed
    /// draft proposals fails in a multi-lane wave, the executor must NOT fail
    /// every device-backed lane.
    ///
    /// Covers both:
    /// 1. Independent per-lane failure: lane 41's device array fails eval while
    ///    lane 42's device array evaluates cleanly in per-lane isolation (no
    ///    unnecessary solo retry on lane 42); lane 41 fails in isolation and
    ///    lane 42 finishes matching baseline bit-for-bit.
    /// 2. Shared batched graph failure: both batched device arrays fail isolated
    ///    eval (simulating a shared batched forward graph poisoned by lane 41);
    ///    solo retry recovers lane 42 with a fresh device proposal while lane 41
    ///    fails in isolation and lane 42 finishes matching baseline bit-for-bit.
    #[test]
    fn deferred_device_draft_eval_failure_isolates_failing_lane_and_preserves_healthy_peer() {
        let (baseline, _) = run(true, false);

        for shared_graph_poison in [false, true] {
            let _guards = DeviceEvalTestGuards;
            let bad_ptrs = Arc::new(std::sync::Mutex::new(
                std::collections::HashSet::<usize>::new(),
            ));
            let solo_retried = Arc::new(std::sync::Mutex::new(Vec::<u32>::new()));
            let batch_evals_failed = Arc::new(std::sync::atomic::AtomicUsize::new(0));

            let injected = Arc::new(AtomicBool::new(false));
            {
                let bad_ptrs = Arc::clone(&bad_ptrs);
                let injected = Arc::clone(&injected);
                TEST_POST_BATCH_PROPOSAL_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |wave_seqs, proposals| {
                        if injected.load(Ordering::Relaxed)
                            || wave_seqs.len() != 2
                            || !wave_seqs.contains(&41)
                            || !wave_seqs.contains(&42)
                        {
                            return;
                        }
                        injected.store(true, Ordering::Relaxed);
                        for (&seq, res) in wave_seqs.iter().zip(proposals.iter_mut()) {
                            let Ok(prop) = res.as_mut() else {
                                continue;
                            };
                            let host_ids = if prop.draft_ids.is_empty() {
                                vec![0i32]
                            } else {
                                std::mem::take(&mut prop.draft_ids)
                            };
                            let dev = MxArray::from_int32(&host_ids, &[host_ids.len() as i64])
                                .expect("device draft ids")
                                .add(&MxArray::scalar_int(0).expect("zero"))
                                .expect("deferred device draft ids");
                            assert!(!dev.is_available());
                            if seq == 41 || shared_graph_poison {
                                bad_ptrs.lock().unwrap().insert(dev.as_raw_ptr() as usize);
                            }
                            prop.device_draft_ids = Some(dev);
                        }
                    }));
                });
            }
            {
                let bad_ptrs = Arc::clone(&bad_ptrs);
                let solo_retried = Arc::clone(&solo_retried);
                TEST_SOLO_PROPOSAL_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |seq, solo| {
                        solo_retried.lock().unwrap().push(seq);
                        let mut prop = solo?;
                        let host_ids = if prop.draft_ids.is_empty() {
                            vec![0i32]
                        } else {
                            std::mem::take(&mut prop.draft_ids)
                        };
                        let dev = MxArray::from_int32(&host_ids, &[host_ids.len() as i64])
                            .expect("solo device draft ids")
                            .add(&MxArray::scalar_int(0).expect("zero"))
                            .expect("deferred solo device draft ids");
                        assert!(!dev.is_available());
                        let ptr = dev.as_raw_ptr() as usize;
                        if seq == 41 {
                            bad_ptrs.lock().unwrap().insert(ptr);
                        } else {
                            // Guard against allocator pointer reuse after the dropped batched array.
                            bad_ptrs.lock().unwrap().remove(&ptr);
                        }
                        prop.device_draft_ids = Some(dev);
                        Ok(prop)
                    }));
                });
            }
            {
                let bad_ptrs = Arc::clone(&bad_ptrs);
                let batch_evals_failed = Arc::clone(&batch_evals_failed);
                TEST_DRAFT_EVAL_OVERRIDE.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |arrays, context| {
                        let guard = bad_ptrs.lock().unwrap();
                        if arrays
                            .iter()
                            .any(|arr| guard.contains(&(arr.as_raw_ptr() as usize)))
                        {
                            if context == "scheduled_draft_proposals" {
                                batch_evals_failed.fetch_add(1, Ordering::Relaxed);
                            }
                            return Some(Err(Error::from_reason(
                                "injected deferred device draft eval failure",
                            )));
                        }
                        None
                    }));
                });
            }

            let mut inner = seeded_tiny_paged_inner_with_draft(1729).unwrap();
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            let first = request(
                &mut inner,
                41,
                vec![0, 1, 2, 3, 4, 5, 6],
                true,
                Arc::new(AtomicBool::new(false)),
            );
            let second = request(
                &mut inner,
                42,
                vec![4, 5, 6, 7, 8, 9, 10, 11, 12],
                true,
                Arc::new(AtomicBool::new(false)),
            );
            scheduler.enqueue_turn(first).unwrap();
            scheduler.enqueue_turn(second).unwrap();

            let mut lane_41_failure = None;
            let mut lane_42_tokens = None;
            for _ in 0..100 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap();
                if let SchedulerAction::Stepped { completed, .. } = action {
                    for turn in completed {
                        inner.release_scheduled_speculation(turn.seq_id);
                        if turn.seq_id == 41 {
                            lane_41_failure = turn.payload.failure;
                        } else if turn.seq_id == 42 {
                            assert!(
                                turn.payload.failure.is_none(),
                                "shared_graph_poison={shared_graph_poison}: healthy peer lane 42 must not fail: {:?}",
                                turn.payload.failure
                            );
                            lane_42_tokens = Some(turn.payload.generated_tokens);
                        }
                    }
                }
                if lane_41_failure.is_some() && lane_42_tokens.is_some() {
                    break;
                }
            }

            assert!(
                injected.load(Ordering::Relaxed),
                "shared_graph_poison={shared_graph_poison}: 2-lane wave must trigger device proposal injection"
            );
            assert!(
                batch_evals_failed.load(Ordering::Relaxed) >= 1,
                "shared_graph_poison={shared_graph_poison}: batched device eval must fail and enter isolation"
            );
            let err = lane_41_failure.expect("failing lane 41 must report error");
            assert!(
                err.reason
                    .contains("injected deferred device draft eval failure"),
                "unexpected lane 41 error: {}",
                err.reason
            );
            assert_eq!(
                lane_42_tokens.expect("healthy peer lane 42 must complete"),
                baseline[1].1,
                "shared_graph_poison={shared_graph_poison}: healthy peer lane 42 must match baseline exactly"
            );
            let retried = solo_retried.lock().unwrap();
            assert!(
                retried.contains(&41),
                "failing lane 41 must attempt solo retry before failing"
            );
            assert!(
                retried.contains(&42),
                "shared_graph_poison={shared_graph_poison}: healthy lane 42 must rebuild solo rather than re-evaluating handles from a failed batch command"
            );
        }
    }

    /// Unified single-eval acceptance across 4 concurrent lanes in mixed greedy,
    /// penalized greedy, dense stochastic (`top_k = 0 / None`), sparse stochastic
    /// (`top_k = 20`), and penalized stochastic modes executes EXACTLY 1 GPU eval
    /// per decode verify wave (zero host-walk serial fallbacks), preserves
    /// per-lane RNG/cancellation isolation, and commits exact KV histories.
    #[test]
    fn unified_single_eval_handles_four_lane_mixed_and_dense_stochastic_waves() {
        use mlx_core::engine::dspark_turn::TEST_SAMPLED_ACCEPTS;

        fn drive_four_lanes<B: HybridSchedulerBackend>(
            mut inner: B,
            configure: impl Fn(usize, &mut TurnState<ScheduledTurn<B::PrefixState>>),
            cancel_first: bool,
        ) -> (Vec<(u32, Vec<u32>)>, usize, usize) {
            let mut scheduler = Scheduler::<_, (), ()>::new(4, 32).unwrap();
            let cancel0 = Arc::new(AtomicBool::new(false));
            let prompts = [
                vec![0, 1, 2, 3, 4, 5, 6],
                vec![4, 5, 6, 7, 8, 9, 10],
                vec![1, 3, 5, 7, 9, 11, 13],
                vec![2, 4, 6, 8, 10, 12, 14],
            ];
            for (lane, prompt) in prompts.into_iter().enumerate() {
                let cancel = if lane == 0 {
                    Arc::clone(&cancel0)
                } else {
                    Arc::new(AtomicBool::new(false))
                };
                let mut turn = request(&mut inner, 51 + lane as u32, prompt, true, cancel);
                turn.payload.params.max_new_tokens = 12;
                configure(lane, &mut turn);
                scheduler.enqueue_turn(turn).unwrap();
            }

            TEST_SAMPLED_ACCEPTS.with(|c| c.set((0, 0)));
            let mut completed = Vec::new();
            let mut decode_verify_steps = 0usize;
            for step in 0..120 {
                if cancel_first && step == 5 {
                    cancel0.store(true, Ordering::Relaxed);
                }
                let evals_before = TEST_VERIFY_EVAL_COUNT.with(|c| c.get());
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap();
                let evals_delta = TEST_VERIFY_EVAL_COUNT.with(|c| c.get()) - evals_before;
                if let SchedulerAction::Stepped {
                    plan,
                    completed: turns,
                    ..
                } = action
                {
                    let decode_rows = plan
                        .rows
                        .iter()
                        .filter(|row| row.kind == StepKind::Decode)
                        .count();
                    if decode_rows > 0 && evals_delta > 0 {
                        assert_eq!(
                            evals_delta, 1,
                            "step {step} ({decode_rows} decode lanes) must run in 1 verify eval, got {evals_delta}"
                        );
                        decode_verify_steps += 1;
                    }
                    for turn in turns {
                        assert!(
                            turn.payload.failure.is_none(),
                            "owner {} failed: {:?}",
                            turn.seq_id,
                            turn.payload.failure
                        );
                        let generated = turn.payload.generated_tokens;
                        let mut expected = turn.payload.prompt_tokens;
                        expected.extend_from_slice(&generated[..generated.len().saturating_sub(1)]);
                        assert_eq!(
                            inner
                                .paged_adapter()
                                .unwrap()
                                .request_tokens_for(turn.seq_id)
                                .unwrap(),
                            expected,
                            "owner {} committed a rejected/final token",
                            turn.seq_id
                        );
                        inner.release_scheduled_speculation(turn.seq_id);
                        completed.push((turn.seq_id, generated));
                    }
                }
                if completed.len() == 4 {
                    break;
                }
            }
            assert_eq!(completed.len(), 4, "all 4 lanes must complete");
            assert_eq!(
                TEST_SAMPLED_ACCEPTS.with(|c| c.get()).1,
                0,
                "unified single-eval path must never fall back to host-walk accept_dspark_proposal"
            );
            completed.sort_by_key(|(seq, _)| *seq);
            (
                completed,
                scheduler.stats().max_batch_occupancy,
                decode_verify_steps,
            )
        }

        // 1. Mixed 4-lane wave on Gemma4 dense DSpark:
        //    lane 0: unpenalized greedy
        //    lane 1: penalized greedy
        //    lane 2: unpenalized dense stochastic (top_k = None)
        //    lane 3: penalized dense stochastic (top_k = 0, rep/pres/freq)
        fn mixed_cfg<P>(lane: usize, turn: &mut TurnState<ScheduledTurn<P>>) {
            let cfg = turn.payload.params.sampling_config.as_mut().unwrap();
            match lane {
                0 => {
                    cfg.temperature = Some(0.0);
                }
                1 => {
                    cfg.temperature = Some(0.0);
                    turn.payload.params.repetition_penalty = 1.15;
                    turn.payload.params.presence_penalty = 0.2;
                }
                2 => {
                    cfg.temperature = Some(0.8);
                    cfg.top_k = None;
                    cfg.top_p = Some(1.0);
                }
                3 => {
                    cfg.temperature = Some(0.8);
                    cfg.top_k = Some(0);
                    turn.payload.params.repetition_penalty = 1.1;
                    turn.payload.params.presence_penalty = 0.2;
                    turn.payload.params.frequency_penalty = 0.1;
                }
                _ => unreachable!(),
            }
        }
        let (complete, occ, steps) = drive_four_lanes(
            seeded_tiny_paged_inner_with_draft(1729).unwrap(),
            mixed_cfg,
            false,
        );
        assert_eq!(occ, 4, "all 4 mixed lanes must share packed waves");
        assert!(steps > 0);
        let (cancelled, _, _) = drive_four_lanes(
            seeded_tiny_paged_inner_with_draft(1729).unwrap(),
            mixed_cfg,
            true,
        );
        assert!(cancelled[0].1.len() < complete[0].1.len());
        for peer in 1..4 {
            assert_eq!(
                cancelled[peer], complete[peer],
                "cancelling lane 0 changed mixed peer {peer}"
            );
        }

        // 2. All-stochastic 4-lane dense wave (top_k = None) on Gemma4.
        let (_, occ_dense, steps_dense) = drive_four_lanes(
            seeded_tiny_paged_inner_with_draft(1729).unwrap(),
            |_, turn| {
                let cfg = turn.payload.params.sampling_config.as_mut().unwrap();
                cfg.temperature = Some(0.85);
                cfg.top_k = None;
                cfg.top_p = Some(0.95);
            },
            false,
        );
        assert_eq!(occ_dense, 4);
        assert!(steps_dense > 0);

        // 3. Mixed 4-lane sparse/dense/penalized/greedy wave on MuseGlimmer DFlash.
        let (_, occ_dflash, steps_dflash) = drive_four_lanes(
            mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner(1908)
                .unwrap(),
            |lane, turn| {
                let cfg = turn.payload.params.sampling_config.as_mut().unwrap();
                match lane {
                    0 => {
                        cfg.temperature = Some(0.7);
                        cfg.top_k = Some(8);
                        cfg.top_p = Some(0.95);
                    }
                    1 => {
                        cfg.temperature = Some(0.7);
                        cfg.top_k = Some(0);
                    }
                    2 => {
                        cfg.temperature = Some(0.8);
                        cfg.top_k = Some(8);
                        turn.payload.params.repetition_penalty = 1.1;
                        turn.payload.params.presence_penalty = 0.15;
                    }
                    3 => {
                        cfg.temperature = Some(0.0);
                    }
                    _ => unreachable!(),
                }
            },
            false,
        );
        assert_eq!(occ_dflash, 4);
        assert!(steps_dflash > 0);
    }

    #[test]
    fn collect_proposal_device_arrays_skips_already_available_arrays() {
        use mlx_core::engine::backend::DeviceSparseRows;

        let ready_ids = MxArray::from_int32(&[0, 1, 2, 3], &[2, 2]).unwrap();
        let ready_probs = MxArray::from_float32(&[0.6, 0.4, 0.7, 0.3], &[2, 2]).unwrap();
        ready_ids.eval();
        ready_probs.eval();
        assert!(ready_ids.is_available() && ready_probs.is_available());

        let ready_prop = DsparkProposal {
            draft_ids: vec![0, 2],
            device_draft_ids: None,
            device_draft_sparse: Some(DeviceSparseRows {
                ids: ready_ids.clone(),
                probs: ready_probs.clone(),
                vocab_size: 16,
            }),
            draft_dists: Vec::new(),
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };
        let mut refs = Vec::new();
        collect_proposal_device_arrays(&ready_prop, &mut refs);
        assert!(
            refs.is_empty(),
            "already-evaluated device_draft_sparse must not schedule a redundant draft eval"
        );

        let lazy_ids = ready_ids.add(&MxArray::scalar_int(0).unwrap()).unwrap();
        let lazy_probs = ready_probs
            .add(&MxArray::scalar_float(0.0).unwrap())
            .unwrap();
        let lazy_draft_ids = MxArray::from_int32(&[0, 2], &[2])
            .unwrap()
            .add(&MxArray::scalar_int(0).unwrap())
            .unwrap();
        assert!(
            !lazy_ids.is_available()
                && !lazy_probs.is_available()
                && !lazy_draft_ids.is_available()
        );
        let lazy_prop = DsparkProposal {
            draft_ids: Vec::new(),
            device_draft_ids: Some(lazy_draft_ids),
            device_draft_sparse: Some(DeviceSparseRows {
                ids: lazy_ids,
                probs: lazy_probs,
                vocab_size: 16,
            }),
            draft_dists: Vec::new(),
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };
        collect_proposal_device_arrays(&lazy_prop, &mut refs);
        assert_eq!(
            refs.len(),
            3,
            "unevaluated device_draft_ids and device_draft_sparse must be collected"
        );
    }

    struct DeviceVerifyTestBackend<B> {
        inner: B,
        greedy_argmax_enabled: bool,
        device_verify_calls: usize,
        device_draft_proposals: usize,
        device_draft_rows: usize,
        greedy_argmax_calls: usize,
        patched_seqs: Vec<(SeqId, Vec<u32>)>,
        restored_seqs: Vec<SeqId>,
        open_unpatched: std::collections::HashSet<SeqId>,
        pending_host_ids: HashMap<usize, Vec<i32>>,
        inject_negative_for_seq: Option<SeqId>,
        injected_negative_once: bool,
        fail_verify_on_wave: Option<usize>,
        fail_verify_on_multi_lane_once: bool,
        verify_wave_counter: usize,
        solo_tree_enabled: bool,
        solo_tree_return_invalid: bool,
        solo_tree_scripted: VecDeque<ScheduledSoloTreeVerifyResult>,
        solo_tree_open: Option<(SeqId, bool)>,
        solo_tree_calls: Vec<(SeqId, u32, u32, usize)>,
        solo_tree_commits: Vec<(SeqId, Vec<usize>, bool, Vec<u32>)>,
        solo_tree_aborts: Vec<SeqId>,
    }

    impl<B> DeviceVerifyTestBackend<B> {
        fn new(inner: B, greedy_argmax_enabled: bool) -> Self {
            Self {
                inner,
                greedy_argmax_enabled,
                device_verify_calls: 0,
                device_draft_proposals: 0,
                device_draft_rows: 0,
                greedy_argmax_calls: 0,
                patched_seqs: Vec::new(),
                restored_seqs: Vec::new(),
                open_unpatched: std::collections::HashSet::new(),
                pending_host_ids: HashMap::new(),
                inject_negative_for_seq: None,
                injected_negative_once: false,
                fail_verify_on_wave: None,
                fail_verify_on_multi_lane_once: false,
                verify_wave_counter: 0,
                solo_tree_enabled: false,
                solo_tree_return_invalid: false,
                solo_tree_scripted: VecDeque::new(),
                solo_tree_open: None,
                solo_tree_calls: Vec::new(),
                solo_tree_commits: Vec::new(),
                solo_tree_aborts: Vec::new(),
            }
        }
    }

    impl<B: engine::backend::ChatBackend> engine::backend::ChatBackend for DeviceVerifyTestBackend<B> {
        type Decode<'a>
            = B::Decode<'a>
        where
            Self: 'a;

        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            self.inner.tokenizer()
        }
        fn family_name(&self) -> &'static str {
            self.inner.family_name()
        }
        fn session_eos_id(&self, tok: &Qwen3Tokenizer) -> Result<u32> {
            self.inner.session_eos_id(tok)
        }
        fn cached_token_history(&self) -> &[u32] {
            self.inner.cached_token_history()
        }
        fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
            self.inner.reset_caches(scope)
        }
        fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
            self.inner.verify_cache_prefix(tokens, reuse_cache)
        }
        fn save_cache_state(&mut self, args: engine::backend::SaveStateArgs<'_>) {
            self.inner.save_cache_state(args)
        }
        fn eval_caches(&self) -> Result<()> {
            self.inner.eval_caches()
        }
        fn prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray> {
            self.inner.prefill(prompt_tokens, stream)
        }
        fn begin_decode(
            &mut self,
            turn: &engine::backend::TurnSetup<'_>,
        ) -> Result<Self::Decode<'_>> {
            self.inner.begin_decode(turn)
        }
        fn execution_plan(&self) -> mlx_core::engine::plan::ExecutionPlan {
            self.inner.execution_plan()
        }
        fn resolve_params(&self, config: &ChatConfig) -> engine::params::ChatParams {
            self.inner.resolve_params(config)
        }
        fn thinking_setup(&self, config: &ChatConfig) -> ThinkingSetup {
            self.inner.thinking_setup(config)
        }
        fn think_end_for_turn(
            &self,
            config: &ChatConfig,
            tokenizer: &Qwen3Tokenizer,
        ) -> ThinkEndResolution {
            self.inner.think_end_for_turn(config, tokenizer)
        }
        fn set_turn_cancel_flag(&mut self, cancel: Option<Arc<AtomicBool>>) {
            self.inner.set_turn_cancel_flag(cancel)
        }
    }

    impl<B: PagedBackend> PagedBackend for DeviceVerifyTestBackend<B> {
        type PagedDecode<'a>
            = B::PagedDecode<'a>
        where
            Self: 'a;
        type PrefixState = B::PrefixState;

        fn prime_prefix_state(
            &mut self,
            plan: &[u32],
            reuse_cache: bool,
            block_size: usize,
            extra_keys: &[u64],
            cache_salt: u64,
        ) -> Result<Self::PrefixState> {
            self.inner
                .prime_prefix_state(plan, reuse_cache, block_size, extra_keys, cache_salt)
        }
        fn paged_prefill(
            &mut self,
            suffix_tokens: &[u32],
            prefix: &Self::PrefixState,
            stream: Stream,
        ) -> Result<MxArray> {
            self.inner.paged_prefill(suffix_tokens, prefix, stream)
        }
        fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
            self.inner.begin_paged_decode()
        }
        fn finalize_paged_turn(&mut self, reuse_cache: bool, cache_salt: u64) {
            self.inner.finalize_paged_turn(reuse_cache, cache_salt)
        }
        fn abort_paged_turn(&mut self) {
            self.inner.abort_paged_turn()
        }
        fn save_paged_history(
            &mut self,
            save_tokens: &[u32],
            generated: &[u32],
            keep_all: bool,
            reuse_cache: bool,
        ) -> Result<()> {
            self.inner
                .save_paged_history(save_tokens, generated, keep_all, reuse_cache)
        }
    }

    impl<B: HybridSchedulerBackend> HybridSchedulerBackend for DeviceVerifyTestBackend<B> {
        type FamilyCommand = std::convert::Infallible;
        type RestoreTicket = B::RestoreTicket;
        type OwnerState = B::OwnerState;
        type StepExecutor<'a>
            = HybridStepExecutor<'a, Self>
        where
            Self: 'a;

        const SCHEDULER_NAME: &'static str = "DeviceVerifyTest";

        fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
            self.inner.paged_adapter()
        }
        fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
            self.inner.paged_adapter_mut()
        }
        fn max_position_embeddings(&self) -> i32 {
            self.inner.max_position_embeddings()
        }
        fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
            self.inner.activate_paged_seq(seq_id)
        }
        fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
            self.inner.run_paged_decode_step_batched(rows)
        }
        fn supports_scheduled_speculation(&self) -> bool {
            self.inner.supports_scheduled_speculation()
        }
        fn begin_scheduled_speculation(&mut self, seq_id: SeqId, position: u32) -> Result<bool> {
            self.inner.begin_scheduled_speculation(seq_id, position)
        }
        fn reserve_scheduled_speculation(&mut self, seq_id: SeqId, queries: usize) -> Result<bool> {
            self.inner.reserve_scheduled_speculation(seq_id, queries)
        }
        fn propose_scheduled(
            &mut self,
            seq_id: SeqId,
            anchor: u32,
            max_drafts: usize,
            params: &engine::params::ChatParams,
            rng: &mut dyn rand::Rng,
            confidence: bool,
        ) -> Result<DsparkProposal> {
            let mut prop = self
                .inner
                .propose_scheduled(seq_id, anchor, max_drafts, params, rng, confidence)?;
            if !prop.draft_ids.is_empty() {
                let mut host_ids = std::mem::take(&mut prop.draft_ids);
                if self.inject_negative_for_seq == Some(seq_id) && !self.injected_negative_once {
                    self.injected_negative_once = true;
                    host_ids[0] = -1;
                }
                let dev = MxArray::from_int32(&host_ids, &[host_ids.len() as i64])?
                    .add(&MxArray::scalar_int(0)?)?;
                assert!(!dev.is_available());
                self.pending_host_ids
                    .insert(dev.as_raw_ptr() as usize, host_ids);
                self.device_draft_proposals += 1;
                prop.device_draft_ids = Some(dev);
            }
            Ok(prop)
        }
        fn restore_scheduled_draft_handles(&mut self, seq_id: SeqId) {
            self.restored_seqs.push(seq_id);
            self.inner.restore_scheduled_draft_handles(seq_id);
        }
        fn supports_device_scheduled_verify(&self) -> bool {
            true
        }
        fn supports_greedy_scheduled_verify(&self) -> bool {
            self.greedy_argmax_enabled
        }
        fn validate_scheduled_verify_row(&mut self, row: &ScheduledVerifyRow) -> Result<()> {
            self.inner.validate_scheduled_verify_row(row)
        }
        fn run_scheduled_verify(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
            self.inner.run_scheduled_verify(rows)
        }
        fn run_scheduled_verify_device(
            &mut self,
            rows: &[ScheduledVerifyRow],
            device_draft_ids: &[Option<&MxArray>],
            greedy_argmax: bool,
        ) -> Result<MxArray> {
            self.device_verify_calls += 1;
            self.device_draft_rows += device_draft_ids.iter().filter(|dev| dev.is_some()).count();
            self.verify_wave_counter += 1;
            if self.fail_verify_on_wave == Some(self.verify_wave_counter) {
                return Err(Error::from_reason("injected device verify forward error"));
            }
            if self.fail_verify_on_multi_lane_once && rows.len() >= 2 {
                self.fail_verify_on_multi_lane_once = false;
                return Err(Error::from_reason("injected device verify forward error"));
            }
            if greedy_argmax {
                self.greedy_argmax_calls += 1;
            }
            self.open_unpatched.clear();
            let mut materialized_rows = Vec::with_capacity(rows.len());
            for (row, dev) in rows.iter().zip(device_draft_ids) {
                if let Some(dev_ids) = dev {
                    // Verify executor passed `[anchor, 0, ..., 0]` placeholders without syncing!
                    assert!(
                        row.tokens[1..].iter().all(|&t| t == 0),
                        "device verify row must pass placeholder zeros for unmaterialized drafts"
                    );
                    assert!(
                        !dev_ids.is_available(),
                        "device_draft_ids must reach run_scheduled_verify_device without a pre-verify sync"
                    );
                    self.open_unpatched.insert(row.seq_id);
                    // Read the test's recorded host IDs without evaluating `dev_ids`, so
                    // `dev_ids` stays unevaluated until the single post-verify eval!
                    let raw = self
                        .pending_host_ids
                        .remove(&(dev_ids.as_raw_ptr() as usize))
                        .expect("pending host IDs for unevaluated device_draft_ids");
                    assert!(
                        !dev_ids.is_available(),
                        "dev_ids must remain lazy through run_scheduled_verify_device"
                    );
                    let mut real = Vec::with_capacity(row.tokens.len());
                    real.push(row.tokens[0]);
                    real.extend(raw.iter().map(|&id| id.max(0) as u32));
                    materialized_rows.push(ScheduledVerifyRow {
                        seq_id: row.seq_id,
                        first_position: row.first_position,
                        tokens: real,
                        speculative: row.speculative,
                    });
                } else {
                    materialized_rows.push(ScheduledVerifyRow {
                        seq_id: row.seq_id,
                        first_position: row.first_position,
                        tokens: row.tokens.clone(),
                        speculative: row.speculative,
                    });
                }
            }
            let logits = self.inner.run_scheduled_verify(&materialized_rows)?;
            if greedy_argmax {
                logits
                    .argmax(-1, None)?
                    .astype(mlx_core::array::DType::Int32)
            } else {
                Ok(logits)
            }
        }
        fn patch_scheduled_verify_tokens(&mut self, seq_id: SeqId, tokens: &[u32]) -> Result<()> {
            assert!(
                self.open_unpatched.remove(&seq_id),
                "patch_scheduled_verify_tokens must only be called once per open device row"
            );
            self.patched_seqs.push((seq_id, tokens.to_vec()));
            Ok(())
        }
        fn commit_scheduled_verify(
            &mut self,
            rows: &[ScheduledVerifyCommit],
        ) -> Result<Vec<Result<()>>> {
            // Every healthy device row (`keep > 0`) MUST already have been patched BEFORE commit!
            for row in rows {
                if row.keep > 0 {
                    assert!(
                        !self.open_unpatched.contains(&row.seq_id),
                        "seq {} reached commit_scheduled_verify with keep={} before patching!",
                        row.seq_id,
                        row.keep
                    );
                }
            }
            self.open_unpatched.clear();
            self.inner.commit_scheduled_verify(rows)
        }
        fn try_verify_scheduled_solo_tree(
            &mut self,
            req: ScheduledSoloTreeVerifyRequest<'_>,
        ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
            if !self.solo_tree_enabled {
                return Ok(None);
            }
            assert_eq!(
                req.token_history.last(),
                Some(&req.anchor),
                "solo tree request token_history must end at anchor"
            );
            self.solo_tree_calls.push((
                req.seq_id,
                req.anchor,
                req.first_position,
                req.token_history.len(),
            ));
            if let Some(scripted) = self.solo_tree_scripted.pop_front() {
                let mut verify_tokens = Vec::with_capacity(scripted.tree.emitted_tokens.len());
                verify_tokens.push(req.anchor);
                if scripted.tree.emitted_tokens.len() > 1 {
                    verify_tokens.extend_from_slice(
                        &scripted.tree.emitted_tokens[..scripted.tree.emitted_tokens.len() - 1],
                    );
                }
                if !self
                    .inner
                    .reserve_scheduled_speculation(req.seq_id, verify_tokens.len())?
                {
                    return Ok(None);
                }
                let _ = self.inner.run_scheduled_verify(&[ScheduledVerifyRow {
                    seq_id: req.seq_id,
                    first_position: req.first_position,
                    tokens: verify_tokens,
                    speculative: true,
                }])?;
                self.solo_tree_open = Some((req.seq_id, true));
                return Ok(Some(scripted));
            }
            if self.solo_tree_return_invalid {
                self.solo_tree_open = Some((req.seq_id, false));
                return Ok(Some(ScheduledSoloTreeVerifyResult {
                    tree: engine::backend::DsparkTreeGreedyResult {
                        emitted_tokens: vec![1],
                        accepted_nodes: vec![1], // violates accepted_nodes[0] == 0
                        is_contiguous_prefix: false,
                        draft_count: 1,
                        tree_nodes: 12,
                        accepted_draft_count: 0,
                    },
                    trailing_empty_row_error: None,
                }));
            }
            if !self.inner.reserve_scheduled_speculation(req.seq_id, 2)? {
                return Ok(None);
            }
            let mut prop = self
                .inner
                .propose_scheduled(req.seq_id, req.anchor, 1, req.params, req.rng, false)?;
            prop.materialize_draft_ids_only()?;
            let mut tokens = vec![req.anchor];
            if let Some(&d0) = prop.draft_ids.first() {
                tokens.push(d0.max(0) as u32);
            }
            let logits = self.inner.run_scheduled_verify(&[ScheduledVerifyRow {
                seq_id: req.seq_id,
                first_position: req.first_position,
                tokens: tokens.clone(),
                speculative: true,
            }])?;
            let argmax = logits
                .argmax(-1, None)?
                .astype(mlx_core::array::DType::Int32)?
                .to_int32()?;
            self.solo_tree_open = Some((req.seq_id, true));
            let t0 = argmax[0] as u32;
            if tokens.len() >= 2 && t0 == tokens[1] && !req.stop_tokens.contains(&t0) {
                let t1 = argmax[1] as u32;
                Ok(Some(ScheduledSoloTreeVerifyResult {
                    tree: engine::backend::DsparkTreeGreedyResult {
                        emitted_tokens: vec![tokens[1], t1],
                        accepted_nodes: vec![0, 3],
                        is_contiguous_prefix: false,
                        draft_count: 3,
                        tree_nodes: 12,
                        accepted_draft_count: 1,
                    },
                    trailing_empty_row_error: None,
                }))
            } else {
                Ok(Some(ScheduledSoloTreeVerifyResult {
                    tree: engine::backend::DsparkTreeGreedyResult {
                        emitted_tokens: vec![t0],
                        accepted_nodes: vec![0],
                        is_contiguous_prefix: true,
                        draft_count: 3,
                        tree_nodes: 12,
                        accepted_draft_count: 0,
                    },
                    trailing_empty_row_error: None,
                }))
            }
        }
        fn commit_scheduled_solo_verify_tree(
            &mut self,
            seq_id: SeqId,
            keep_nodes: &[usize],
            is_contiguous_prefix: bool,
            emitted_tokens: &[u32],
        ) -> Result<()> {
            let (open_seq, has_inner_verify) = self
                .solo_tree_open
                .take()
                .expect("commit_scheduled_solo_verify_tree without open solo tree");
            assert_eq!(open_seq, seq_id);
            self.solo_tree_commits.push((
                seq_id,
                keep_nodes.to_vec(),
                is_contiguous_prefix,
                emitted_tokens.to_vec(),
            ));
            if has_inner_verify {
                let res = self
                    .inner
                    .commit_scheduled_verify(&[ScheduledVerifyCommit {
                        seq_id,
                        keep: keep_nodes.len(),
                    }])?;
                for r in res {
                    r?;
                }
            }
            Ok(())
        }
        fn abort_scheduled_solo_verify_tree(&mut self, seq_id: SeqId) {
            if let Some((open_seq, has_inner_verify)) = self.solo_tree_open
                && open_seq == seq_id
            {
                self.solo_tree_open = None;
                self.solo_tree_aborts.push(seq_id);
                if has_inner_verify {
                    let _ = self
                        .inner
                        .commit_scheduled_verify(&[ScheduledVerifyCommit { seq_id, keep: 0 }]);
                }
            }
        }
        fn release_scheduled_speculation(&mut self, seq_id: SeqId) {
            self.inner.release_scheduled_speculation(seq_id)
        }
        fn replace_cached_token_history(&mut self, history: Vec<u32>) {
            self.inner.replace_cached_token_history(history)
        }
        fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
            B::owner_tokens(state)
        }
        fn install_owner_state(&mut self, seq_id: SeqId, state: &Self::OwnerState) {
            self.inner.install_owner_state(seq_id, state)
        }
        fn capture_owner_state(&mut self, seq_id: SeqId) -> Self::OwnerState {
            self.inner.capture_owner_state(seq_id)
        }
        fn build_scheduled_prefix(
            &self,
            base: &Self::PrefixState,
            effective_cached_prefix_len: usize,
            suffix_len: usize,
            full_tokens: Vec<u32>,
            first_chunk: bool,
        ) -> Self::PrefixState {
            self.inner.build_scheduled_prefix(
                base,
                effective_cached_prefix_len,
                suffix_len,
                full_tokens,
                first_chunk,
            )
        }
        fn run_scheduled_prefill_slice(
            &mut self,
            seq_id: SeqId,
            source: &[u32],
            base: &Self::PrefixState,
            start: usize,
            end: usize,
            generation_stream: Stream,
            first_chunk: bool,
        ) -> Result<Option<MxArray>> {
            self.inner.run_scheduled_prefill_slice(
                seq_id,
                source,
                base,
                start,
                end,
                generation_stream,
                first_chunk,
            )
        }
        fn finish_scheduled_decode_batch(&mut self, rows: &[(SeqId, u32)]) -> Result<()> {
            self.inner.finish_scheduled_decode_batch(rows)
        }
        fn prepare_scheduled_prefix(
            &mut self,
            seq_id: SeqId,
            tokens: &[u32],
            owner_history: &[u32],
            reuse_cache: bool,
            cache_salt: u64,
            block_size: u32,
        ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
            self.inner.prepare_scheduled_prefix(
                seq_id,
                tokens,
                owner_history,
                reuse_cache,
                cache_salt,
                block_size,
            )
        }
        fn step_executor(&mut self) -> Self::StepExecutor<'_> {
            HybridStepExecutor::new(self)
        }
    }

    #[test]
    fn device_verify_and_greedy_argmax_single_sync_patching_and_rollbacks() {
        let (baseline, _) = run(true, false);

        // 1. Happy path: 2 greedy speculative lanes with device-verify + greedy-argmax:
        //    0 draft syncs, 1 verify sync per wave, every device row patched before commit,
        //    and final generated tokens match baseline bit-for-bit!
        {
            let mut wrapped = DeviceVerifyTestBackend::new(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                true,
            );
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            let first = request(
                &mut wrapped,
                41,
                vec![0, 1, 2, 3, 4, 5, 6],
                true,
                Arc::new(AtomicBool::new(false)),
            );
            let second = request(
                &mut wrapped,
                42,
                vec![4, 5, 6, 7, 8, 9, 10, 11, 12],
                true,
                Arc::new(AtomicBool::new(false)),
            );
            scheduler.enqueue_turn(first).unwrap();
            scheduler.enqueue_turn(second).unwrap();

            let mut completed = Vec::new();
            let mut decode_waves = 0usize;
            for _ in 0..100 {
                let draft_before = TEST_DRAFT_EVAL_COUNT.with(|c| c.get());
                let verify_before = TEST_VERIFY_EVAL_COUNT.with(|c| c.get());
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                    .unwrap();
                let draft_delta = TEST_DRAFT_EVAL_COUNT.with(|c| c.get()) - draft_before;
                let verify_delta = TEST_VERIFY_EVAL_COUNT.with(|c| c.get()) - verify_before;
                if let SchedulerAction::Stepped {
                    plan,
                    completed: turns,
                    ..
                } = action
                {
                    let decode_rows = plan
                        .rows
                        .iter()
                        .filter(|row| row.kind == StepKind::Decode)
                        .count();
                    if decode_rows > 0 && verify_delta > 0 {
                        assert_eq!(
                            draft_delta, 0,
                            "device-verify wave must eliminate SYNC #1 (0 draft evals)"
                        );
                        assert_eq!(
                            verify_delta, 1,
                            "device-verify wave must execute exactly 1 blocking verify sync"
                        );
                        decode_waves += 1;
                    }
                    for turn in turns {
                        assert!(turn.payload.failure.is_none(), "{:?}", turn.payload.failure);
                        wrapped.release_scheduled_speculation(turn.seq_id);
                        completed.push((turn.seq_id, turn.payload.generated_tokens));
                    }
                }
                if completed.len() == 2 {
                    break;
                }
            }
            completed.sort_by_key(|(seq, _)| *seq);
            assert_eq!(completed, baseline);
            assert!(decode_waves > 0);
            assert!(wrapped.device_verify_calls > 0);
            assert_eq!(wrapped.greedy_argmax_calls, wrapped.device_verify_calls);
            assert!(!wrapped.patched_seqs.is_empty());
        }

        // 2. Invalid negative draft ID (`id < 0`): lane 41 fails & rolls back (`keep = 0`,
        //    never patched) while healthy peer lane 42 patches, commits, and matches baseline!
        {
            let mut wrapped = DeviceVerifyTestBackend::new(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                true,
            );
            wrapped.inject_negative_for_seq = Some(41);
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            scheduler
                .enqueue_turn(request(
                    &mut wrapped,
                    41,
                    vec![0, 1, 2, 3, 4, 5, 6],
                    true,
                    Arc::new(AtomicBool::new(false)),
                ))
                .unwrap();
            scheduler
                .enqueue_turn(request(
                    &mut wrapped,
                    42,
                    vec![4, 5, 6, 7, 8, 9, 10, 11, 12],
                    true,
                    Arc::new(AtomicBool::new(false)),
                ))
                .unwrap();

            let mut lane_41_err = None;
            let mut lane_42_tokens = None;
            for _ in 0..100 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                    .unwrap();
                if let SchedulerAction::Stepped { completed, .. } = action {
                    for turn in completed {
                        wrapped.release_scheduled_speculation(turn.seq_id);
                        if turn.seq_id == 41 {
                            lane_41_err = turn.payload.failure;
                        } else if turn.seq_id == 42 {
                            assert!(turn.payload.failure.is_none(), "{:?}", turn.payload.failure);
                            lane_42_tokens = Some(turn.payload.generated_tokens);
                        }
                    }
                }
                if lane_41_err.is_some() && lane_42_tokens.is_some() {
                    break;
                }
            }
            let err = lane_41_err.expect("negative device draft ID must fail lane 41");
            assert!(
                err.reason
                    .contains("device draft has no positive probability mass"),
                "unexpected error: {}",
                err.reason
            );
            assert!(
                !wrapped.patched_seqs.iter().any(|(seq, _)| *seq == 41),
                "invalid lane 41 must never be patched before rollback"
            );
            assert_eq!(
                lane_42_tokens.expect("healthy peer lane 42 must finish"),
                baseline[1].1
            );
        }

        // 3. Error path during `run_scheduled_verify_device`: drains cleanly and fails turns
        //    without leaving open unpatched state.
        {
            let mut wrapped = DeviceVerifyTestBackend::new(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                true,
            );
            wrapped.fail_verify_on_wave = Some(1);
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            scheduler
                .enqueue_turn(request(
                    &mut wrapped,
                    41,
                    vec![0, 1, 2, 3, 4, 5, 6],
                    true,
                    Arc::new(AtomicBool::new(false)),
                ))
                .unwrap();
            let mut failed_err = None;
            for _ in 0..50 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                    .unwrap();
                if let SchedulerAction::Stepped { completed, .. } = action {
                    for turn in completed {
                        wrapped.release_scheduled_speculation(turn.seq_id);
                        failed_err = turn.payload.failure;
                    }
                }
                if failed_err.is_some() {
                    break;
                }
            }
            let err = failed_err.expect("injected verify error must fail turn");
            assert!(err.reason.contains("injected device verify forward error"));
            assert!(wrapped.open_unpatched.is_empty());
        }
    }

    /// Regression: when `use_device_verify == true` on a 2-lane wave skips SYNC #1
    /// and a broken lane's device draft causes either `eval_scheduled_verify_arrays`
    /// or `run_scheduled_verify_device` to fail, the scheduler must drain GPU work,
    /// retract any open verify wave without discarding draft owners, restore
    /// pre-propose draft handles, retry solo per lane, and commit the healthy peer
    /// A failed multi-lane `use_device_verify` verify wave (forward or eval) must
    /// fail every lane of the wave cleanly, drain GPU work, and leave no open
    /// unpatched rows (preserving MLX's one-shot verify fault contract), while a
    /// subsequent session on the same backend completes bit-exact.
    #[test]
    fn device_verify_multi_lane_verify_error_fails_whole_wave_cleanly() {
        let (baseline, _) = run(true, false);

        for fail_during_eval in [true, false] {
            let _guards = DeviceEvalTestGuards;
            let mut wrapped = DeviceVerifyTestBackend::new(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                true,
            );
            let eval_fail_guard = Arc::new(std::sync::Mutex::new(None));
            let injected_two_lane = Arc::new(AtomicBool::new(false));
            if fail_during_eval {
                let eval_fail_guard = Arc::clone(&eval_fail_guard);
                let injected_two_lane = Arc::clone(&injected_two_lane);
                TEST_POST_BATCH_PROPOSAL_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |wave_seqs, _proposals| {
                        if injected_two_lane.load(Ordering::Relaxed)
                            || wave_seqs.len() != 2
                            || !wave_seqs.contains(&41)
                            || !wave_seqs.contains(&42)
                        {
                            return;
                        }
                        injected_two_lane.store(true, Ordering::Relaxed);
                        *eval_fail_guard.lock().unwrap() =
                            Some(mlx_core::array::fail_native_call_at(
                                "scheduled_verify_greedy",
                                "injected 2-lane device verify eval failure",
                            ));
                    }));
                });
            } else {
                wrapped.fail_verify_on_multi_lane_once = true;
            }
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            scheduler
                .enqueue_turn(request(
                    &mut wrapped,
                    41,
                    vec![0, 1, 2, 3, 4, 5, 6],
                    true,
                    Arc::new(AtomicBool::new(false)),
                ))
                .unwrap();
            scheduler
                .enqueue_turn(request(
                    &mut wrapped,
                    42,
                    vec![4, 5, 6, 7, 8, 9, 10, 11, 12],
                    true,
                    Arc::new(AtomicBool::new(false)),
                ))
                .unwrap();

            let mut lane_41_err = None;
            let mut lane_42_err = None;

            for _ in 0..100 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                    .unwrap();
                if let SchedulerAction::Stepped { completed, .. } = action {
                    for turn in completed {
                        wrapped.release_scheduled_speculation(turn.seq_id);
                        if turn.seq_id == 41 {
                            lane_41_err = turn.payload.failure;
                        } else if turn.seq_id == 42 {
                            lane_42_err = turn.payload.failure;
                        }
                    }
                }
                if lane_41_err.is_some() && lane_42_err.is_some() {
                    break;
                }
            }
            eval_fail_guard.lock().unwrap().take();
            if fail_during_eval {
                assert!(
                    injected_two_lane.load(Ordering::Relaxed),
                    "2-lane wave must trigger verify eval failure injection"
                );
            } else {
                assert!(
                    !wrapped.fail_verify_on_multi_lane_once,
                    "2-lane wave must trigger run_scheduled_verify_device failure injection"
                );
            }

            assert!(
                lane_41_err.is_some() && lane_42_err.is_some(),
                "fail_during_eval={fail_during_eval}: verify wave fault must fail both lanes cleanly (41={lane_41_err:?}, 42={lane_42_err:?})"
            );
            assert!(
                wrapped.device_verify_calls >= 1,
                "fail_during_eval={fail_during_eval}: initial 2-lane wave must take use_device_verify"
            );
            assert!(
                wrapped.open_unpatched.is_empty(),
                "fail_during_eval={fail_during_eval}: retracted verify batch must leave no open unpatched rows"
            );

            // A subsequent turn on the same backend must still run bit-exact!
            scheduler
                .enqueue_turn(request(
                    &mut wrapped,
                    43,
                    vec![0, 1, 2, 3, 4, 5, 6],
                    true,
                    Arc::new(AtomicBool::new(false)),
                ))
                .unwrap();
            let mut lane_43_tokens = None;
            for _ in 0..100 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                    .unwrap();
                if let SchedulerAction::Stepped { completed, .. } = action {
                    for turn in completed {
                        wrapped.release_scheduled_speculation(turn.seq_id);
                        if turn.seq_id == 43 {
                            assert!(turn.payload.failure.is_none());
                            lane_43_tokens = Some(turn.payload.generated_tokens);
                        }
                    }
                }
                if lane_43_tokens.is_some() {
                    break;
                }
            }
            assert_eq!(
                lane_43_tokens.expect("subsequent turn must complete"),
                baseline[0].1,
                "fail_during_eval={fail_during_eval}: subsequent turn must match baseline bit-for-bit"
            );
        }
    }

    #[test]
    fn solo_tree_yields_every_cycle_for_zero_hol_blocking_and_aborts_on_invalid_output() {
        let (baseline, _) = run(true, false);

        // Part 1: Turn 41 starts solo and takes the scheduled solo verify-tree path
        // (`tree_nodes = 12 > planned.num_tokens = 4`), then yields after ONE cycle so
        // Turn 42 is admitted on the very next scheduler step with zero HOL blocking.
        // Once both decode together (`work.len() == 2`), solo tree is bypassed and both
        // seamlessly run the batched 1D path, matching baseline tokens bit-for-bit!
        {
            let mut wrapped = DeviceVerifyTestBackend::new(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                true,
            );
            wrapped.solo_tree_enabled = true;
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            scheduler
                .enqueue_turn(request(
                    &mut wrapped,
                    41,
                    vec![0, 1, 2, 3, 4, 5, 6],
                    true,
                    Arc::new(AtomicBool::new(false)),
                ))
                .unwrap();

            let mut turn_42_enqueued = false;
            let mut turn_42_admitted_immediately = false;
            let mut saw_two_lane_1d_wave = false;
            let mut completed = Vec::new();
            for _ in 0..100 {
                let solo_before = wrapped.solo_tree_calls.len();
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                    .unwrap();
                if let SchedulerAction::Stepped {
                    plan,
                    completed: turns,
                    ..
                } = action
                {
                    if turn_42_enqueued && !turn_42_admitted_immediately {
                        assert!(
                            plan.rows.iter().any(|row| row.seq_id == 42),
                            "Turn 42 must be admitted on the very next step after solo tree yields (zero HOL blocking)"
                        );
                        turn_42_admitted_immediately = true;
                    }
                    let decode_rows = plan
                        .rows
                        .iter()
                        .filter(|row| row.kind == StepKind::Decode)
                        .count();
                    if decode_rows >= 2 {
                        assert_eq!(
                            wrapped.solo_tree_calls.len(),
                            solo_before,
                            "multi-lane decode wave (work.len() >= 2) must not call solo tree"
                        );
                        saw_two_lane_1d_wave = true;
                    }
                    for turn in turns {
                        assert!(turn.payload.failure.is_none(), "{:?}", turn.payload.failure);
                        wrapped.release_scheduled_speculation(turn.seq_id);
                        completed.push((turn.seq_id, turn.payload.generated_tokens));
                    }
                    if !turn_42_enqueued && wrapped.solo_tree_commits.len() == 1 {
                        scheduler
                            .enqueue_turn(request(
                                &mut wrapped,
                                42,
                                vec![4, 5, 6, 7, 8, 9, 10, 11, 12],
                                true,
                                Arc::new(AtomicBool::new(false)),
                            ))
                            .unwrap();
                        turn_42_enqueued = true;
                    }
                }
                if completed.len() == 2 {
                    break;
                }
            }
            assert!(turn_42_enqueued, "Turn 41 must execute a solo tree cycle");
            assert!(
                turn_42_admitted_immediately,
                "Turn 42 must be admitted immediately on the next step"
            );
            assert!(
                saw_two_lane_1d_wave,
                "Turn 41 and Turn 42 must transition seamlessly to a 2-lane 1D wave"
            );
            assert!(wrapped.solo_tree_open.is_none());
            assert!(wrapped.solo_tree_aborts.is_empty());
            completed.sort_by_key(|(seq, _)| *seq);
            assert_eq!(completed, baseline);
        }

        // Part 2: Contract violation from `try_verify_scheduled_solo_tree` must invoke
        // `abort_scheduled_solo_verify_tree` and fail the turn cleanly.
        {
            let mut wrapped = DeviceVerifyTestBackend::new(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                true,
            );
            wrapped.solo_tree_enabled = true;
            wrapped.solo_tree_return_invalid = true;
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            scheduler
                .enqueue_turn(request(
                    &mut wrapped,
                    43,
                    vec![0, 1, 2, 3, 4, 5, 6],
                    true,
                    Arc::new(AtomicBool::new(false)),
                ))
                .unwrap();
            let mut failure = None;
            for _ in 0..50 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                    .unwrap();
                if let SchedulerAction::Stepped { completed, .. } = action {
                    for turn in completed {
                        wrapped.release_scheduled_speculation(turn.seq_id);
                        if turn.seq_id == 43 {
                            failure = turn.payload.failure;
                        }
                    }
                }
                if failure.is_some() {
                    break;
                }
            }
            let err = failure.expect("invalid solo tree output must fail turn 43");
            assert!(
                err.reason
                    .contains("scheduled solo verify tree contract violation"),
                "unexpected error: {}",
                err.reason
            );
            assert_eq!(wrapped.solo_tree_aborts, vec![43]);
            assert!(wrapped.solo_tree_commits.is_empty());
            assert!(wrapped.solo_tree_open.is_none());
        }
    }

    #[test]
    fn solo_tree_deferred_empty_row_commits_on_stop_or_budget_and_aborts_otherwise() {
        const EMPTY_ERR: &str = "speculative target distribution has no positive probability mass";

        // Part 1 (max_tokens stop): 1 prefill seed + 2 tree tokens reaches max_new_tokens=3,
        // so the deferred -1 child-row error after token index 1 must be ignored and the
        // valid stopped prefix committed cleanly.
        {
            let mut wrapped = DeviceVerifyTestBackend::new(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                true,
            );
            wrapped.solo_tree_enabled = true;
            wrapped
                .solo_tree_scripted
                .push_back(ScheduledSoloTreeVerifyResult {
                    tree: engine::backend::DsparkTreeGreedyResult {
                        emitted_tokens: vec![5, 6],
                        accepted_nodes: vec![0, 2],
                        is_contiguous_prefix: false,
                        draft_count: 3,
                        tree_nodes: 8,
                        accepted_draft_count: 1,
                    },
                    trailing_empty_row_error: Some(EMPTY_ERR.to_string()),
                });
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            let mut turn = request(
                &mut wrapped,
                51,
                vec![0, 1, 2, 3, 4, 5, 6],
                true,
                Arc::new(AtomicBool::new(false)),
            );
            turn.payload.params.max_new_tokens = 3;
            scheduler.enqueue_turn(turn).unwrap();

            let mut finished_turn = None;
            for _ in 0..50 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                    .unwrap();
                if let SchedulerAction::Stepped { completed, .. } = action {
                    for t in completed {
                        wrapped.release_scheduled_speculation(t.seq_id);
                        if t.seq_id == 51 {
                            finished_turn = Some(t);
                        }
                    }
                }
                if finished_turn.is_some() {
                    break;
                }
            }
            let done = finished_turn.expect("max_tokens stopped solo tree turn must finish");
            assert!(done.payload.failure.is_none(), "{:?}", done.payload.failure);
            assert_eq!(done.payload.generated_tokens.len(), 3);
            assert_eq!(&done.payload.generated_tokens[1..], &[5, 6]);
            assert_eq!(wrapped.solo_tree_commits.len(), 1);
            assert_eq!(wrapped.solo_tree_commits[0].1, vec![0, 2]);
            assert!(wrapped.solo_tree_aborts.is_empty());
        }

        // Part 2 (dynamic thinking budget cut): tree emits [OPEN, 12] reaching budget=1
        // before a -1 child row -> commits [OPEN, 12] cleanly and cuts to CLOSE on the
        // next cycle instead of aborting!
        {
            const CLOSE: u32 = 11;
            let mut wrapped = DeviceVerifyTestBackend::new(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                true,
            );
            wrapped.solo_tree_enabled = true;
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            let mut turn = request(
                &mut wrapped,
                52,
                vec![0, 1, 2, 3, 4, 5, 6],
                true,
                Arc::new(AtomicBool::new(false)),
            );
            turn.payload.params.max_new_tokens = 4;
            scheduler.enqueue_turn(turn).unwrap();

            // Run prefill step first so we can pick an in-vocab OPEN token distinct from
            // the prefill seed token before the first decode step begins.
            let _ = scheduler
                .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                .unwrap();
            let seed_tok = *scheduler
                .running_turn_mut(52)
                .expect("turn 52 running after prefill")
                .token_history
                .last()
                .expect("seed token after prefill");
            let open_tok = if seed_tok == 10 { 9 } else { 10 };
            let setup = ThinkingSetup {
                enabled: true,
                budget: Some(1),
                cycle_guard: false,
            };
            let close = ThinkEndResolution::with_open_token(open_tok, Arc::from([CLOSE]));
            scheduler
                .running_turn_mut(52)
                .unwrap()
                .payload
                .reasoning_tracker = ReasoningTracker::from_setup(&setup, &close);
            wrapped
                .solo_tree_scripted
                .push_back(ScheduledSoloTreeVerifyResult {
                    tree: engine::backend::DsparkTreeGreedyResult {
                        emitted_tokens: vec![open_tok, 12],
                        accepted_nodes: vec![0, 1],
                        is_contiguous_prefix: true,
                        draft_count: 3,
                        tree_nodes: 8,
                        accepted_draft_count: 1,
                    },
                    trailing_empty_row_error: Some(EMPTY_ERR.to_string()),
                });

            let mut finished_turn = None;
            for _ in 0..50 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                    .unwrap();
                if let SchedulerAction::Stepped { completed, .. } = action {
                    for t in completed {
                        wrapped.release_scheduled_speculation(t.seq_id);
                        if t.seq_id == 52 {
                            finished_turn = Some(t);
                        }
                    }
                }
                if finished_turn.is_some() {
                    break;
                }
            }
            let done = finished_turn.expect("budget-cut solo tree turn must finish cleanly");
            assert!(done.payload.failure.is_none(), "{:?}", done.payload.failure);
            assert_eq!(&done.payload.generated_tokens[1..3], &[open_tok, 12]);
            assert_eq!(done.payload.generated_tokens[3], CLOSE);
            assert_eq!(
                done.payload.reasoning_tracker.outcome().close,
                Some(ReasoningClose::Budget)
            );
            assert_eq!(wrapped.solo_tree_commits.len(), 1);
            assert_eq!(wrapped.solo_tree_commits[0].1, vec![0, 1]);
            assert!(wrapped.solo_tree_aborts.is_empty());
        }

        // Part 3 (non-stopping token before -1 child row): turn has remaining budget and
        // no stop/cut/repetition/cancel -> MUST abort open tree and surface the deferred error.
        {
            let mut wrapped = DeviceVerifyTestBackend::new(
                seeded_tiny_paged_inner_with_draft(1729).unwrap(),
                true,
            );
            wrapped.solo_tree_enabled = true;
            wrapped
                .solo_tree_scripted
                .push_back(ScheduledSoloTreeVerifyResult {
                    tree: engine::backend::DsparkTreeGreedyResult {
                        emitted_tokens: vec![5],
                        accepted_nodes: vec![0],
                        is_contiguous_prefix: true,
                        draft_count: 3,
                        tree_nodes: 8,
                        accepted_draft_count: 0,
                    },
                    trailing_empty_row_error: Some(EMPTY_ERR.to_string()),
                });
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 12).unwrap();
            let mut turn = request(
                &mut wrapped,
                53,
                vec![0, 1, 2, 3, 4, 5, 6],
                true,
                Arc::new(AtomicBool::new(false)),
            );
            turn.payload.params.max_new_tokens = 12;
            scheduler.enqueue_turn(turn).unwrap();

            let mut failure = None;
            for _ in 0..50 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut wrapped))
                    .unwrap();
                if let SchedulerAction::Stepped { completed, .. } = action {
                    for t in completed {
                        wrapped.release_scheduled_speculation(t.seq_id);
                        if t.seq_id == 53 {
                            failure = t.payload.failure;
                        }
                    }
                }
                if failure.is_some() {
                    break;
                }
            }
            let err = failure.expect("non-stopping prefix before -1 child row must fail turn 53");
            assert!(
                err.reason.contains("no positive probability mass"),
                "unexpected error: {}",
                err.reason
            );
            assert_eq!(wrapped.solo_tree_aborts, vec![53]);
            assert!(wrapped.solo_tree_commits.is_empty());
            assert!(wrapped.solo_tree_open.is_none());
        }
    }

    #[test]
    fn default_multi_lane_tree_cap_remains_four() {
        let wrapped =
            DeviceVerifyTestBackend::new(seeded_tiny_paged_inner_with_draft(1729).unwrap(), true);
        assert_eq!(wrapped.multi_lane_tree_max_lanes(), 4);
    }

    #[test]
    fn device_verify_stays_active_inside_thinking_until_cut_touches_draft_depth() {
        use mlx_core::engine::penalties::ReasoningOutcome;

        struct LaneSpec<'a> {
            seq_id: u32,
            prompt: Vec<u32>,
            speculate: bool,
            budget: i32,
            end: &'a [u32],
            temperature: f64,
        }

        struct RunSummary {
            completed: Vec<(u32, Vec<u32>, ReasoningOutcome)>,
            device_draft_proposals: usize,
            device_draft_rows: usize,
            wave_events: Vec<(usize, usize)>,
        }

        fn drive_lanes(lanes: &[LaneSpec<'_>], use_device_backend: bool) -> RunSummary {
            fn drive_with<B: HybridSchedulerBackend>(
                inner: &mut B,
                lanes: &[LaneSpec<'_>],
            ) -> (Vec<(u32, Vec<u32>, ReasoningOutcome)>, Vec<(usize, usize)>) {
                let mut scheduler = Scheduler::<_, (), ()>::new(lanes.len(), 12).unwrap();
                for lane in lanes {
                    let mut turn = request(
                        inner,
                        lane.seq_id,
                        lane.prompt.clone(),
                        lane.speculate,
                        Arc::new(AtomicBool::new(false)),
                    );
                    if let Some(cfg) = turn.payload.params.sampling_config.as_mut() {
                        cfg.temperature = Some(lane.temperature);
                        if lane.temperature > 0.0 {
                            cfg.top_k = None;
                            cfg.top_p = Some(0.95);
                        }
                    }
                    turn.payload.reasoning_tracker =
                        ReasoningTracker::new(true, Some(lane.budget), lane.end);
                    scheduler.enqueue_turn(turn).unwrap();
                }

                let mut completed = Vec::new();
                let mut wave_events = Vec::new();
                for _ in 0..120 {
                    let draft_before = TEST_DRAFT_EVAL_COUNT.with(|c| c.get());
                    let verify_before = TEST_VERIFY_EVAL_COUNT.with(|c| c.get());
                    let action = scheduler
                        .drive_once(&mut HybridStepExecutor::new(inner))
                        .unwrap();
                    let draft_delta = TEST_DRAFT_EVAL_COUNT.with(|c| c.get()) - draft_before;
                    let verify_delta = TEST_VERIFY_EVAL_COUNT.with(|c| c.get()) - verify_before;
                    if let SchedulerAction::Stepped {
                        plan,
                        completed: turns,
                        ..
                    } = action
                    {
                        let decode_rows = plan
                            .rows
                            .iter()
                            .filter(|row| row.kind == StepKind::Decode)
                            .count();
                        if decode_rows > 0 && verify_delta > 0 {
                            assert_eq!(verify_delta, 1);
                            wave_events.push((decode_rows, draft_delta));
                        }
                        for turn in turns {
                            assert!(turn.payload.failure.is_none(), "{:?}", turn.payload.failure);
                            inner.release_scheduled_speculation(turn.seq_id);
                            let outcome = turn.payload.reasoning_tracker.outcome();
                            completed.push((turn.seq_id, turn.payload.generated_tokens, outcome));
                        }
                    }
                    if completed.len() == lanes.len() {
                        break;
                    }
                }
                assert_eq!(completed.len(), lanes.len());
                completed.sort_by_key(|(seq, _, _)| *seq);
                (completed, wave_events)
            }

            let base = seeded_tiny_paged_inner_with_draft(1729).unwrap();
            if use_device_backend {
                let mut wrapped = DeviceVerifyTestBackend::new(base, true);
                let (completed, wave_events) = drive_with(&mut wrapped, lanes);
                RunSummary {
                    completed,
                    device_draft_proposals: wrapped.device_draft_proposals,
                    device_draft_rows: wrapped.device_draft_rows,
                    wave_events,
                }
            } else {
                let mut inner = base;
                let (completed, wave_events) = drive_with(&mut inner, lanes);
                RunSummary {
                    completed,
                    device_draft_proposals: 0,
                    device_draft_rows: 0,
                    wave_events,
                }
            }
        }

        // Out-of-vocab close token (like `eos_id = 999`) for far-above-depth runs so the tiny
        // 16-vocab fixture never closes `<think>` spontaneously and `item.cut` stays `Some` on
        // every wave.
        let unreached_end = [13u32, 998];
        let prompt_a = vec![0, 1, 2, 3, 4, 5, 6];
        let prompt_b = vec![4, 5, 6, 7, 8, 9, 10, 11, 12];

        // 1. Greedy inside `<think>` with budget far above draft depth (`row > len` on every wave):
        //    `use_device_verify` stays active (0 draft evals) and matches AR bit-for-bit.
        let greedy_ar_far = {
            let ar_lanes = [
                LaneSpec {
                    seq_id: 41,
                    prompt: prompt_a.clone(),
                    speculate: false,
                    budget: 100,
                    end: &unreached_end,
                    temperature: 0.0,
                },
                LaneSpec {
                    seq_id: 42,
                    prompt: prompt_b.clone(),
                    speculate: false,
                    budget: 100,
                    end: &unreached_end,
                    temperature: 0.0,
                },
            ];
            let spec_lanes = [
                LaneSpec {
                    seq_id: 41,
                    prompt: prompt_a.clone(),
                    speculate: true,
                    budget: 100,
                    end: &unreached_end,
                    temperature: 0.0,
                },
                LaneSpec {
                    seq_id: 42,
                    prompt: prompt_b.clone(),
                    speculate: true,
                    budget: 100,
                    end: &unreached_end,
                    temperature: 0.0,
                },
            ];
            let ar = drive_lanes(&ar_lanes, false);
            let dev = drive_lanes(&spec_lanes, true);
            assert_eq!(dev.completed, ar.completed);
            for (seq, _, outcome) in &dev.completed {
                assert_eq!(
                    outcome.close,
                    Some(ReasoningClose::Open),
                    "lane {seq} must remain inside <think> so item.cut is Some on every wave"
                );
            }
            assert!(
                dev.wave_events.iter().all(|&(_, d)| d == 0),
                "far-away thinking budget must never trigger host draft eval: {:?}",
                dev.wave_events
            );
            assert!(dev.wave_events.iter().any(|&(rows, _)| rows == 2));
            assert!(dev.device_draft_proposals > 0);
            assert_eq!(dev.device_draft_rows, dev.device_draft_proposals);
            ar
        };

        // 2. Sampled (`submit_dense_sampled_lane`) inside `<think>` with budget far above depth:
        //    `use_device_verify` stays active (0 draft evals) and matches host-draft parity.
        {
            let sampled_lanes = [
                LaneSpec {
                    seq_id: 41,
                    prompt: prompt_a.clone(),
                    speculate: true,
                    budget: 100,
                    end: &unreached_end,
                    temperature: 0.8,
                },
                LaneSpec {
                    seq_id: 42,
                    prompt: prompt_b.clone(),
                    speculate: true,
                    budget: 100,
                    end: &unreached_end,
                    temperature: 0.8,
                },
            ];
            let host = drive_lanes(&sampled_lanes, false);
            let dev = drive_lanes(&sampled_lanes, true);
            assert_eq!(dev.completed, host.completed);
            for (seq, _, outcome) in &dev.completed {
                assert_eq!(
                    outcome.close,
                    Some(ReasoningClose::Open),
                    "sampled lane {seq} must remain inside <think> so item.cut is Some on every wave"
                );
            }
            assert!(
                dev.wave_events.iter().all(|&(_, d)| d == 0),
                "sampled wave with far-away thinking budget must never trigger host draft eval: {:?}",
                dev.wave_events
            );
            assert!(dev.wave_events.iter().any(|&(rows, _)| rows == 2));
            assert!(dev.device_draft_proposals > 0);
            assert_eq!(dev.device_draft_rows, dev.device_draft_proposals);
        }

        // Pick an in-vocab close token (vocab_size = 16) that neither greedy lane emits in its
        // first 6 tokens so budget = 6 is guaranteed to be enforced by the cutoff itself.
        let close_tok = (0u32..16)
            .find(|tok| {
                !greedy_ar_far.completed[0].1[..6].contains(tok)
                    && !greedy_ar_far.completed[1].1[..6].contains(tok)
            })
            .expect("tiny 16-vocab model must leave an unused token across 12 prefix tokens");
        let in_vocab_end = [if close_tok == 13 { 12 } else { 13 }, close_tok];

        // 3. Greedy crossing thinking budget boundary mid-turn (`budget = 6`):
        //    Wave 1 (`row = 5 > len = 3`) uses device verify (0 draft evals), then the boundary
        //    wave(s) (`row <= len`) fall back cleanly and emit `in_vocab_end` identically to AR.
        {
            let ar_lanes = [
                LaneSpec {
                    seq_id: 41,
                    prompt: prompt_a.clone(),
                    speculate: false,
                    budget: 6,
                    end: &in_vocab_end,
                    temperature: 0.0,
                },
                LaneSpec {
                    seq_id: 42,
                    prompt: prompt_b.clone(),
                    speculate: false,
                    budget: 6,
                    end: &in_vocab_end,
                    temperature: 0.0,
                },
            ];
            let spec_lanes = [
                LaneSpec {
                    seq_id: 41,
                    prompt: prompt_a.clone(),
                    speculate: true,
                    budget: 6,
                    end: &in_vocab_end,
                    temperature: 0.0,
                },
                LaneSpec {
                    seq_id: 42,
                    prompt: prompt_b.clone(),
                    speculate: true,
                    budget: 6,
                    end: &in_vocab_end,
                    temperature: 0.0,
                },
            ];
            let ar = drive_lanes(&ar_lanes, false);
            let dev = drive_lanes(&spec_lanes, true);
            assert_eq!(dev.completed, ar.completed);
            for (seq, tokens, outcome) in &dev.completed {
                assert_eq!(
                    &tokens[6..8],
                    &in_vocab_end,
                    "lane {seq} must emit exact thinking-cut end tokens: {tokens:?}"
                );
                assert_eq!(outcome.close, Some(ReasoningClose::Budget));
            }
            assert_eq!(
                dev.wave_events.first().map(|&(_, d)| d),
                Some(0),
                "Wave 1 (row = 5 > len = 3 inside <think>) must stay on device verify: {:?}",
                dev.wave_events
            );
            assert!(
                dev.wave_events.iter().any(|&(_, d)| d > 0),
                "boundary wave(s) where row <= len must fall back to host draft eval: {:?}",
                dev.wave_events
            );
            assert!(
                dev.device_draft_rows > 0 && dev.device_draft_rows < dev.device_draft_proposals,
                "expected both device-verify waves and boundary fallback waves (rows={}, proposals={})",
                dev.device_draft_rows,
                dev.device_draft_proposals
            );
        }

        // 4. Mixed wave: host/AR lane (`device_draft_ids: None`, `len == 0`) hits `row == 0`
        //    (`budget = 1`, `c.touches(0) == true`) while speculative peer (`device_draft_ids: Some`)
        //    has `budget = 100` (`row > len`). Must fall back during lane 41's cut, then stay on
        //    device verify for lane 42 while lane 42 is still inside `<think>`.
        {
            let ar_lanes = [
                LaneSpec {
                    seq_id: 41,
                    prompt: prompt_a.clone(),
                    speculate: false,
                    budget: 1,
                    end: &in_vocab_end,
                    temperature: 0.0,
                },
                LaneSpec {
                    seq_id: 42,
                    prompt: prompt_b.clone(),
                    speculate: false,
                    budget: 100,
                    end: &unreached_end,
                    temperature: 0.0,
                },
            ];
            let mixed_lanes = [
                LaneSpec {
                    seq_id: 41,
                    prompt: prompt_a,
                    speculate: false,
                    budget: 1,
                    end: &in_vocab_end,
                    temperature: 0.0,
                },
                LaneSpec {
                    seq_id: 42,
                    prompt: prompt_b,
                    speculate: true,
                    budget: 100,
                    end: &unreached_end,
                    temperature: 0.0,
                },
            ];
            let ar = drive_lanes(&ar_lanes, false);
            let dev = drive_lanes(&mixed_lanes, true);
            assert_eq!(dev.completed, ar.completed);
            assert_eq!(&dev.completed[0].1[1..3], &in_vocab_end);
            assert_eq!(dev.completed[0].2.close, Some(ReasoningClose::Budget));
            assert_eq!(dev.completed[1].2.close, Some(ReasoningClose::Open));
            let two_lane_deltas: Vec<usize> = dev
                .wave_events
                .iter()
                .filter_map(|&(rows, delta)| (rows == 2).then_some(delta))
                .collect();
            assert!(
                two_lane_deltas.first().copied().unwrap_or(0) > 0,
                "first 2-lane wave with AR peer at row == 0 (`c.touches(0)`) must fall back to host draft eval: {:?}",
                dev.wave_events
            );
            assert!(
                dev.device_draft_rows > 0
                    && dev.device_draft_rows < dev.device_draft_proposals
                    && two_lane_deltas.iter().skip(1).any(|&d| d == 0),
                "after AR peer closes thinking, 2-lane waves with speculative peer inside <think> must use device verify (rows={}, proposals={}, events={:?})",
                dev.device_draft_rows,
                dev.device_draft_proposals,
                dev.wave_events
            );
        }
    }

    #[test]
    fn speculative_preemption_replay_preserves_initial_prompt_tokens_for_penalties() {
        use mlx_core::engine::penalties::apply_all_penalties_with_prompt_len;
        use mlx_core::engine::scheduler::{PreemptionMode, TurnStatus, install_preemption_replay};

        let prompt = vec![0, 1, 2, 3, 4, 5, 6];
        let original_prompt_len = prompt.len();

        let configure_penalties = |turn: &mut TurnState<ScheduledTurn<_>>| {
            turn.payload.params.max_new_tokens = 12;
            turn.payload
                .params
                .sampling_config
                .as_mut()
                .unwrap()
                .temperature = Some(0.0);
            turn.payload.params.presence_penalty = 2.0;
            turn.payload.params.frequency_penalty = 1.5;
            turn.payload.params.repetition_penalty = 1.0;
        };

        for speculate in [false, true] {
            // 1. Baseline uninterrupted turn.
            let baseline_tokens = {
                let mut inner = seeded_tiny_paged_inner_with_draft(1729).unwrap();
                let mut scheduler = Scheduler::<_, (), ()>::new(1, 16).unwrap();
                let mut turn = request(
                    &mut inner,
                    51,
                    prompt.clone(),
                    speculate,
                    Arc::new(AtomicBool::new(false)),
                );
                configure_penalties(&mut turn);
                assert_eq!(turn.initial_prompt_tokens, original_prompt_len);
                scheduler.enqueue_turn(turn).unwrap();

                let mut generated = None;
                for _ in 0..64 {
                    if let SchedulerAction::Stepped { completed, .. } = scheduler
                        .drive_once(&mut HybridStepExecutor::new(&mut inner))
                        .unwrap()
                        && let Some(done) = completed.into_iter().next()
                    {
                        assert!(
                            done.payload.failure.is_none(),
                            "baseline failed: {:?}",
                            done.payload.failure
                        );
                        generated = Some(done.payload.generated_tokens);
                        break;
                    }
                }
                generated.expect("baseline turn must complete")
            };
            assert!(
                baseline_tokens.len() >= 4,
                "baseline must generate enough tokens to exercise mid-decode preemption"
            );

            // 2. Same turn preempted mid-decode after generating >= 2 tokens so
            //    `install_preemption_replay` advances `turn.prompt_tokens` past
            //    earlier generated tokens.
            let mut inner = seeded_tiny_paged_inner_with_draft(1729).unwrap();
            let mut scheduler = Scheduler::<_, (), ()>::new(1, 16).unwrap();
            let mut turn = request(
                &mut inner,
                51,
                prompt.clone(),
                speculate,
                Arc::new(AtomicBool::new(false)),
            );
            configure_penalties(&mut turn);
            scheduler.enqueue_turn(turn).unwrap();

            let mut preempted_once = false;
            let mut resumed_tokens = None;
            for _ in 0..128 {
                if !preempted_once
                    && scheduler
                        .running_turn_mut(51)
                        .is_some_and(|t| t.num_tokens as usize >= original_prompt_len + 2)
                {
                    let mut victim = scheduler.preempt_running(51).expect("preempt running turn");
                    inner
                        .preempt_scheduled_cache_with_prompt(
                            51,
                            original_prompt_len as u32,
                            victim.payload.params.cache_salt,
                            PreemptionMode::Recompute,
                        )
                        .unwrap();
                    inner.release_scheduled_speculation(51);

                    let replay = install_preemption_replay(&mut victim, &prompt, 16)
                        .expect("install decode preemption replay");
                    assert!(replay.suppress_sample);
                    assert!(
                        victim.prompt_tokens as usize > original_prompt_len,
                        "decode preemption replay must advance turn.prompt_tokens ({}) past original prompt ({original_prompt_len})",
                        victim.prompt_tokens
                    );
                    assert_eq!(
                        victim.initial_prompt_tokens, original_prompt_len,
                        "turn.initial_prompt_tokens must stay at original prompt length after preemption replay"
                    );

                    // Direct penalty check: the first generated token sits at index
                    // `original_prompt_len < victim.prompt_tokens`, so using
                    // `victim.initial_prompt_tokens` must still penalize it, whereas
                    // the mutated `victim.prompt_tokens` would drop it.
                    let earlier_gen = victim.token_history[original_prompt_len] as usize;
                    const VOCAB: usize = 64;
                    assert!(earlier_gen < VOCAB);
                    let raw_logits =
                        MxArray::from_float32(&[10.0f32; VOCAB], &[1, VOCAB as i64]).unwrap();
                    let with_initial = apply_all_penalties_with_prompt_len(
                        raw_logits.clone(),
                        &victim.token_history,
                        victim.initial_prompt_tokens,
                        &victim.payload.params,
                    )
                    .unwrap()
                    .to_float32()
                    .unwrap();
                    let with_mutated = apply_all_penalties_with_prompt_len(
                        raw_logits,
                        &victim.token_history,
                        victim.prompt_tokens as usize,
                        &victim.payload.params,
                    )
                    .unwrap()
                    .to_float32()
                    .unwrap();
                    assert!(
                        with_initial[earlier_gen] < 10.0,
                        "earlier generated token {earlier_gen} must remain penalized via initial_prompt_tokens (got {})",
                        with_initial[earlier_gen]
                    );
                    if victim.token_history[victim.prompt_tokens as usize..]
                        .iter()
                        .all(|&tok| tok as usize != earlier_gen)
                    {
                        assert_eq!(
                            with_mutated[earlier_gen], 10.0,
                            "mutated turn.prompt_tokens would have excluded earlier generated token {earlier_gen}"
                        );
                    }

                    // Re-prepare cache for replay and resume the turn.
                    let prefix = match inner
                        .prepare_scheduled_prefix(51, &replay.tokens, &[], false, 0, 16)
                        .unwrap()
                    {
                        ScheduledPrefixAdmission::Ready(prefix) => prefix,
                        _ => unreachable!(),
                    };
                    if let Some(adapter) = inner.paged_adapter_mut() {
                        let booked = adapter.current_token_count_for(51).unwrap_or(0);
                        adapter
                            .reserve_rows_for(
                                51,
                                (replay.tokens.len() as u32).saturating_sub(booked),
                            )
                            .unwrap();
                    }
                    victim.payload.prefix = prefix;
                    victim.payload.preemption_replay = Some(replay);
                    victim.status = TurnStatus::Waiting;
                    scheduler.enqueue_turn(victim).unwrap();
                    preempted_once = true;
                }

                if let SchedulerAction::Stepped { completed, .. } = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap()
                    && let Some(done) = completed.into_iter().next()
                {
                    assert!(
                        done.payload.failure.is_none(),
                        "preempted turn failed: {:?}",
                        done.payload.failure
                    );
                    resumed_tokens = Some(done.payload.generated_tokens);
                    break;
                }
            }

            assert!(preempted_once, "turn must have been preempted mid-decode");
            let resumed_tokens = resumed_tokens.expect("preempted turn must complete");
            assert_eq!(
                resumed_tokens, baseline_tokens,
                "post-preemption generation (speculate={speculate}) must match uninterrupted turn when presence/frequency penalties are active"
            );
        }
    }
}
