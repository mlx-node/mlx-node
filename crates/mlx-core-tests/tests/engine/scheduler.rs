mod tests {
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use mlx_core::engine::governor::allocate::Denial;
    use mlx_core::engine::scheduler::{
        BlockTelemetry, DEFAULT_DECODE_SHARE, JudgePolicy, MAX_OVERTAKES, MAX_SCALED_DECODE_SHARE,
        MeasuredConfig, MeasuredUnit, MemoryTelemetry, PREFILL_CHUNK_ROWS, PREFILL_PASS_MS,
        PreemptedTurn, PreemptionMode, Prepared, RetryClock, RowStepResult, Scheduler,
        SchedulerAction, SchedulerCounterSnapshot, SchedulerError, SpeculativeRowResult,
        StepExecutor, StepKind, StepPlan, StepResult, StepRow, TurnState, TurnStatus,
        clamp_scheduled_output_tokens, install_preemption_replay, is_paged_allocation_blocked,
        memory_admission_decision, scheduled_materialized_tokens, select_preemption_mode,
    };
    use mlx_core::transformer::paged_kv_cache_adapter::SeqId;

    /// Families without the rest-of-window budget keep `+ 1`: the last
    /// sampled token is never written, so a prompt that fills the window still
    /// gets one token. Mutation: Splash's clamp regardless of
    /// `rest_of_window` → red (Ok(16) ≠ Ok(17)).
    #[test]
    fn scheduled_output_hint_clamps_to_remaining_context() {
        assert_eq!(clamp_scheduled_output_tokens(48, 100, 64, false), Ok(17));
        assert_eq!(clamp_scheduled_output_tokens(48, 10, 64, false), Ok(10));
        assert_eq!(clamp_scheduled_output_tokens(64, 1, 64, false), Ok(1));
        assert_eq!(scheduled_materialized_tokens(48, 17), 64);
        assert_eq!(scheduled_materialized_tokens(64, 1), 64);
    }

    #[test]
    fn scheduled_output_hint_rejects_an_oversized_prompt() {
        let oversized = clamp_scheduled_output_tokens(65, 1, 64, false).unwrap_err();
        assert!(oversized.starts_with("context_length_exceeded: prompt (65)"));
    }

    /// Splash's scheduled clamp (frontend.py:1212-1222): `prompt >= window`
    /// is rejected and the budget is `window - prompt`.
    /// Mutations: `.saturating_add(1)` on the rest-of-window budget → red
    /// (Ok(17) ≠ Ok(16)); `prompt >= capacity` → `prompt > capacity` → red
    /// (a full-window prompt is admitted).
    #[test]
    fn rest_of_window_scheduled_clamp_matches_splash() {
        assert_eq!(clamp_scheduled_output_tokens(48, 100, 64, true), Ok(16));
        assert_eq!(clamp_scheduled_output_tokens(48, 10, 64, true), Ok(10));
        assert_eq!(clamp_scheduled_output_tokens(63, 100, 64, true), Ok(1));
        assert_eq!(scheduled_materialized_tokens(48, 16), 63);
        let full = clamp_scheduled_output_tokens(64, 1, 64, true).unwrap_err();
        assert!(full.starts_with("context_length_exceeded: rendered prompt has 64 tokens"));
        let oversized = clamp_scheduled_output_tokens(65, 1, 64, true).unwrap_err();
        assert!(oversized.starts_with("context_length_exceeded:"));
    }

    #[derive(Default)]
    struct MockStep {
        plans: Vec<StepPlan>,
        finish: HashSet<SeqId>,
        allocation_blocked: HashSet<SeqId>,
        next_token: u32,
        executed_greedy_epilogue_batch: usize,
    }

    impl StepExecutor<&'static str> for MockStep {
        type Error = String;

        fn execute(
            &mut self,
            plan: &StepPlan,
            _running: &mut [TurnState<&'static str>],
        ) -> Result<StepResult, Self::Error> {
            self.plans.push(plan.clone());
            let rows = plan
                .rows
                .iter()
                .map(|row| {
                    let generated_token = (row.kind == StepKind::Decode
                        || row.token_start + row.num_tokens >= 4)
                        .then(|| {
                            self.next_token += 1;
                            self.next_token
                        });
                    RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: if self.allocation_blocked.contains(&row.seq_id) {
                            0
                        } else {
                            row.num_tokens
                        },
                        generated_token: (!self.allocation_blocked.contains(&row.seq_id))
                            .then_some(generated_token)
                            .flatten(),
                        speculative: None,
                        finished: !self.allocation_blocked.contains(&row.seq_id)
                            && (self.finish.contains(&row.seq_id) || row.cancel_snapshot),
                        allocation_blocked: self.allocation_blocked.contains(&row.seq_id),
                        prefill_micros: u64::from(row.kind == StepKind::Prefill),
                        prefill_in_flight: false,
                    }
                })
                .collect();
            Ok(StepResult {
                rows,
                executed_decode_batch: plan
                    .rows
                    .iter()
                    .filter(|row| row.kind == StepKind::Decode)
                    .count(),
                executed_greedy_epilogue_batch: self.executed_greedy_epilogue_batch,
                rows_alloc_evicted: 0,
                prefill_wall_micros: 0,
                prefill_io_wait_micros: 0,
                decode_wall_micros: 0,
            })
        }
    }

    fn turn(
        seq_id: SeqId,
        computed: u32,
        breaks: &[u32],
        cancel: Option<Arc<AtomicBool>>,
    ) -> TurnState<&'static str> {
        TurnState::new(
            seq_id,
            vec![1, 2, 3, 4],
            computed,
            breaks.to_vec(),
            cancel,
            "payload",
        )
        .expect("turn")
    }

    #[test]
    fn fcfs_admission_and_one_budget_cover_prefix_prefill_and_decode() {
        let mut scheduler = Scheduler::<_, (), ()>::new(3, 3).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[2, 4], None))
            .expect("enqueue 1");
        scheduler
            .enqueue_turn(turn(2, 3, &[4], None))
            .expect("enqueue 2");
        scheduler
            .enqueue_turn(turn(3, 4, &[4], None))
            .expect("enqueue 3");
        let mut decode = scheduler
            .waiting_vec_mut_for_test()
            .pop_back()
            .expect("decode waiting");
        decode.status = TurnStatus::Running;
        decode.token_history.push(9);
        decode.num_tokens += 1;
        scheduler.running_vec_mut_for_test().push(decode);
        let mut step = MockStep::default();
        let SchedulerAction::Stepped { plan, .. } = scheduler.drive_once(&mut step).expect("step")
        else {
            panic!("expected step");
        };
        assert_eq!(
            plan.rows,
            vec![
                StepRow {
                    seq_id: 3,
                    kind: StepKind::Decode,
                    token_start: 4,
                    num_tokens: 1,
                    cancel_snapshot: false,
                },
                StepRow {
                    seq_id: 1,
                    kind: StepKind::Prefill,
                    token_start: 0,
                    num_tokens: 2,
                    cancel_snapshot: false,
                },
            ]
        );
        assert_eq!(scheduler.running()[0].seq_id, 3);
        assert_eq!(scheduler.running()[1].seq_id, 1);
        assert_eq!(scheduler.running()[2].seq_id, 2);
    }

    #[test]
    fn speculative_queries_share_budget_but_only_committed_rows_advance_history() {
        let mut scheduler = Scheduler::<_, (), ()>::new(3, 7).unwrap();
        for seq_id in 1..=3 {
            let mut row = turn(seq_id, 4, &[4], None);
            row.status = TurnStatus::Running;
            row.token_history.push(8);
            row.num_tokens += 1;
            row.decode_draft_allowance = 4;
            scheduler.running_vec_mut_for_test().push(row);
        }
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(
            plan.rows
                .iter()
                .map(|row| row.num_tokens)
                .collect::<Vec<_>>(),
            vec![5, 1, 1]
        );
        assert_eq!(plan.rows.iter().map(|row| row.num_tokens).sum::<u32>(), 7);
        let result = StepResult {
            rows: plan
                .rows
                .iter()
                .map(|row| RowStepResult {
                    seq_id: row.seq_id,
                    num_computed_tokens: 1,
                    generated_token: None,
                    speculative: Some(SpeculativeRowResult {
                        verified_tokens: row.num_tokens,
                        generated_tokens: vec![9],
                        tree_verified: false,
                    }),
                    finished: false,
                    allocation_blocked: false,
                    prefill_micros: 0,
                    prefill_in_flight: false,
                })
                .collect(),
            executed_decode_batch: 3,
            executed_greedy_epilogue_batch: 3,
            rows_alloc_evicted: 0,
            prefill_wall_micros: 0,
            prefill_io_wait_micros: 0,
            decode_wall_micros: 0,
        };
        scheduler.apply_result_for_test(&plan, result).unwrap();
        for row in scheduler.running() {
            assert_eq!(row.num_computed_tokens, 5);
            assert_eq!(row.num_tokens, 6);
            assert_eq!(&row.token_history[4..], &[8, 9]);
        }
        let plan = scheduler.build_plan_for_test(None);
        let before = scheduler.running()[0].token_history.clone();
        let invalid = StepResult {
            rows: plan
                .rows
                .iter()
                .map(|row| RowStepResult {
                    seq_id: row.seq_id,
                    num_computed_tokens: 1,
                    generated_token: None,
                    speculative: Some(SpeculativeRowResult {
                        verified_tokens: row.num_tokens,
                        generated_tokens: vec![9, 10],
                        tree_verified: false,
                    }),
                    finished: false,
                    allocation_blocked: false,
                    prefill_micros: 0,
                    prefill_in_flight: false,
                })
                .collect(),
            executed_decode_batch: 3,
            executed_greedy_epilogue_batch: 0,
            rows_alloc_evicted: 0,
            prefill_wall_micros: 0,
            prefill_io_wait_micros: 0,
            decode_wall_micros: 0,
        };
        assert!(scheduler.apply_result_for_test(&plan, invalid).is_err());
        assert_eq!(scheduler.running()[0].token_history, before);
    }

    #[test]
    fn no_phase_queue_progress_derives_kind_and_honors_pinned_breaks() {
        let mut scheduler = Scheduler::<_, (), ()>::new(1, 8).expect("scheduler");
        scheduler
            .enqueue_turn(turn(7, 0, &[2, 4], None))
            .expect("enqueue");
        let mut step = MockStep::default();
        for expected in [
            (StepKind::Prefill, 0, 2),
            (StepKind::Prefill, 2, 2),
            (StepKind::Decode, 4, 1),
        ] {
            let SchedulerAction::Stepped { plan, .. } =
                scheduler.drive_once(&mut step).expect("step")
            else {
                panic!("expected step");
            };
            assert_eq!(
                (
                    plan.rows[0].kind,
                    plan.rows[0].token_start,
                    plan.rows[0].num_tokens
                ),
                expected
            );
        }
    }

    #[test]
    fn exclusive_and_barrier_wait_for_running_rows_and_preserve_order() {
        let mut scheduler = Scheduler::<_, &str, &str>::new(1, 4).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 4, &[4], None))
            .expect("enqueue running");
        let mut active = scheduler
            .waiting_vec_mut_for_test()
            .pop_front()
            .expect("active");
        active.status = TurnStatus::Running;
        active.token_history.push(8);
        active.num_tokens += 1;
        scheduler.running_vec_mut_for_test().push(active);
        scheduler.enqueue_exclusive("generic");
        scheduler.enqueue_barrier("reset");
        scheduler
            .enqueue_turn(turn(2, 0, &[4], None))
            .expect("enqueue after controls");
        let mut step = MockStep::default();
        step.finish.insert(1);
        assert!(matches!(
            scheduler.drive_once(&mut step).expect("drain active"),
            SchedulerAction::Stepped { .. }
        ));
        assert!(matches!(
            scheduler.drive_once(&mut step).expect("exclusive"),
            SchedulerAction::Exclusive("generic")
        ));
        assert!(matches!(
            scheduler.drive_once(&mut step).expect("barrier"),
            SchedulerAction::Barrier("reset")
        ));
        assert!(scheduler.running().is_empty());
        assert_eq!(scheduler.waiting_len(), 1);
    }

    #[test]
    fn pending_control_is_visible_before_it_becomes_executable() {
        let mut scheduler = Scheduler::<_, &str, &str>::new(1, 4).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[4], None))
            .expect("enqueue older turn");
        scheduler.enqueue_barrier("reset");
        assert!(
            scheduler.has_pending_control(),
            "model admission must pause even while an older row keeps the barrier from executing"
        );
        let mut step = MockStep::default();
        assert!(matches!(
            scheduler.drive_once(&mut step).expect("older turn runs"),
            SchedulerAction::Stepped { .. }
        ));
        assert!(scheduler.has_pending_control());
    }

    /// MUTATION: drop the `recurrent_state_reservation_active` gate in
    /// `TurnState::outstanding_scheduled_state_bytes`; the preempted row keeps
    /// reporting 70 and the `0` assertion fails.
    #[test]
    fn outstanding_scheduled_state_skips_preempted_rows_and_held_state() {
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 4).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[4], None).with_scheduled_state_reservation(100))
            .expect("enqueue 1");
        scheduler
            .enqueue_turn(turn(2, 0, &[4], None).with_scheduled_state_reservation(50))
            .expect("enqueue 2");
        let held = |seq_id: SeqId| if seq_id == 1 { 30 } else { 80 };
        assert_eq!(scheduler.outstanding_scheduled_state_bytes(held), 70);
        let victim = scheduler.take_waiting(1).expect("take victim");
        scheduler.prepend_preempted(victim);
        assert_eq!(scheduler.outstanding_scheduled_state_bytes(held), 0);
        let victim = scheduler.take_preempted().expect("resume victim");
        scheduler.ready_preempted(victim, false);
        assert_eq!(scheduler.outstanding_scheduled_state_bytes(held), 70);
    }

    #[test]
    fn later_waiter_cannot_leapfrog_preempted_fcfs_head_or_release_barrier() {
        let mut scheduler = Scheduler::<_, (), &str>::new(1, 4).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[4], None))
            .expect("enqueue victim");
        let victim = scheduler.take_waiting(1).expect("take victim");
        scheduler.prepend_preempted(victim);
        scheduler
            .enqueue_turn(turn(2, 0, &[4], None))
            .expect("enqueue later turn");
        scheduler.enqueue_barrier("reset");

        let mut step = MockStep::default();
        assert!(matches!(
            scheduler.drive_once(&mut step).expect("parked head"),
            SchedulerAction::Idle
        ));
        assert!(scheduler.running().is_empty());
        assert_eq!(scheduler.waiting_len(), 2);
        assert!(scheduler.has_pending_control());

        let victim = scheduler.take_preempted().expect("resume victim first");
        scheduler.ready_preempted(victim, false);
        let SchedulerAction::Stepped { plan, .. } = scheduler
            .drive_once(&mut step)
            .expect("resumed victim runs")
        else {
            panic!("expected resumed victim step");
        };
        assert_eq!(plan.rows[0].seq_id, 1);
    }

    #[test]
    fn cancelled_ssd_waiter_is_reaped_without_waiting_for_io() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 4).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[4], Some(Arc::clone(&cancelled))))
            .expect("enqueue restore waiter");
        scheduler
            .park_waiting_for_ssd(1)
            .expect("park restore waiter");
        scheduler
            .enqueue_turn(turn(2, 0, &[4], None))
            .expect("enqueue healthy peer");
        cancelled.store(true, Ordering::Relaxed);

        let reaped = scheduler.take_cancelled_waiters();
        assert_eq!(reaped.len(), 1);
        assert_eq!(reaped[0].seq_id, 1);
        assert_eq!(scheduler.stats().ssd_restore_waiting, 0);
        assert!(scheduler.contains_seq(2));
        assert!(!scheduler.contains_seq(1));
    }

    #[test]
    fn cancel_is_snapshotted_once_before_execute_and_membership_rebuilds() {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 2).expect("scheduler");
        for seq_id in [1, 2] {
            let flag = (seq_id == 1).then(|| cancel.clone());
            let mut request = turn(seq_id, 4, &[4], flag);
            request.token_history.push(9);
            request.num_tokens += 1;
            scheduler.enqueue_turn(request).expect("enqueue");
        }
        cancel.store(true, Ordering::Relaxed);
        let mut step = MockStep::default();
        let SchedulerAction::Stepped {
            plan, completed, ..
        } = scheduler.drive_once(&mut step).expect("step")
        else {
            panic!("expected step");
        };
        assert_eq!(
            plan.rows
                .iter()
                .map(|row| row.cancel_snapshot)
                .collect::<Vec<_>>(),
            [true, false]
        );
        assert_eq!(completed.len(), 1);
        assert_eq!(completed[0].seq_id, 1);
        assert_eq!(scheduler.running().len(), 1);
        assert_eq!(scheduler.running()[0].seq_id, 2);
    }

    #[test]
    fn global_step_cadence_and_decode_occupancy_histogram_are_non_vacuous() {
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 2).expect("scheduler");
        for seq_id in [1, 2] {
            let mut request = turn(seq_id, 4, &[4], None);
            request.token_history.push(9);
            request.num_tokens += 1;
            scheduler.enqueue_turn(request).expect("enqueue");
        }
        let mut step = MockStep::default();
        for _ in 0..4 {
            assert!(matches!(
                scheduler.drive_once(&mut step).expect("step"),
                SchedulerAction::Stepped { .. }
            ));
        }
        assert_eq!(scheduler.stats().global_steps, 4);
        assert_eq!(scheduler.stats().max_batch_occupancy, 2);
        assert_eq!(
            scheduler.stats().decode_batch_occupancy_hist.get(&2),
            Some(&4)
        );
        let js = scheduler.stats().to_js();
        assert_eq!(js.max_batch_occupancy, 2);
        assert_eq!(js.decode_batch_occupancy_hist[0].occupancy, 2);
        assert_eq!(js.decode_batch_occupancy_hist[0].steps, 4.0);
    }

    #[test]
    fn fused_greedy_epilogue_stats_require_executor_reported_engagement() {
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 2).expect("scheduler");
        for seq_id in [1, 2] {
            let mut request = turn(seq_id, 4, &[4], None);
            request.token_history.push(9);
            request.num_tokens += 1;
            scheduler.enqueue_turn(request).expect("enqueue");
        }
        let mut step = MockStep {
            executed_greedy_epilogue_batch: 2,
            ..MockStep::default()
        };
        assert!(matches!(
            scheduler.drive_once(&mut step).expect("fused step"),
            SchedulerAction::Stepped { .. }
        ));
        assert_eq!(scheduler.stats().fused_greedy_epilogue_steps, 1);
        assert_eq!(scheduler.stats().to_js().fused_greedy_epilogue_steps, 1.0);
    }

    #[test]
    fn greedy_epilogue_occupancy_cannot_exceed_executed_decode_occupancy() {
        let mut scheduler = Scheduler::<_, (), ()>::new(1, 1).expect("scheduler");
        let mut request = turn(1, 4, &[4], None);
        request.token_history.push(9);
        request.num_tokens += 1;
        scheduler.enqueue_turn(request).expect("enqueue");
        let mut step = MockStep {
            executed_greedy_epilogue_batch: 2,
            ..MockStep::default()
        };
        assert!(matches!(
            scheduler.drive_once(&mut step),
            Err(SchedulerError::InvalidResult(message))
                if message.contains("greedy epilogue occupancy 2 for 1 executed decode rows")
        ));
    }

    /// A resuming victim waits only on rows that can run before it: an
    /// earlier waiter (here parked for SSD) or a running row; a later waiter
    /// is stuck behind the victim, so waiting on it never ends.
    /// Mutation: `resume_may_wait` counts every waiter → red.
    #[test]
    fn resume_waits_only_on_turns_that_can_run_first() {
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 8).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[4], None))
            .expect("enqueue earlier waiter");
        scheduler
            .park_waiting_for_ssd(1)
            .expect("park earlier waiter");
        scheduler
            .enqueue_turn(turn(2, 0, &[4], None))
            .expect("enqueue victim");
        let mut step = MockStep::default();
        assert!(matches!(
            scheduler.drive_once(&mut step).expect("step"),
            SchedulerAction::Stepped { .. }
        ));
        let victim = scheduler.preempt_running(2).expect("preempt victim");
        assert!(scheduler.resume_may_wait(&victim));
        scheduler
            .enqueue_turn(turn(3, 0, &[4], None))
            .expect("enqueue later waiter");
        scheduler.take_waiting(1).expect("earlier waiter leaves");
        assert!(!scheduler.resume_may_wait(&victim));
        assert!(!scheduler.has_preempted());
        scheduler.prepend_preempted(victim);
        assert!(scheduler.has_preempted());
    }

    /// A blocked step beside another running turn preempts the newest one.
    /// Mutation: `reinstate_running` keeps the preemption count → red.
    /// Mutation: report every victim as not blocked → red.
    /// Mutation: treat every blocked step as alone → red (no victim).
    #[test]
    fn reinstated_victim_runs_as_if_never_preempted() {
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 8).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[4], None))
            .expect("enqueue peer");
        scheduler
            .enqueue_turn(turn(2, 0, &[4], None).with_block_reservation(2, 0, 4))
            .expect("enqueue");
        let mut step = MockStep {
            allocation_blocked: HashSet::from([2]),
            ..MockStep::default()
        };
        let SchedulerAction::Stepped {
            preempted: Some(preempted),
            blocked_alone: None,
            ..
        } = scheduler.drive_once(&mut step).expect("blocked step")
        else {
            panic!("expected a preempted victim");
        };
        let PreemptedTurn {
            turn: victim,
            blocked,
        } = *preempted;
        assert_eq!(victim.seq_id, 2);
        assert!(blocked, "the victim blocked its own step");
        assert_eq!(scheduler.stats().preemptions, 1);
        scheduler.reinstate_running(victim);
        assert_eq!(scheduler.stats().preemptions, 0);
        let turn = &scheduler.running()[1];
        assert_eq!(turn.seq_id, 2);
        assert_eq!(turn.status, TurnStatus::Running);
        assert_eq!(turn.preemptions, 0);
        assert!(turn.block_reservation_active && turn.recurrent_state_reservation_active);
        assert_eq!(turn.unallocated_reserved_blocks_for_test(), 2);
        step.allocation_blocked.clear();
        assert!(matches!(
            scheduler.drive_once(&mut step).expect("retried step"),
            SchedulerAction::Stepped {
                preempted: None,
                blocked_alone: None,
                ..
            }
        ));
    }

    /// The only running turn blocked: no turn holds memory that could come
    /// back, so it is not preempted; it stays running and the step names it.
    /// Mutation: preempt the lone turn as before → red (a victim, 1
    /// preemption).
    #[test]
    fn lone_blocked_turn_is_reported_not_preempted() {
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 8).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[4], None).with_block_reservation(2, 0, 4))
            .expect("enqueue");
        let mut step = MockStep {
            allocation_blocked: HashSet::from([1]),
            ..MockStep::default()
        };
        let SchedulerAction::Stepped {
            preempted,
            blocked_alone,
            ..
        } = scheduler.drive_once(&mut step).expect("blocked step")
        else {
            panic!("expected a step");
        };
        assert!(preempted.is_none(), "a lone turn has no one to yield to");
        assert_eq!(blocked_alone, Some(1));
        assert_eq!(scheduler.stats().preemptions, 0);
        assert_eq!(scheduler.running().len(), 1);
        assert_eq!(scheduler.running()[0].status, TurnStatus::Running);
        assert!(scheduler.take_running(1).is_some());
        assert!(scheduler.running().is_empty());
        assert_eq!(scheduler.stats().preemptions, 0);
    }

    /// A lone blocked turn beside a turn parked for SSD yields: the restore
    /// holds blocks that come back when that turn ends, so it is not alone.
    /// The victim waits on the SSD lane, and the lane, once woken, runs ahead.
    /// Mutation M1: drop `ssd_lane` from drive_once's `another_lane` → red.
    /// Mutation M2: drop `turn.ssd_lane ||` from resume_may_wait → red.
    /// Mutation M3: drop `turn.ssd_lane ||` from admit_waiting → red.
    #[test]
    fn lone_blocked_turn_beside_an_ssd_lane_yields() {
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 8).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[4], None).with_block_reservation(2, 0, 4))
            .expect("enqueue running turn");
        let mut step = MockStep::default();
        scheduler.drive_once(&mut step).expect("admit turn 1");
        scheduler
            .enqueue_turn(turn(2, 0, &[4], None).with_block_reservation(4, 4, 4))
            .expect("enqueue SSD turn");
        scheduler.park_waiting_for_ssd(2).expect("park SSD turn");
        step.allocation_blocked.insert(1);
        let SchedulerAction::Stepped {
            preempted: Some(preempted),
            blocked_alone: None,
            ..
        } = scheduler.drive_once(&mut step).expect("blocked step")
        else {
            panic!("a turn beside an SSD lane must yield, not fail alone");
        };
        let PreemptedTurn {
            turn: victim,
            blocked,
        } = *preempted;
        assert_eq!(victim.seq_id, 1);
        assert!(blocked);
        assert!(!victim.ssd_lane);
        assert!(
            scheduler.resume_may_wait(&victim),
            "the victim waits on the SSD lane"
        );
        scheduler.prepend_preempted(victim);
        scheduler
            .wake_from_ssd(2, 0, Duration::from_millis(1))
            .expect("wake");
        step.allocation_blocked.clear();
        let SchedulerAction::Stepped { plan, .. } = scheduler.drive_once(&mut step).expect("step")
        else {
            panic!("the woken SSD lane must run ahead of the victim");
        };
        assert_eq!(
            plan.rows.iter().map(|row| row.seq_id).collect::<Vec<_>>(),
            vec![2]
        );
    }

    #[test]
    fn ssd_wait_does_not_create_a_phase_queue_or_block_later_runnable_work() {
        let mut scheduler = Scheduler::<_, (), ()>::new(1, 4).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[4], None))
            .expect("enqueue SSD row");
        scheduler
            .enqueue_turn(turn(2, 0, &[4], None))
            .expect("enqueue runnable row");
        scheduler.park_waiting_for_ssd(1).expect("park SSD row");
        let mut step = MockStep::default();
        let SchedulerAction::Stepped { plan, .. } =
            scheduler.drive_once(&mut step).expect("runnable step")
        else {
            panic!("expected runnable step");
        };
        assert_eq!(plan.rows[0].seq_id, 2);
        scheduler
            .wake_from_ssd(1, 4096, Duration::from_millis(3))
            .expect("wake SSD row");
        assert_eq!(scheduler.stats().ssd_restore_waiting, 0);
        assert_eq!(scheduler.stats().ssd_restore_bytes, 4096);
        assert!(scheduler.stats().ssd_restore_wait_micros >= 3_000);
    }

    #[test]
    fn control_barrier_cannot_overtake_an_older_ssd_wait() {
        let mut scheduler = Scheduler::<_, (), &'static str>::new(1, 4).expect("scheduler");
        scheduler
            .enqueue_turn(turn(1, 0, &[4], None))
            .expect("enqueue SSD row");
        scheduler.park_waiting_for_ssd(1).expect("park SSD row");
        scheduler.enqueue_barrier("reset");

        let mut step = MockStep::default();
        assert!(matches!(
            scheduler.drive_once(&mut step).expect("idle behind SSD"),
            SchedulerAction::Idle
        ));
        scheduler
            .wake_from_ssd(1, 0, Duration::from_millis(1))
            .expect("wake SSD row");
        assert!(matches!(
            scheduler
                .drive_once(&mut step)
                .expect("older turn runs first"),
            SchedulerAction::Stepped { .. }
        ));
    }

    /// Mutation: report every victim as blocked → red.
    #[test]
    fn allocation_squeeze_preempts_exactly_one_lifo_victim_without_same_step_readmit() {
        let mut scheduler = Scheduler::<_, (), ()>::new(3, 3).expect("scheduler");
        for seq_id in [1, 2, 3] {
            let mut request = turn(seq_id, 4, &[4], None).with_block_reservation(8, 4, 1);
            request.token_history.push(9);
            request.num_tokens += 1;
            scheduler.enqueue_turn(request).expect("enqueue");
        }
        let mut step = MockStep::default();
        step.allocation_blocked.insert(1);
        let SchedulerAction::Stepped {
            plan, preempted, ..
        } = scheduler.drive_once(&mut step).expect("squeeze step")
        else {
            panic!("expected step");
        };
        assert_eq!(
            plan.rows.iter().map(|row| row.seq_id).collect::<Vec<_>>(),
            [1, 2, 3]
        );
        let PreemptedTurn {
            turn: victim,
            blocked,
        } = *preempted.expect("one victim");
        assert_eq!(victim.seq_id, 3, "newest running row is the LIFO victim");
        assert!(!blocked, "row 1 blocked, not the victim");
        assert_eq!(victim.status, TurnStatus::Preempted);
        assert!(!victim.block_reservation_active);
        assert_eq!(victim.preemptions, 1);
        assert_eq!(
            scheduler
                .running()
                .iter()
                .map(|turn| turn.seq_id)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(
            scheduler.waiting_len(),
            0,
            "victim is returned to the model before requeue"
        );
        assert_eq!(scheduler.stats().preemptions, 1);

        scheduler.prepend_preempted(victim);
        step.allocation_blocked.clear();
        let SchedulerAction::Stepped { plan, .. } =
            scheduler.drive_once(&mut step).expect("survivor retry")
        else {
            panic!("expected survivor step");
        };
        assert_eq!(
            plan.rows.iter().map(|row| row.seq_id).collect::<Vec<_>>(),
            [1, 2],
            "preempted row cannot re-enter until model-specific resume preparation"
        );
        let mut victim = scheduler.take_preempted().expect("preempted victim");
        victim.num_computed_tokens = 4; // deepest verified hot-prefix hit
        victim.block_materialized_blocks = 4;
        scheduler.ready_preempted(victim, false);
        assert_eq!(scheduler.waiting_len(), 1);
    }

    #[test]
    fn ssd_escalation_requires_a_long_prefix_and_measured_cost_win() {
        let fast_restore = (64 * 1024 * 1024, 20_000);
        let slow_prefill = (4096, 400_000);
        assert_eq!(
            select_preemption_mode(
                32 * 16,
                16,
                64 * 1024,
                slow_prefill.0,
                slow_prefill.1,
                fast_restore.0,
                fast_restore.1,
            ),
            PreemptionMode::Recompute,
            "short prefixes do not pay SSD fixed/capture overhead"
        );
        assert_eq!(
            select_preemption_mode(
                128 * 16,
                16,
                64 * 1024,
                slow_prefill.0,
                slow_prefill.1,
                fast_restore.0,
                fast_restore.1,
            ),
            PreemptionMode::Ssd,
            "a long prefix escalates when measured restore throughput wins"
        );
        assert_eq!(
            select_preemption_mode(128 * 16, 16, 64 * 1024, 0, 0, 0, 0),
            PreemptionMode::Recompute,
            "missing measurements fail closed to recompute"
        );
        assert_eq!(
            select_preemption_mode(
                128 * 16,
                16,
                64 * 1024,
                4096,
                40_000,
                64 * 1024 * 1024,
                800_000,
            ),
            PreemptionMode::Recompute,
            "the cost branch rejects a measured SSD loss"
        );
    }

    #[test]
    fn prefill_preemption_replays_the_original_prompt_and_still_samples() {
        let mut request = turn(9, 2, &[2, 4], None).with_block_reservation(8, 2, 1);
        let replay =
            install_preemption_replay(&mut request, &[1, 2, 3, 4], 3).expect("prefill replay");
        assert_eq!(replay.tokens, [1, 2, 3, 4]);
        assert_eq!(replay.cached_prefix, 0);
        assert!(!replay.suppress_sample);
        assert_eq!(request.num_computed_tokens, 0);
        assert_eq!(request.num_tokens, 4);
        assert_eq!(request.prompt_tokens, 4);
        assert_eq!(request.pinned_prefill_breaks, [3, 4]);
        assert_eq!(request.block_materialized_blocks, 0);
        assert!(!request.block_reservation_active);
    }

    #[test]
    fn decode_preemption_replays_only_computed_history_and_keeps_pending_token() {
        let mut request = turn(10, 4, &[4], None).with_block_reservation(8, 4, 1);
        request.token_history.push(99);
        request.num_tokens += 1;
        let replay =
            install_preemption_replay(&mut request, &[1, 2, 3, 4], 2).expect("decode replay");
        assert_eq!(replay.tokens, [1, 2, 3, 4]);
        assert!(replay.suppress_sample);
        assert_eq!(request.token_history, [1, 2, 3, 4, 99]);
        assert_eq!(request.num_computed_tokens, 0);
        assert_eq!(request.num_tokens, 5);
        assert_eq!(request.prompt_tokens, 4);
        assert_eq!(request.pinned_prefill_breaks, [2, 4]);
    }

    #[test]
    fn hybrid_memory_admission_charges_blocks_and_state_to_one_budget() {
        const MIB: u64 = 1024 * 1024;
        let telemetry = MemoryTelemetry {
            capacity_bytes: 1024 * MIB,
            free_bytes: 800 * MIB,
            reclaimable_bytes: 0,
        };
        let admitted =
            memory_admission_decision(telemetry, 2, 1, 16 * MIB, 335 * MIB, 335 * MIB, true, 0.05);
        assert!(admitted.admitted);
        assert_eq!(admitted.reserved_block_bytes, 48 * MIB);
        assert_eq!(admitted.reserved_state_bytes, 670 * MIB);
        assert_eq!(
            admitted.watermark_bytes,
            ((1024 * MIB) as f64 * 0.05).ceil() as u64
        );

        let blocks_only_would_fit_but_state_does_not =
            memory_admission_decision(telemetry, 2, 1, 16 * MIB, 670 * MIB, 335 * MIB, true, 0.05);
        assert!(!blocks_only_would_fit_but_state_does_not.admitted);
    }

    #[test]
    fn resident_recurrent_table_bytes_survive_an_empty_scheduler_queue() {
        const MIB: u64 = 1024 * 1024;
        let telemetry = MemoryTelemetry {
            capacity_bytes: 1024 * MIB,
            free_bytes: 800 * MIB,
            reclaimable_bytes: 0,
        };
        let mut scheduler = Scheduler::<(), (), ()>::new(2, 2).expect("scheduler");
        let decision = scheduler.try_reserve_memory(telemetry, 0, 0, 335 * MIB, 335 * MIB, 0.05);
        assert!(decision.admitted);
        assert_eq!(decision.reserved_state_bytes, 670 * MIB);
        assert_eq!(scheduler.stats().reserved_state_bytes, 670 * MIB);
    }

    #[test]
    fn unified_memory_admission_preserves_block_telemetry() {
        let telemetry = MemoryTelemetry {
            capacity_bytes: 100 * 4096,
            free_bytes: 70 * 4096,
            reclaimable_bytes: 5 * 4096,
        };
        let mut scheduler = Scheduler::<(), (), ()>::new(2, 2).expect("scheduler");
        let decision = scheduler.try_reserve_memory(telemetry, 3, 4096, 0, 0, 0.05);

        assert!(decision.admitted);
        assert_eq!(scheduler.stats().block_capacity, 100);
        assert_eq!(scheduler.stats().free_blocks, 70);
        assert_eq!(scheduler.stats().reclaimable_blocks, 5);
        assert_eq!(scheduler.stats().allocated_blocks, 30);
        assert_eq!(scheduler.stats().watermark_blocks, 0);
        assert_eq!(scheduler.stats().reserved_blocks, 3);
    }

    #[test]
    fn hybrid_observation_replaces_stale_candidate_reservation() {
        let blocks = BlockTelemetry {
            total_blocks: 100,
            free_blocks: 70,
            reclaimable_blocks: 5,
            allocated_blocks: 30,
        };
        let mut scheduler = Scheduler::<(), (), ()>::new(2, 2).expect("scheduler");
        assert!(
            scheduler
                .try_reserve_memory(
                    MemoryTelemetry {
                        capacity_bytes: 100 * 4096,
                        free_bytes: 70 * 4096,
                        reclaimable_bytes: 5 * 4096,
                    },
                    3,
                    4096,
                    0,
                    0,
                    0.05,
                )
                .admitted
        );
        assert_eq!(scheduler.stats().reserved_blocks, 3);

        let observed = scheduler.observe_hybrid_memory(blocks, 4096, 0, 0.05);
        assert!(observed.admitted);
        assert_eq!(scheduler.stats().reserved_blocks, 0);
        assert_eq!(scheduler.stats().allocated_blocks, 30);
    }

    #[test]
    fn eight_gemma_state_candidates_admit_two_and_defer_six() {
        const MIB: u64 = 1024 * 1024;
        const GEMMA_STATE: u64 = 335 * MIB;
        let telemetry = MemoryTelemetry {
            capacity_bytes: 1024 * MIB,
            free_bytes: 760 * MIB,
            reclaimable_bytes: 0,
        };
        let mut scheduler = Scheduler::<_, (), ()>::new(8, 8).expect("scheduler");
        let mut admitted = Vec::new();
        let mut deferred = Vec::new();
        for seq_id in 1..=8 {
            let decision = scheduler.try_reserve_memory(telemetry, 0, 0, 0, GEMMA_STATE, 0.05);
            if decision.admitted {
                scheduler
                    .enqueue_turn(
                        turn(seq_id, 1, &[1], None).with_recurrent_state_reservation(GEMMA_STATE),
                    )
                    .unwrap();
                admitted.push(seq_id);
            } else {
                deferred.push(seq_id);
            }
        }
        assert_eq!(admitted, [1, 2]);
        assert_eq!(deferred, [3, 4, 5, 6, 7, 8]);
        assert_eq!(scheduler.waiting_len(), 2);
        assert_eq!(scheduler.stats().admission_deferred_state, 6);
        assert_eq!(scheduler.stats().reserved_state_bytes, 3 * GEMMA_STATE);
    }

    /// A whole-prompt prefill row (a cold Flash Next turn in group mode)
    /// ignores the token budget, is its step's only prefill row, and waits
    /// while another turn's prefill row is planned ahead of it; every other
    /// turn keeps the 1024-slice grid under the shared budget.
    /// MUTATION: `build_plan` subtracts the whole row from the budget ->
    /// u32 underflow (debug panic) on the 6219-token row.
    #[test]
    fn a_whole_prompt_row_ignores_the_budget_and_is_the_steps_only_prefill_row() {
        let running = |seq_id: SeqId, prompt: usize, breaks: Vec<u32>, whole: bool| {
            let mut turn =
                TurnState::new(seq_id, vec![1; prompt], 0, breaks, None, "payload").expect("turn");
            turn.status = TurnStatus::Running;
            turn.whole_prompt_prefill = whole;
            turn
        };
        let rows = |plan: &StepPlan| {
            plan.rows
                .iter()
                .map(|row| (row.seq_id, row.kind, row.num_tokens))
                .collect::<Vec<_>>()
        };
        // A decode peer runs its row first; the cold turn's whole prompt
        // follows in one row, past the 2048 budget.
        let mut scheduler = Scheduler::<_, (), ()>::new(4, 2048).unwrap();
        let mut peer = running(1, 4, vec![4], false);
        peer.num_computed_tokens = 4;
        peer.token_history.push(9);
        peer.num_tokens += 1;
        scheduler.running_vec_mut_for_test().push(peer);
        scheduler
            .running_vec_mut_for_test()
            .push(running(2, 6219, vec![6219], true));
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [(1, StepKind::Decode, 1), (2, StepKind::Prefill, 6219)]
        );
        // Two warm turns: 1024 each, 2048 per step.
        let mut scheduler = Scheduler::<_, (), ()>::new(4, 2048).unwrap();
        scheduler
            .running_vec_mut_for_test()
            .push(running(3, 3000, vec![1024, 2048, 3000], false));
        scheduler
            .running_vec_mut_for_test()
            .push(running(4, 3000, vec![1024, 2048, 3000], false));
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [(3, StepKind::Prefill, 1024), (4, StepKind::Prefill, 1024)]
        );
        // A warm prefill row ahead of the cold turn: the cold turn waits.
        let mut scheduler = Scheduler::<_, (), ()>::new(4, 2048).unwrap();
        scheduler
            .running_vec_mut_for_test()
            .push(running(5, 3000, vec![1024, 2048, 3000], false));
        scheduler
            .running_vec_mut_for_test()
            .push(running(6, 6219, vec![6219], true));
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [(5, StepKind::Prefill, 1024)]
        );
        // The cold turn ahead: no other prefill row joins its step.
        let mut scheduler = Scheduler::<_, (), ()>::new(4, 2048).unwrap();
        scheduler
            .running_vec_mut_for_test()
            .push(running(7, 6219, vec![6219], true));
        scheduler
            .running_vec_mut_for_test()
            .push(running(8, 3000, vec![1024, 2048, 3000], false));
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [(7, StepKind::Prefill, 6219)]
        );
    }

    /// A family-pinned prefill turn (`exact_prefill_breaks`, from
    /// `scheduler_prefill_ends`) never gets shaved off-grid when remaining step
    /// budget is smaller than its next boundary: it defers behind an earlier
    /// prefill row and runs its full pinned slice on a subsequent step (or runs
    /// its full slice when it is the step's first prefill row), while turns
    /// without `exact_prefill_breaks` keep `.min(budget)` slicing.
    #[test]
    fn exact_prefill_breaks_defer_instead_of_shaving_below_row_limit() {
        let running = |seq_id: SeqId, prompt: usize, breaks: Vec<u32>, exact: bool| {
            let mut turn =
                TurnState::new(seq_id, vec![1; prompt], 0, breaks, None, "payload").expect("turn");
            turn.status = TurnStatus::Running;
            turn.exact_prefill_breaks = exact;
            turn
        };
        let decoding = |seq_id: SeqId| {
            let mut peer = running(seq_id, 4, vec![4], false);
            peer.num_computed_tokens = 4;
            peer.token_history.push(9);
            peer.num_tokens += 1;
            peer
        };
        let rows = |plan: &StepPlan| {
            plan.rows
                .iter()
                .map(|row| (row.seq_id, row.kind, row.token_start, row.num_tokens))
                .collect::<Vec<_>>()
        };

        // 1 Decode + 2 exact-pinned Prefills (1024-token slices) under budget=2048:
        // Decode consumes 1 (budget=2047), Prefill A takes 1024 (budget=1023),
        // and Prefill B MUST defer rather than shaving to off-grid 1023.
        let mut scheduler = Scheduler::<_, (), ()>::new(4, 2048).unwrap();
        scheduler.running_vec_mut_for_test().push(decoding(1));
        scheduler
            .running_vec_mut_for_test()
            .push(running(2, 1760, vec![1024, 1760], true));
        scheduler
            .running_vec_mut_for_test()
            .push(running(3, 3072, vec![1024, 2048, 3072], true));
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [(1, StepKind::Decode, 4, 1), (2, StepKind::Prefill, 0, 1024)]
        );

        // Once Prefill A reaches its shorter 736-token tail (1024..1760), round-robin
        // rotates to Prefill B first (exact 1024), and remaining budget after
        // Decode(1) + Prefill B(1024) is 1023 >= 736, so Prefill A's tail also fits
        // on-grid in the same step.
        scheduler.running_vec_mut_for_test()[1].num_computed_tokens = 1024;
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [
                (1, StepKind::Decode, 4, 1),
                (3, StepKind::Prefill, 0, 1024),
                (2, StepKind::Prefill, 1024, 736),
            ]
        );

        // Once Prefill A finishes prefill (transitions to Decode), Prefill B continues
        // on its exact 1024 boundary (1024..2048).
        scheduler.running_vec_mut_for_test()[1].num_computed_tokens = 1760;
        scheduler.running_vec_mut_for_test()[1]
            .token_history
            .push(9);
        scheduler.running_vec_mut_for_test()[1].num_tokens += 1;
        scheduler.running_vec_mut_for_test()[2].num_computed_tokens = 1024;
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [
                (1, StepKind::Decode, 4, 1),
                (2, StepKind::Decode, 1760, 1),
                (3, StepKind::Prefill, 1024, 1024),
            ]
        );

        // Forward progress when the first exact prefill slice exceeds remaining budget
        // (either with no prior rows or only decoding rows): run the full pinned slice
        // and exhaust remaining budget so a second prefill row still defers.
        let mut small_budget = Scheduler::<_, (), ()>::new(4, 512).unwrap();
        small_budget
            .running_vec_mut_for_test()
            .push(running(10, 2048, vec![1024, 2048], true));
        small_budget
            .running_vec_mut_for_test()
            .push(running(11, 2048, vec![1024, 2048], true));
        assert_eq!(
            rows(&small_budget.build_plan_for_test(None)),
            [(10, StepKind::Prefill, 0, 1024)]
        );

        let mut decode_plus_large = Scheduler::<_, (), ()>::new(4, 1024).unwrap();
        decode_plus_large
            .running_vec_mut_for_test()
            .push(decoding(20));
        decode_plus_large.running_vec_mut_for_test().push(running(
            21,
            2048,
            vec![1024, 2048],
            true,
        ));
        decode_plus_large.running_vec_mut_for_test().push(running(
            22,
            2048,
            vec![1024, 2048],
            true,
        ));
        assert_eq!(
            rows(&decode_plus_large.build_plan_for_test(None)),
            [
                (20, StepKind::Decode, 4, 1),
                (21, StepKind::Prefill, 0, 1024),
            ]
        );

        // Non-exact turns (`exact_prefill_breaks == false`, e.g. default fixed chunking)
        // preserve existing `.min(budget)` behavior verbatim.
        let mut non_exact = Scheduler::<_, (), ()>::new(4, 2048).unwrap();
        non_exact.running_vec_mut_for_test().push(decoding(30));
        non_exact
            .running_vec_mut_for_test()
            .push(running(31, 3072, vec![1024, 2048, 3072], false));
        non_exact
            .running_vec_mut_for_test()
            .push(running(32, 3072, vec![1024, 2048, 3072], false));
        assert_eq!(
            rows(&non_exact.build_plan_for_test(None)),
            [
                (30, StepKind::Decode, 4, 1),
                (31, StepKind::Prefill, 0, 1024),
                (32, StepKind::Prefill, 0, 1023),
            ]
        );
    }

    /// When contending `exact_prefill_breaks` rows cannot both fit beside a
    /// decoding row, the scheduler rotates across exact prefill turns in
    /// round-robin order so a short Turn B is not starved behind all slices of
    /// a long Turn A.
    #[test]
    fn exact_prefill_breaks_round_robin_fairness_across_contending_prefills() {
        let running = |seq_id: SeqId, prompt: usize, breaks: Vec<u32>, exact: bool| {
            let mut turn =
                TurnState::new(seq_id, vec![1; prompt], 0, breaks, None, "payload").expect("turn");
            turn.status = TurnStatus::Running;
            turn.exact_prefill_breaks = exact;
            turn
        };
        let mut decode_peer = running(1, 4, vec![4], false);
        decode_peer.num_computed_tokens = 4;
        decode_peer.token_history.push(9);
        decode_peer.num_tokens += 1;

        let rows = |plan: &StepPlan| {
            plan.rows
                .iter()
                .map(|row| (row.seq_id, row.kind, row.token_start, row.num_tokens))
                .collect::<Vec<_>>()
        };

        // 1 active Decode + Turn A (4096 tokens, 4x1024 exact slices) + Turn B
        // (1024 tokens, 1x1024 exact slice) under budget = 2048.
        let mut scheduler = Scheduler::<_, (), ()>::new(4, 2048).unwrap();
        scheduler.running_vec_mut_for_test().push(decode_peer);
        scheduler.running_vec_mut_for_test().push(running(
            2,
            4096,
            vec![1024, 2048, 3072, 4096],
            true,
        ));
        scheduler
            .running_vec_mut_for_test()
            .push(running(3, 1024, vec![1024], true));

        // Step 1: Decode(1) + Turn A(0..1024); Turn B defers (1023 < 1024).
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [(1, StepKind::Decode, 4, 1), (2, StepKind::Prefill, 0, 1024)]
        );
        scheduler.running_vec_mut_for_test()[1].num_computed_tokens = 1024;

        // Step 2: Round-robin advances past Turn A so Turn B runs its full
        // 1024-token slice immediately instead of waiting behind Turn A's
        // remaining 3 slices.
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [(1, StepKind::Decode, 4, 1), (3, StepKind::Prefill, 0, 1024)]
        );
        scheduler.running_vec_mut_for_test()[2].num_computed_tokens = 1024;
        scheduler.running_vec_mut_for_test()[2]
            .token_history
            .push(9);
        scheduler.running_vec_mut_for_test()[2].num_tokens += 1;

        // Step 3: Turn B is now decoding and Turn A resumes on-grid at 1024..2048.
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [
                (1, StepKind::Decode, 4, 1),
                (3, StepKind::Decode, 1024, 1),
                (2, StepKind::Prefill, 1024, 1024),
            ]
        );
    }

    /// With unequal exact slices `[A(1024), B(2048), C(1024)]` under
    /// `budget = 2048`, Step 1 packs A and C and defers B; recording the first
    /// deferred exact row guarantees B starts Step 2 and runs its full 2048
    /// slice instead of starving behind narrower turns.
    #[test]
    fn exact_prefill_breaks_unequal_slices_do_not_starve_wide_turn() {
        let running = |seq_id: SeqId, prompt: usize, breaks: Vec<u32>| {
            let mut turn =
                TurnState::new(seq_id, vec![1; prompt], 0, breaks, None, "payload").expect("turn");
            turn.status = TurnStatus::Running;
            turn.exact_prefill_breaks = true;
            turn
        };
        let rows = |plan: &StepPlan| {
            plan.rows
                .iter()
                .map(|row| (row.seq_id, row.kind, row.token_start, row.num_tokens))
                .collect::<Vec<_>>()
        };

        let mut scheduler = Scheduler::<_, (), ()>::new(4, 2048).unwrap();
        scheduler
            .running_vec_mut_for_test()
            .push(running(1, 2048, vec![1024, 2048]));
        scheduler
            .running_vec_mut_for_test()
            .push(running(2, 4096, vec![2048, 4096]));
        scheduler
            .running_vec_mut_for_test()
            .push(running(3, 2048, vec![1024, 2048]));

        // Step 1: A(1024) runs, B(2048) defers (`first_deferred_exact = Some(2)`),
        // C(1024) fits in the remaining 1024 budget.
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [
                (1, StepKind::Prefill, 0, 1024),
                (3, StepKind::Prefill, 0, 1024),
            ]
        );
        scheduler.running_vec_mut_for_test()[0].num_computed_tokens = 1024;
        scheduler.running_vec_mut_for_test()[2].num_computed_tokens = 1024;

        // Step 2: Cursor starts at deferred B(2048); B runs its full 2048 slice
        // and exhausts budget, recording C (next in ring) as first deferred.
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [(2, StepKind::Prefill, 0, 2048)]
        );
        scheduler.running_vec_mut_for_test()[1].num_computed_tokens = 2048;

        // Step 3: Cursor starts at C(1024), packs C(1024) + A(1024), and defers B.
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [
                (3, StepKind::Prefill, 1024, 1024),
                (1, StepKind::Prefill, 1024, 1024),
            ]
        );
        scheduler.running_vec_mut_for_test()[0].num_computed_tokens = 2048;
        scheduler.running_vec_mut_for_test()[2].num_computed_tokens = 2048;

        // Step 4: B finishes its second 2048 slice.
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [(2, StepKind::Prefill, 2048, 2048)]
        );
    }

    /// A decoding turn that previously had `exact_prefill_breaks` (even if it
    /// had been stored in `next_exact_prefill_seq` before finishing prefill)
    /// must never reorder non-exact prefill turns `[N1, E, N2]`: N1 still runs
    /// ahead of N2.
    #[test]
    fn decoding_exact_turn_does_not_reorder_non_exact_prefills() {
        let running = |seq_id: SeqId, prompt: usize, breaks: Vec<u32>, exact: bool| {
            let mut turn =
                TurnState::new(seq_id, vec![1; prompt], 0, breaks, None, "payload").expect("turn");
            turn.status = TurnStatus::Running;
            turn.exact_prefill_breaks = exact;
            turn
        };
        let rows = |plan: &StepPlan| {
            plan.rows
                .iter()
                .map(|row| (row.seq_id, row.kind, row.token_start, row.num_tokens))
                .collect::<Vec<_>>()
        };

        let mut scheduler = Scheduler::<_, (), ()>::new(4, 1536).unwrap();
        scheduler
            .running_vec_mut_for_test()
            .push(running(1, 3072, vec![1024, 2048, 3072], false));
        scheduler
            .running_vec_mut_for_test()
            .push(running(2, 1024, vec![1024], true));
        scheduler
            .running_vec_mut_for_test()
            .push(running(3, 3072, vec![1024, 2048, 3072], false));

        // Step 1: N1 takes 1024 (budget=512), E(1024) defers (`next_exact_prefill_seq = Some(2)`),
        // N2 takes the remaining 512.
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [
                (1, StepKind::Prefill, 0, 1024),
                (3, StepKind::Prefill, 0, 512),
            ]
        );
        scheduler.running_vec_mut_for_test()[0].num_computed_tokens = 1024;
        scheduler.running_vec_mut_for_test()[2].num_computed_tokens = 512;

        // Now E finishes prefill and moves to Decode while `next_exact_prefill_seq`
        // still points to E (seq 2).
        scheduler.running_vec_mut_for_test()[1].num_computed_tokens = 1024;
        scheduler.running_vec_mut_for_test()[1]
            .token_history
            .push(9);
        scheduler.running_vec_mut_for_test()[1].num_tokens += 1;

        // Step 2: E is no longer prefilling, so `start_idx` falls back to 0 and
        // non-exact N1 strictly runs ahead of N2.
        assert_eq!(
            rows(&scheduler.build_plan_for_test(None)),
            [
                (2, StepKind::Decode, 1024, 1),
                (1, StepKind::Prefill, 1024, 1024),
                (3, StepKind::Prefill, 512, 511),
            ]
        );
    }

    /// Splash `Engine::laneToYield`: the running lane of the lowest rank
    /// yields; a prefilling lane before a decoding one, then fewer
    /// completed tokens, then the newest.
    /// Mutation Y1: the newest running turn (`rposition`) → red (3, the
    /// newest, decoding with 900 completed, instead of 2).
    #[test]
    fn yield_order_follows_rank() {
        // (seq, prompt, computed, arrival)
        let lanes = |turns: &[(SeqId, u32, u32, u64)]| {
            let mut scheduler = Scheduler::<_, (), ()>::new(4, 64).expect("scheduler");
            for &(seq, prompt, computed, arrival) in turns {
                let mut turn = TurnState::new(
                    seq,
                    vec![1; prompt as usize],
                    0,
                    Vec::new(),
                    None,
                    "payload",
                )
                .expect("turn");
                turn.num_computed_tokens = computed;
                turn.num_tokens = computed.max(prompt) + u32::from(computed >= prompt);
                turn.set_arrival_order_for_test(arrival);
                turn.status = TurnStatus::Running;
                scheduler.running_vec_mut_for_test().push(turn);
            }
            scheduler.lane_to_yield()
        };
        assert_eq!(
            lanes(&[(1, 800, 900, 0), (2, 1000, 300, 1), (3, 1000, 100, 2)]),
            Some(3)
        );
        assert_eq!(
            lanes(&[(1, 100, 500, 0), (2, 100, 200, 1), (3, 100, 900, 2)]),
            Some(2)
        );
        assert_eq!(lanes(&[(1, 1000, 100, 0), (2, 1000, 100, 1)]), Some(2));
    }

    type Measured = Scheduler<&'static str, (), ()>;

    fn measured_scheduler(native_window: u32, decode_share: f64) -> Measured {
        let scheduler = Scheduler::new(10, PREFILL_CHUNK_ROWS)
            .expect("scheduler")
            .with_measured_prefill_cut(MeasuredConfig {
                native_window,
                decode_share,
            });
        assert!(scheduler.measures_prefill_cut());
        scheduler
    }

    /// A running turn with an `n`-token prompt, `computed` of it done; its
    /// arrival is the push order.
    fn push_prefill(scheduler: &mut Measured, seq: SeqId, n: u32, computed: u32) {
        let mut turn = TurnState::new(seq, vec![1; n as usize], computed, Vec::new(), None, "p")
            .expect("turn");
        turn.status = TurnStatus::Running;
        turn.set_arrival_order_for_test(scheduler.take_order_for_test());
        scheduler.running_vec_mut_for_test().push(turn);
    }

    /// A running turn decoding past its 4-token prompt.
    fn push_decoder(scheduler: &mut Measured, seq: SeqId) {
        push_prefill(scheduler, seq, 4, 4);
        let turn = scheduler
            .running_vec_mut_for_test()
            .last_mut()
            .expect("decoder");
        turn.token_history.push(9);
        turn.num_tokens += 1;
    }

    fn running_mut(scheduler: &mut Measured, seq: SeqId) -> &mut TurnState<&'static str> {
        scheduler.running_turn_mut(seq).expect("running turn")
    }

    fn measured(scheduler: &Measured) -> Option<MeasuredUnit> {
        scheduler.measured_unit_for_test()
    }

    fn decode_debt(scheduler: &Measured) -> f64 {
        scheduler.decode_debt_ms_for_test()
    }

    /// Each row as (seq, start, end).
    fn spans(plan: &StepPlan) -> Vec<(SeqId, u32, u32)> {
        plan.rows
            .iter()
            .map(|row| {
                (
                    row.seq_id,
                    row.token_start,
                    row.token_start + row.num_tokens,
                )
            })
            .collect()
    }

    /// Prefill rows take `num_tokens × micros_per_row` (none for `untimed`
    /// lanes) and sample at their prompt's end; decode rows sample one
    /// token in `decode_micros` together; a cancelled row fails as the
    /// hybrid executor fails it.
    #[derive(Default)]
    struct TimedStep {
        micros_per_row: u64,
        decode_micros: u64,
        untimed: HashSet<SeqId>,
        /// Decoders whose next row ends their turn.
        finishing: HashSet<SeqId>,
        /// A unit run in passes takes this many; each pass takes the next
        /// wall of `pass_walls` (its last one again once they run out).
        passes_per_unit: u32,
        pass_walls: VecDeque<u64>,
        passes_left: HashMap<SeqId, u32>,
        /// Host I/O wait (µs) reported on `StepResult::prefill_io_wait_micros`.
        prefill_io_wait_micros: u64,
    }

    impl StepExecutor<&'static str> for TimedStep {
        type Error = String;

        fn execute(
            &mut self,
            plan: &StepPlan,
            running: &mut [TurnState<&'static str>],
        ) -> Result<StepResult, Self::Error> {
            let mut prefill_wall_micros = 0;
            let mut decode_rows = 0;
            let rows = plan
                .rows
                .iter()
                .map(|row| {
                    let mut result = RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: row.num_tokens,
                        generated_token: None,
                        speculative: None,
                        finished: row.cancel_snapshot,
                        allocation_blocked: false,
                        prefill_micros: 0,
                        prefill_in_flight: false,
                    };
                    if row.cancel_snapshot {
                        return result;
                    }
                    match row.kind {
                        StepKind::Decode => {
                            decode_rows += 1;
                            result.generated_token = Some(9);
                            result.finished = self.finishing.contains(&row.seq_id);
                        }
                        StepKind::Prefill => {
                            let turn = running
                                .iter()
                                .find(|turn| turn.seq_id == row.seq_id)
                                .expect("planned turn");
                            if plan.prefill_pass_ms.is_some() && turn.prefill_passes {
                                let left = self
                                    .passes_left
                                    .entry(row.seq_id)
                                    .or_insert(self.passes_per_unit.max(1));
                                *left -= 1;
                                let wall = if self.pass_walls.len() > 1 {
                                    self.pass_walls.pop_front()
                                } else {
                                    self.pass_walls.front().copied()
                                }
                                .unwrap_or(1);
                                result.prefill_micros = wall;
                                prefill_wall_micros += wall;
                                if *left > 0 {
                                    result.num_computed_tokens = 0;
                                    result.prefill_in_flight = true;
                                    return result;
                                }
                                self.passes_left.remove(&row.seq_id);
                                if row.token_start + row.num_tokens == turn.prompt_tokens {
                                    result.generated_token = Some(9);
                                }
                                return result;
                            }
                            if row.token_start + row.num_tokens == turn.prompt_tokens {
                                result.generated_token = Some(9);
                            }
                            // A held unit run to its end without a budget
                            // takes one more pass's wall.
                            if self.passes_left.remove(&row.seq_id).is_some() {
                                let wall = self.pass_walls.front().copied().unwrap_or(1);
                                result.prefill_micros = wall;
                                prefill_wall_micros += wall;
                                return result;
                            }
                            if !self.untimed.contains(&row.seq_id) {
                                result.prefill_micros =
                                    u64::from(row.num_tokens) * self.micros_per_row;
                            }
                            prefill_wall_micros += result.prefill_micros;
                        }
                    }
                    result
                })
                .collect();
            Ok(StepResult {
                rows,
                executed_decode_batch: decode_rows,
                executed_greedy_epilogue_batch: 0,
                rows_alloc_evicted: 0,
                prefill_wall_micros,
                prefill_io_wait_micros: self.prefill_io_wait_micros.min(prefill_wall_micros),
                decode_wall_micros: if decode_rows > 0 {
                    self.decode_micros
                } else {
                    0
                },
            })
        }
    }

    fn timed(micros_per_row: u64) -> TimedStep {
        TimedStep {
            micros_per_row,
            ..TimedStep::default()
        }
    }

    fn step(scheduler: &mut Measured, executor: &mut TimedStep) -> StepPlan {
        let SchedulerAction::Stepped { plan, .. } = scheduler.drive_once(executor).expect("step")
        else {
            panic!("expected a step");
        };
        plan
    }

    /// A running prefill whose contended units run in passes.
    fn push_pass_prefill(scheduler: &mut Measured, seq: SeqId, n: u32, computed: u32) {
        push_prefill(scheduler, seq, n, computed);
        running_mut(scheduler, seq).prefill_passes = true;
    }

    fn passes(per_unit: u32, walls: &[u64], decode_micros: u64) -> TimedStep {
        TimedStep {
            micros_per_row: 100,
            decode_micros,
            passes_per_unit: per_unit,
            pass_walls: walls.iter().copied().collect(),
            ..TimedStep::default()
        }
    }

    /// Beside a decoding lane a pass lane's unit is the lone unit
    /// (2048 rows, no cut, no joiner), run with the pass budget.
    /// Mutation: a pass lane takes `cut_rows` → red (512 rows).
    #[test]
    fn a_contended_pass_unit_keeps_the_lone_rows() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 2);
        push_pass_prefill(&mut scheduler, 1, 40_000, 0);
        push_prefill(&mut scheduler, 3, 300, 0);
        running_mut(&mut scheduler, 3).prefill_passes = true;
        let plan = scheduler.build_plan_for_test(None);
        assert!(plan.contended);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (3, 0, 300)]);
        assert_eq!(plan.prefill_pass_ms, Some(PREFILL_PASS_MS));
        running_mut(&mut scheduler, 3).num_computed_tokens = 300;
        running_mut(&mut scheduler, 3).status = TurnStatus::Draining;
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (1, 0, 2048)]);
        assert_eq!(plan.leader_cut, None);
        assert_eq!(plan.prefill_pass_ms, Some(PREFILL_PASS_MS));
    }

    /// Under `PrefillUnit::Measured`, a turn with `exact_prefill_breaks` keeps
    /// its exact canonical slice width (never shaved under `pair_bound` or
    /// `cut_rows`), runs with `prefill_pass_ms = Some(100)` when contended
    /// with `prefill_passes = true`, and refuses joiners while `passes` is true.
    /// Mutation: drop `exact_slice_rows` in `plan_unit` → red (runs 2048 or
    /// shaves to 512 off-grid).
    #[test]
    fn measured_exact_prefill_breaks_keep_canonical_width_and_pass_budget() {
        // 1. Large native window where pair_bound easily fits two 1024-token slices:
        // contended `exact_prefill_breaks` + `prefill_passes` keeps exact 1024 width,
        // sets `prefill_pass_ms = Some(100)`, and blocks joiners while `passes` is true.
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 2);
        for seq in [1u32, 3u32] {
            let mut turn = TurnState::new(
                seq,
                vec![1; 4096],
                0,
                vec![1024, 2048, 3072, 4096],
                None,
                "p",
            )
            .expect("turn");
            turn.status = TurnStatus::Running;
            turn.set_arrival_order_for_test(scheduler.take_order_for_test());
            turn.exact_prefill_breaks = true;
            turn.prefill_passes = true;
            scheduler.running_vec_mut_for_test().push(turn);
        }
        let plan = scheduler.build_plan_for_test(None);
        assert!(plan.contended);
        assert_eq!(plan.prefill_pass_ms, Some(PREFILL_PASS_MS));
        assert_eq!(plan.leader_cut, None);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (1, 0, 1024)]);

        // Uncontended: no pass budget; both leader and joiner keep their exact 1024 width
        // (never widened to PREFILL_CHUNK_ROWS = 2048 or shaved off-grid).
        running_mut(&mut scheduler, 2).status = TurnStatus::Draining;
        let plan = scheduler.build_plan_for_test(None);
        assert!(!plan.contended);
        assert_eq!(plan.prefill_pass_ms, None);
        assert_eq!(plan.leader_cut, None);
        assert_eq!(spans(&plan), vec![(1, 0, 1024), (3, 0, 1024)]);

        // 2. Deep position exceeding `pair_bound` on `native_window = 4096`:
        // without `exact_slice_rows` `plan_unit` would halve 1024 -> 512.
        let mut deep = measured_scheduler(4096, DEFAULT_DECODE_SHARE);
        push_decoder(&mut deep, 2);
        let mut leader = TurnState::new(
            1,
            vec![1; 12_288],
            8192,
            vec![9216, 10_240, 11_264, 12_288],
            None,
            "p",
        )
        .expect("leader");
        leader.status = TurnStatus::Running;
        leader.set_arrival_order_for_test(deep.take_order_for_test());
        leader.exact_prefill_breaks = true;
        leader.prefill_passes = true;
        deep.running_vec_mut_for_test().push(leader);

        let plan = deep.build_plan_for_test(None);
        assert!(plan.contended);
        assert_eq!(plan.prefill_pass_ms, Some(PREFILL_PASS_MS));
        assert_eq!(plan.leader_cut, None);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (1, 8192, 9216)]);

        // Even with `prefill_passes = false` while contended, canonical width is never shaved.
        running_mut(&mut deep, 1).prefill_passes = false;
        let plan = deep.build_plan_for_test(None);
        assert!(plan.contended);
        assert_eq!(plan.prefill_pass_ms, None);
        assert_eq!(plan.leader_cut, None);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (1, 8192, 9216)]);
    }

    /// Under `PrefillUnit::Measured`, a lone `whole_prompt_prefill` turn runs
    /// its pinned group slice alone (no joiners, no pass-budget slicing), while
    /// `serves_candidate` still admits a short newcomer so `repin_whole_prefills`
    /// can break the lone turn into normal per-pass slices.
    #[test]
    fn measured_whole_prompt_prefill_runs_alone_and_allows_newcomer_admission() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        let mut turn =
            TurnState::new(1, vec![1; 480], 288, vec![416, 448, 480], None, "a").expect("turn");
        turn.status = TurnStatus::Running;
        turn.set_arrival_order_for_test(scheduler.take_order_for_test());
        turn.whole_prompt_prefill = true;
        turn.exact_prefill_breaks = true;
        turn.prefill_passes = true;
        scheduler.running_vec_mut_for_test().push(turn);

        // Alone: runs the whole 128-token group (288..416) without panicking.
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(plan.prefill_pass_ms, None);
        assert_eq!(spans(&plan), vec![(1, 288, 416)]);

        // A newcomer whose remaining fits in the unit is served so admission
        // does not stall behind the lone turn's `whole_prompt_prefill` flag.
        assert!(scheduler.serves_candidate(2, 0, 200, None, 0, true));

        // If another prefill is already running beside a `whole_prompt_prefill`
        // leader, the whole leader still refuses joiners and runs alone.
        let mut peer =
            TurnState::new(2, vec![1; 200], 0, vec![64, 128, 192, 200], None, "b").expect("peer");
        peer.status = TurnStatus::Running;
        peer.set_arrival_order_for_test(scheduler.take_order_for_test());
        peer.exact_prefill_breaks = true;
        scheduler.running_vec_mut_for_test().push(peer);
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(1, 288, 416)]);

        // Once `repin_whole_prefills` clears `whole_prompt_prefill` and re-pins
        // turn 1 to pass ends (352..), both turns share the next measured unit.
        {
            let t1 = running_mut(&mut scheduler, 1);
            t1.whole_prompt_prefill = false;
            t1.pinned_prefill_breaks = vec![352, 416, 448, 480];
        }
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(1, 288, 352), (2, 0, 64)]);
    }

    /// A unit a pass started keeps its rows; it neither joins
    /// another lane's unit nor takes other rows when contention ends.
    /// Mutation: the started unit is not pinned → red (it joins with
    /// 1088 rows).
    #[test]
    fn a_started_pass_unit_keeps_its_rows() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 2);
        push_pass_prefill(&mut scheduler, 1, 40_000, 0);
        let mut executor = passes(3, &[50_000], 50_000);
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (1, 0, 2048)]);
        assert_eq!(running_mut(&mut scheduler, 1).num_computed_tokens, 0);
        assert_eq!(running_mut(&mut scheduler, 1).prefill_unit, Some((0, 2048)));
        // An overdue lane without passes leads once the decoder is gone; the
        // started unit waits and does not join.
        running_mut(&mut scheduler, 2).status = TurnStatus::Draining;
        push_prefill(&mut scheduler, 3, 300, 0);
        running_mut(&mut scheduler, 3).overtaken = mlx_core::engine::scheduler::MAX_OVERTAKES;
        let plan = scheduler.build_plan_for_test(None);
        assert!(!plan.contended);
        assert_eq!(spans(&plan), vec![(3, 0, 300)]);
        assert_eq!(plan.prefill_pass_ms, None);
        running_mut(&mut scheduler, 3).status = TurnStatus::Draining;
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(1, 0, 2048)]);
        assert_eq!(plan.prefill_pass_ms, None);
    }

    /// A pass follows every decode step while net debt stays within the last
    /// decode wall; a 400 ms pass beside a 95 ms decode step leaves
    /// `0.5 * 400 - 95 = 105 ms` net debt (`> 95 ms`), so one decode-only step
    /// follows it (`105 - 95 = 10 ms <= 95 ms`), while a 600 ms pass leaves
    /// `300 - 95 = 205 ms`, taking two decode-only steps (`205 -> 110 -> 15`).
    /// Mutation: a pass waits for no debt at all → red (decode-only
    /// steps between 80 ms passes).
    #[test]
    fn a_pass_follows_each_decode_step_until_one_runs_long() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 2);
        push_pass_prefill(&mut scheduler, 1, 40_000, 0);
        let mut executor = passes(
            20,
            &[80_000, 80_000, 80_000, 400_000, 80_000, 600_000, 80_000],
            95_000,
        );
        let mut kinds = Vec::new();
        for _ in 0..10 {
            let plan = step(&mut scheduler, &mut executor);
            kinds.push(plan.rows.iter().any(|row| row.kind == StepKind::Prefill));
        }
        assert_eq!(
            kinds,
            vec![
                true, true, true, true, false, true, true, false, false, true
            ],
            "debt {}",
            decode_debt(&scheduler)
        );
    }

    /// The plan after a pass that spent its prefix budget
    /// beside a decoding lane holds the decode rows only; the plan after it
    /// holds the unit again, and a prefix budget left unspent owes nothing.
    #[test]
    fn a_prefix_unit_and_a_prefill_pass_do_not_share_a_step() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 2);
        push_pass_prefill(&mut scheduler, 1, 40_000, 0);
        scheduler.set_prefix_work_owed(true);
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(2, 4, 5)], "decode rows only");
        assert_eq!(plan.prefill_pass_ms, None);
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (1, 0, 2048)], "the unit next");
        scheduler.set_prefix_work_owed(false);
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (1, 0, 2048)]);

        // With no lane decoding nothing is owed.
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_pass_prefill(&mut scheduler, 1, 40_000, 0);
        scheduler.set_prefix_work_owed(true);
        let plan = scheduler.build_plan_for_test(None);
        assert!(
            plan.rows
                .iter()
                .any(|row| row.seq_id == 1 && row.kind == StepKind::Prefill),
            "{plan:?}"
        );
    }

    /// With no lane decoding a pass lane runs its unit in
    /// one call with no pass budget.
    /// Mutation: the budget is set on a lone unit → red.
    #[test]
    fn a_lone_pass_unit_has_no_budget() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_pass_prefill(&mut scheduler, 1, 40_000, 0);
        push_pass_prefill(&mut scheduler, 3, 300, 0);
        let plan = scheduler.build_plan_for_test(None);
        assert!(!plan.contended);
        assert_eq!(plan.prefill_pass_ms, None);
        assert_eq!(spans(&plan), vec![(3, 0, 300), (1, 0, 1088)]);
    }

    /// A paused pass computes no token and books its wall in the
    /// debt and the contended sample; the unit counts, and passes over an
    /// older lane, once, at its last pass.
    /// Mutation: every pass counts as a unit served → red (overtaken 3,
    /// units 3).
    #[test]
    fn a_pass_unit_counts_and_overtakes_once() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_prefill(&mut scheduler, 1, 40_000, 0);
        push_decoder(&mut scheduler, 2);
        push_pass_prefill(&mut scheduler, 3, 1000, 0);
        let mut executor = passes(3, &[40_000], 15_000);
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (3, 0, 1000)]);
        assert_eq!(running_mut(&mut scheduler, 3).num_computed_tokens, 0);
        // Net debt after 15 ms decode + 40 ms pass at 0.5 share: 0.5*40 - 15 = 5 ms.
        assert!((decode_debt(&scheduler) - 5.0).abs() < 1e-9);
        assert_eq!(running_mut(&mut scheduler, 1).overtaken, 0);
        step(&mut scheduler, &mut executor);
        step(&mut scheduler, &mut executor);
        assert_eq!(running_mut(&mut scheduler, 3).num_computed_tokens, 1000);
        assert_eq!(running_mut(&mut scheduler, 1).overtaken, 1);
        let counters = scheduler.counters().snapshot();
        assert_eq!(counters.prefill_units, 1);
        assert_eq!(counters.prefill_passes, 3);
        assert_eq!(counters.contended_prefill.samples, 3);
        assert_eq!(measured(&scheduler), None);
    }

    /// A unit that ran passes and ends in a step with no pass budget (its
    /// decoder finished) sizes nothing: that step's wall is only its rest.
    /// Mutation: the wall is recorded → red (2048 rows in 30 ms).
    #[test]
    fn a_unit_ended_after_its_passes_sizes_nothing() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 2);
        push_pass_prefill(&mut scheduler, 1, 40_000, 0);
        let mut executor = passes(3, &[30_000], 50_000);
        executor.finishing.insert(2);
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(plan.prefill_pass_ms, Some(PREFILL_PASS_MS));
        assert_eq!(running_mut(&mut scheduler, 1).prefill_unit, Some((0, 2048)));
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(plan.prefill_pass_ms, None);
        assert_eq!(spans(&plan), vec![(1, 0, 2048)]);
        assert_eq!(running_mut(&mut scheduler, 1).num_computed_tokens, 2048);
        assert_eq!(measured(&scheduler), None);
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(1, 2048, 4096)]);
        assert!(measured(&scheduler).is_some(), "a whole unit sizes the cut");
    }

    /// Splash `cutRows`: a unit that took 2048 ms for 2048 rows sizes the
    /// next contended one to 166 rows deeper in the prompt, so the floor.
    /// Mutation Q1: the measured unit is always a chunk → red (P 2048 rows).
    #[test]
    fn a_slow_unit_cuts_the_next_to_the_floor() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_prefill(&mut scheduler, 1, 40_000, 0);
        let mut executor = timed(1000);
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(1, 0, 2048)]);
        assert!(!plan.contended);
        assert_eq!(
            measured(&scheduler),
            Some(MeasuredUnit {
                rows: 2048,
                pairs: 2_098_176,
                millis: 2048.0,
            })
        );
        push_decoder(&mut scheduler, 2);
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (1, 2048, 2560)]);
        assert!(plan.contended);
        assert_eq!(plan.leader_cut, Some(1));
    }

    /// 2048 rows in 204.8 ms run 5000 in G; at depth 2048 a row reaches
    /// 2,098,176 / 6,292,480 of the pairs: 1667 rows.
    /// Mutation Q3: `deeper` = 1 → red (5000 → the 2048 ceiling).
    #[test]
    fn the_cut_follows_the_measured_rate_and_depth() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_prefill(&mut scheduler, 1, 40_000, 0);
        let mut executor = timed(100);
        step(&mut scheduler, &mut executor);
        push_decoder(&mut scheduler, 2);
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (1, 2048, 3715)]);
        assert_eq!(plan.leader_cut, Some(1));
    }

    /// A rest of 388 rows behind a 512-row cut runs with it.
    /// Mutation Q2: no rest rule → red (512 rows).
    #[test]
    fn a_rest_below_the_floor_runs_with_the_cut() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_prefill(&mut scheduler, 1, 2948, 0);
        let mut executor = timed(1000);
        step(&mut scheduler, &mut executor);
        push_decoder(&mut scheduler, 2);
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(2, 4, 5), (1, 2048, 2948)]);
        assert_eq!(plan.leader_cut, None);
    }

    /// A unit with an untimed row sizes nothing: the contended unit after
    /// it is the floor.
    /// Mutation Q4: untimed rows count as timed → red (measured from
    /// 1388 rows in 30 ms: 2048 rows).
    #[test]
    fn only_timed_units_size_the_cut() {
        let mut scheduler = measured_scheduler(262_144, 0.0);
        push_prefill(&mut scheduler, 1, 300, 0);
        push_prefill(&mut scheduler, 2, 40_000, 0);
        let mut executor = timed(100);
        executor.untimed.insert(2);
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(1, 0, 300), (2, 0, 1088)]);
        assert_eq!(measured(&scheduler), None);
        executor.untimed.clear();
        let plan = step(&mut scheduler, &mut executor);
        assert!(plan.contended);
        assert_eq!(spans(&plan), vec![(1, 300, 301), (2, 1088, 1600)]);
    }

    /// Splash `planPrefill` joiners: the fewest rows that spare a lane one
    /// of its own units, skipped when they do not fit.
    /// Mutation J1: a joiner takes what is left of the unit → red (C joins
    /// with 1748).
    #[test]
    fn uncontended_joiners_take_the_rows_that_spare_a_chunk() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_prefill(&mut scheduler, 1, 300, 0);
        push_prefill(&mut scheduler, 2, 5000, 0);
        push_prefill(&mut scheduler, 3, 4096, 0);
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(1, 0, 300), (2, 0, 904)]);
        assert!(!plan.contended);
    }

    /// Decode rows and their draft rows are their own work, outside the
    /// prefill unit.
    /// Mutation B1: the decode rows are charged to the unit → red (P 497).
    #[test]
    fn decode_rows_sit_outside_the_prefill_unit() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        for seq in 1..=3 {
            push_decoder(&mut scheduler, seq);
            running_mut(&mut scheduler, seq).decode_draft_allowance = 4;
        }
        push_prefill(&mut scheduler, 4, 40_000, 0);
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(
            spans(&plan),
            vec![(1, 4, 9), (2, 4, 9), (3, 4, 9), (4, 0, 512)]
        );
    }

    /// Splash `leadsBefore`: the fewest remaining rows lead.
    /// Mutation L1: FCFS leader → red (A leads with 512).
    #[test]
    fn the_fewest_remaining_lead_beside_a_decoder() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 1);
        push_prefill(&mut scheduler, 2, 40_000, 0);
        push_prefill(&mut scheduler, 3, 300, 0);
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(1, 4, 5), (3, 0, 300)]);
        assert_eq!(plan.leader_cut, None);
    }

    /// Splash `commit` overtakes: a lane passed over by three units that
    /// served later arrivals leads the fourth.
    /// Mutation O1: no overtake count → red (F leads the fourth unit).
    #[test]
    fn an_overtaken_lane_leads_after_three() {
        let mut scheduler = measured_scheduler(262_144, 0.0);
        push_decoder(&mut scheduler, 1);
        push_prefill(&mut scheduler, 2, 40_000, 0);
        for seq in 3..=6 {
            push_prefill(&mut scheduler, seq, 300, 0);
        }
        let mut executor = timed(1000);
        for (served, overtaken) in [(3, 1), (4, 2), (5, 3)] {
            let plan = step(&mut scheduler, &mut executor);
            let prefill: Vec<_> = plan
                .rows
                .iter()
                .filter(|row| row.kind == StepKind::Prefill)
                .map(|row| (row.seq_id, row.token_start, row.num_tokens))
                .collect();
            assert_eq!(prefill, vec![(served, 0, 300)]);
            assert_eq!(running_mut(&mut scheduler, 2).overtaken, overtaken);
        }
        let plan = step(&mut scheduler, &mut executor);
        let prefill: Vec<_> = plan
            .rows
            .iter()
            .filter(|row| row.kind == StepKind::Prefill)
            .map(|row| (row.seq_id, row.token_start, row.num_tokens))
            .collect();
        assert_eq!(prefill, vec![(2, 0, 512)]);
        assert_eq!(running_mut(&mut scheduler, 2).overtaken, 0);
    }

    /// Splash `maximumBatchWidth`: a unit holds at most four lanes.
    /// Mutation W1: no width break → red (six rows).
    #[test]
    fn a_unit_holds_at_most_four_lanes() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        for seq in 1..=6 {
            push_prefill(&mut scheduler, seq, 100, 0);
        }
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(
            spans(&plan),
            vec![(1, 0, 100), (2, 0, 100), (3, 0, 100), (4, 0, 100)]
        );
    }

    /// Splash `withinPairs`: at depth 16,384 of an 8192 native window the
    /// leader halves to 512 rows; the halving is not a cut.
    /// Mutation P1: no halving → red (2048 rows).
    #[test]
    fn a_deep_leader_halves_under_the_pair_bound() {
        let mut scheduler = measured_scheduler(8192, DEFAULT_DECODE_SHARE);
        push_prefill(&mut scheduler, 1, 40_000, 16_384);
        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(1, 16_384, 16_896)]);
        assert_eq!(plan.leader_cut, None);
    }

    /// Splash `readyLanes` never plans a cancelled lane: it neither leads
    /// nor sizes the unit, and fails in a row of its own.
    /// Mutation C1: cancelled turns stay ready lanes → red (A leads).
    #[test]
    fn a_cancelled_prefill_never_leads_or_sizes() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 1);
        push_prefill(&mut scheduler, 2, 300, 0);
        running_mut(&mut scheduler, 2).cancelled = Some(Arc::new(AtomicBool::new(true)));
        push_prefill(&mut scheduler, 3, 40_000, 0);
        let expected = vec![(1, 4, 5), (3, 0, 512), (2, 0, 1)];
        assert_eq!(spans(&scheduler.build_plan_for_test(None)), expected);
        let plan = step(&mut scheduler, &mut timed(1000));
        assert_eq!(spans(&plan), expected);
        assert_eq!(plan.leader_cut, Some(3));
        assert_eq!(
            measured(&scheduler),
            Some(MeasuredUnit {
                rows: 512,
                pairs: 131_328,
                millis: 512.0,
            })
        );
    }

    /// Splash `PlanInputs::excluded`: a waiter whose retry is not due is
    /// planned without; a waiting decoder still contends.
    /// Mutation E1: the measured plan ignores the retry → red (A leads).
    #[test]
    fn a_waiting_lane_is_left_out_of_the_unit() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 1);
        push_prefill(&mut scheduler, 2, 300, 0);
        push_prefill(&mut scheduler, 3, 40_000, 0);
        running_mut(&mut scheduler, 2).resource_wait.retry_at = 1000.0;
        let clock = Some(RetryClock { now: 0.0, epoch: 0 });
        let plan = scheduler.build_plan_for_test(clock);
        assert_eq!(spans(&plan), vec![(1, 4, 5), (3, 0, 512)]);
        assert!(plan.contended);
        running_mut(&mut scheduler, 1).resource_wait.retry_at = 1000.0;
        let plan = scheduler.build_plan_for_test(clock);
        assert_eq!(spans(&plan), vec![(3, 0, 512)]);
        assert!(plan.contended);
    }

    /// Splash `complete`: every unit counts, a cut counts once it ran, and
    /// only the units a lane decoded beside are in the contended histogram;
    /// a step whose prefill row was refused ran no unit.
    /// Mutation C2: every unit goes into the histogram → red (2 samples).
    #[test]
    fn contended_units_are_counted_apart() {
        let mut scheduler = measured_scheduler(262_144, 0.0);
        let counters = scheduler.counters();
        push_prefill(&mut scheduler, 1, 40_000, 0);
        let mut executor = timed(1000);
        step(&mut scheduler, &mut executor);
        push_decoder(&mut scheduler, 2);
        step(&mut scheduler, &mut executor);
        let check = |snapshot: SchedulerCounterSnapshot| {
            assert_eq!(snapshot.prefill_units, 2);
            assert_eq!(snapshot.prefill_rows, 2048 + 512);
            assert_eq!(snapshot.bound_cuts, 1);
            assert_eq!(snapshot.contended_prefill.samples, 1);
            assert_eq!(snapshot.contended_prefill.max_ms, 512.0);
        };
        check(counters.snapshot());
        let Prepared::Plan(plan) = scheduler.prepare_step(None).expect("prepare") else {
            panic!("expected a plan");
        };
        assert_eq!(spans(&plan), vec![(2, 5, 6), (1, 2560, 3072)]);
        let grants = [None, Some(Denial::default())];
        scheduler
            .finish_step(plan, &grants, &mut executor, JudgePolicy::Ledger)
            .expect("step");
        scheduler.publish_gauges(0, 0);
        let snapshot = counters.snapshot();
        assert_eq!(snapshot.decode_batches, 2);
        assert_eq!(snapshot.decode_batches_by_width[0], 2);
        assert_eq!((snapshot.prefilling, snapshot.decoding), (1, 1));
        check(snapshot);
    }

    /// Splash `next` / `complete`: a contended unit owes the decoders half
    /// its wall, decode-only steps work it off with theirs, and the debt
    /// goes with the last decoder.
    /// Mutation S2: the share is 0 → red (the second step plans P).
    #[test]
    fn prefill_owes_decoders_half_its_wall() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 1);
        push_prefill(&mut scheduler, 2, 40_000, 0);
        let mut executor = timed(1000);
        executor.decode_micros = 30_000;
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(1, 4, 5), (2, 0, 512)]);
        // Step 1 ran 30 ms decode beside 512 ms prefill: net debt = 0.5*512 - 30 = 226 ms.
        assert_eq!(decode_debt(&scheduler), 226.0);
        for (at, debt) in [196.0, 166.0, 136.0, 106.0, 76.0, 46.0, 16.0, 0.0]
            .into_iter()
            .enumerate()
        {
            let plan = step(&mut scheduler, &mut executor);
            let start = 5 + at as u32;
            assert_eq!(spans(&plan), vec![(1, start, start + 1)]);
            assert_eq!(decode_debt(&scheduler), debt);
        }
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(1, 13, 14), (2, 512, 1024)]);
        assert_eq!(decode_debt(&scheduler), 226.0);
        executor.finishing.insert(1);
        let plan = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan), vec![(1, 14, 15)]);
        assert_eq!(decode_debt(&scheduler), 0.0);
    }

    /// Splash `prefillAdmissionOrder`: a candidate starts only where its
    /// first unit holds it and leaves it waiting for no other lane's
    /// prompt.
    /// Mutation A1: every candidate is served → red (the first case).
    #[test]
    fn admission_waits_for_a_command_that_serves_it() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        assert!(scheduler.serves_candidate(9, 0, 50_000, None, 0, false));
        push_prefill(&mut scheduler, 1, 40_000, 0);
        assert!(!scheduler.serves_candidate(9, 0, 50_000, None, 0, false));
        assert!(scheduler.serves_candidate(9, 0, 300, None, 0, false));
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_prefill(&mut scheduler, 1, 400, 0);
        assert!(scheduler.serves_candidate(9, 0, 50_000, None, 0, false));
        let mut fixed = Scheduler::<&'static str, (), ()>::new(10, PREFILL_CHUNK_ROWS).unwrap();
        fixed.running_vec_mut_for_test().push({
            let mut turn = TurnState::new(1, vec![1; 40_000], 0, Vec::new(), None, "p").unwrap();
            turn.status = TurnStatus::Running;
            turn
        });
        assert!(fixed.serves_candidate(9, 0, 50_000, None, 0, false));
    }

    /// Splash `Scheduler::admit`: a start admitted earlier in the same pass
    /// is a resident lane to the next candidate before it is promoted.
    /// Mutation AW1: admitted waiters are left out → red.
    #[test]
    fn a_waiting_admitted_start_is_seen_by_the_next_candidate() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        scheduler
            .enqueue_turn(TurnState::new(1, vec![1; 40_000], 0, Vec::new(), None, "p").unwrap())
            .expect("enqueue");
        assert!(!scheduler.serves_candidate(9, 0, 50_000, None, 0, false));
        assert!(scheduler.serves_candidate(9, 0, 300, None, 0, false));
    }

    /// Splash `Engine::tick` commits a unit with the excluded lanes less
    /// those `prepare` refused, so `commit` passes over an older lane whose
    /// row was refused while a younger one ran.
    /// Mutation K1: a refused lane is skipped → red (overtaken 0).
    #[test]
    fn a_refused_older_lane_is_passed_over() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_prefill(&mut scheduler, 1, 40_000, 0);
        push_prefill(&mut scheduler, 2, 300, 0);
        let Prepared::Plan(plan) = scheduler.prepare_step(None).expect("prepare") else {
            panic!("expected a plan");
        };
        assert_eq!(spans(&plan), vec![(2, 0, 300), (1, 0, 1088)]);
        let grants = [None, Some(Denial::default())];
        scheduler
            .finish_step(plan, &grants, &mut timed(1000), JudgePolicy::Ledger)
            .expect("step");
        assert_eq!(running_mut(&mut scheduler, 1).overtaken, 1);
        assert_eq!(running_mut(&mut scheduler, 1).num_computed_tokens, 0);
    }

    /// Splash `Scheduler::snapshot` counts by phase, and `noteRefusal`
    /// leaves a resident lane's phase: a decoder planned without for its
    /// retry still decodes, beside a lane that ended its prompt and a
    /// request the caller holds.
    /// Mutation W3: an excluded lane counts as waiting for resources → red.
    #[test]
    fn a_waiting_lane_keeps_its_phase_in_the_gauges() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        let counters = scheduler.counters();
        push_decoder(&mut scheduler, 1);
        push_prefill(&mut scheduler, 2, 300, 0);
        running_mut(&mut scheduler, 1).resource_wait.retry_at = 1000.0;
        let clock = Some(RetryClock { now: 0.0, epoch: 0 });
        let Prepared::Plan(plan) = scheduler.prepare_step(clock).expect("prepare") else {
            panic!("expected a plan");
        };
        assert_eq!(spans(&plan), vec![(2, 0, 300)]);
        scheduler
            .finish_step(plan, &[None], &mut timed(1000), JudgePolicy::Ledger)
            .expect("step");
        scheduler.publish_gauges(1, 0);
        let snapshot = counters.snapshot();
        assert_eq!(
            (
                snapshot.queued,
                snapshot.waiting_resources,
                snapshot.prefilling,
                snapshot.decoding
            ),
            (1, 0, 0, 2)
        );
    }

    #[test]
    fn is_paged_allocation_blocked_matches_swa_and_hybrid_shortfalls() {
        assert!(is_paged_allocation_blocked(
            "context_length_exceeded: paged decode could not reserve 2 more block(s)"
        ));
        assert!(is_paged_allocation_blocked(
            "context_length_exceeded: paged cache could not reserve 4 blocks for a disk restore"
        ));
        assert!(is_paged_allocation_blocked(
            "restore_sliding_raw_blocks_for could allocate only 1 of 2 blocks"
        ));
        assert!(is_paged_allocation_blocked(
            "restore_sliding_prefix_for could allocate only 0 of 2 blocks"
        ));
        assert!(is_paged_allocation_blocked(
            "Hybrid KV group 1 needs 2 blocks, but only 0 are free or reclaimable"
        ));
        assert!(!is_paged_allocation_blocked(
            "context_length_exceeded: requested 9000 tokens, paged cache capacity is 8192 tokens"
        ));
        assert!(!is_paged_allocation_blocked("unrelated model error"));
    }

    #[test]
    fn tree_verified_speculative_result_allows_up_to_16_nodes_without_relaxing_1d() {
        let mut scheduler = Scheduler::<_, (), ()>::new(2, 16).unwrap();
        let mut row = turn(1, 4, &[4], None);
        row.status = TurnStatus::Running;
        row.token_history.push(8);
        row.num_tokens += 1;
        row.decode_draft_allowance = 7; // planned.num_tokens = 8
        scheduler.running_vec_mut_for_test().push(row);

        let plan = scheduler.build_plan_for_test(None);
        assert_eq!(plan.rows.len(), 1);
        assert_eq!(plan.rows[0].num_tokens, 8);

        // 1D (`tree_verified: false`) must still reject `verified_tokens > planned.num_tokens`.
        let rejected_1d = StepResult {
            rows: vec![RowStepResult {
                seq_id: 1,
                num_computed_tokens: 9,
                generated_token: None,
                speculative: Some(SpeculativeRowResult {
                    verified_tokens: 12,
                    generated_tokens: (10..19).collect(),
                    tree_verified: false,
                }),
                finished: false,
                allocation_blocked: false,
                prefill_micros: 0,
                prefill_in_flight: false,
            }],
            executed_decode_batch: 1,
            executed_greedy_epilogue_batch: 0,
            rows_alloc_evicted: 0,
            prefill_wall_micros: 0,
            prefill_io_wait_micros: 0,
            decode_wall_micros: 0,
        };
        assert!(
            scheduler.apply_result_for_test(&plan, rejected_1d).is_err(),
            "1D speculative row must reject verified_tokens > planned.num_tokens"
        );

        // Tree / Chain-32 (`tree_verified: true`) must still reject `verified_tokens > 32`.
        let rejected_over_32 = StepResult {
            rows: vec![RowStepResult {
                seq_id: 1,
                num_computed_tokens: 10,
                generated_token: None,
                speculative: Some(SpeculativeRowResult {
                    verified_tokens: 33,
                    generated_tokens: (10..20).collect(),
                    tree_verified: true,
                }),
                finished: false,
                allocation_blocked: false,
                prefill_micros: 0,
                prefill_in_flight: false,
            }],
            executed_decode_batch: 1,
            executed_greedy_epilogue_batch: 0,
            rows_alloc_evicted: 0,
            prefill_wall_micros: 0,
            prefill_io_wait_micros: 0,
            decode_wall_micros: 0,
        };
        assert!(
            scheduler
                .apply_result_for_test(&plan, rejected_over_32)
                .is_err(),
            "tree_verified row must still reject verified_tokens > 32"
        );

        // Tree / Chain-32 (`tree_verified: true`) accepts `verified_tokens = 32` with `num_computed_tokens = 11`
        // while keeping `decode_draft_allowance = 7` untouched.
        let accepted_tree = StepResult {
            rows: vec![RowStepResult {
                seq_id: 1,
                num_computed_tokens: 11,
                generated_token: None,
                speculative: Some(SpeculativeRowResult {
                    verified_tokens: 32,
                    generated_tokens: (100..111).collect(),
                    tree_verified: true,
                }),
                finished: false,
                allocation_blocked: false,
                prefill_micros: 0,
                prefill_in_flight: false,
            }],
            executed_decode_batch: 1,
            executed_greedy_epilogue_batch: 0,
            rows_alloc_evicted: 0,
            prefill_wall_micros: 0,
            prefill_io_wait_micros: 0,
            decode_wall_micros: 0,
        };
        scheduler
            .apply_result_for_test(&plan, accepted_tree)
            .expect("tree_verified row with <= 32 verified nodes must succeed");
        let after = &scheduler.running()[0];
        assert_eq!(after.num_computed_tokens, 15);
        assert_eq!(after.num_tokens, 16);
        assert_eq!(after.decode_draft_allowance, 7);
        assert_eq!(after.token_history.len(), 16);
        assert_eq!(after.token_history.last(), Some(&110));
    }

    #[test]
    fn stream_paused_lane_is_skipped_and_does_not_contend_sibling_prefill() {
        let mut scheduler = Scheduler::<(), (), ()>::new(4, 256).expect("scheduler");
        // Lane 1: decoding (num_computed == prompt_tokens == 4, num_tokens == 5).
        let cancel1 = Arc::new(AtomicBool::new(false));
        let mut turn1 = TurnState::new(
            1,
            vec![1, 2, 3, 4],
            4,
            Vec::new(),
            Some(cancel1.clone()),
            (),
        )
        .expect("turn 1");
        turn1.num_tokens = 5;
        turn1.token_history.push(5);
        // Lane 2: prefilling (0 / 8 tokens computed).
        let turn2 = TurnState::new(2, vec![10; 8], 0, Vec::new(), None, ()).expect("turn 2");

        scheduler.enqueue_turn(turn1).unwrap();
        scheduler.enqueue_turn(turn2).unwrap();
        scheduler.admit_waiting_for_test().unwrap();

        // While lane 1 is active, scheduler is contended and plans lane 1 decode.
        assert!(scheduler.contended_for_test());
        let plan_active = scheduler.build_plan_for_test(None);
        assert!(plan_active.rows.iter().any(|r| r.seq_id == 1));
        assert!(plan_active.contended);

        // Pausing lane 1 removes it from planning AND contention; lane 2 still plans!
        scheduler.running_turn_mut(1).unwrap().stream_paused = true;
        assert!(!scheduler.contended_for_test());
        let plan_paused = scheduler.build_plan_for_test(None);
        assert!(!plan_paused.contended);
        assert!(plan_paused.rows.iter().all(|r| r.seq_id != 1));
        assert!(plan_paused.rows.iter().any(|r| r.seq_id == 2));

        // Pausing both lanes yields empty plan -> SchedulerAction::Idle (no busy work).
        scheduler.running_turn_mut(2).unwrap().stream_paused = true;
        assert!(scheduler.build_plan_for_test(None).rows.is_empty());

        // Cancelling paused lane 1 overrides stream_paused so finalization runs immediately.
        cancel1.store(true, Ordering::Release);
        let plan_cancel = scheduler.build_plan_for_test(None);
        assert!(
            plan_cancel
                .rows
                .iter()
                .any(|r| r.seq_id == 1 && r.cancel_snapshot),
            "cancelled paused lane must be planned immediately for finalization"
        );
    }

    /// A paused pass unit (`started_rows.is_some()`) holds GPU tensors and a
    /// ticking prefill timer, so a shorter unstarted non-overdue newcomer must
    /// not overtake it mid-unit; once the unit finishes, the shorter lane leads
    /// next, and an overdue lane still takes priority over a non-overdue started
    /// lane.
    #[test]
    fn paused_started_prefill_is_not_overtaken_by_shorter_newcomer() {
        let mut scheduler = measured_scheduler(262_144, 0.0);
        push_decoder(&mut scheduler, 1);
        push_pass_prefill(&mut scheduler, 2, 40_000, 0);
        let mut executor = passes(3, &[40_000], 95_000);

        // Pass 1 starts lane 2's 2048-row unit and pauses mid-layer (`prefill_unit = Some((0, 2048))`).
        let plan1 = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan1), vec![(1, 4, 5), (2, 0, 2048)]);
        assert_eq!(running_mut(&mut scheduler, 2).prefill_unit, Some((0, 2048)));
        assert_eq!(running_mut(&mut scheduler, 2).num_computed_tokens, 0);

        // A shorter non-overdue candidate must not be served ahead of paused lane 2,
        // while `serves_candidate_after_started_passes` projects lane 2 past its held
        // 2,048-row unit (`40_000 - 2_048 = 37_952` remaining): returning `true` for
        // a 300-row candidate, and `false` for both a 39,000-row candidate (between
        // 37,952 and 40,000) and a 50,000-row candidate.
        assert!(!scheduler.serves_candidate(9, 0, 300, None, 0, true));
        assert!(scheduler.serves_candidate_after_started_passes(9, 0, 300, None, 0, true, None));
        assert!(
            !scheduler.serves_candidate_after_started_passes(9, 0, 39_000, None, 0, true, None)
        );
        assert!(
            !scheduler.serves_candidate_after_started_passes(9, 0, 50_000, None, 0, true, None)
        );

        // Even once admitted as a running lane, shorter newcomer lane 3 must NOT
        // overtake paused lane 2 mid-unit.
        push_pass_prefill(&mut scheduler, 3, 300, 0);
        let plan2 = step(&mut scheduler, &mut executor);
        assert_eq!(
            spans(&plan2),
            vec![(1, 5, 6), (2, 0, 2048)],
            "paused started_rows lane must continue before shorter newcomer"
        );
        assert_eq!(running_mut(&mut scheduler, 2).prefill_unit, Some((0, 2048)));

        // Pass 3 finishes lane 2's started unit and clears `prefill_unit`.
        let plan3 = step(&mut scheduler, &mut executor);
        assert_eq!(spans(&plan3), vec![(1, 6, 7), (2, 0, 2048)]);
        assert_eq!(running_mut(&mut scheduler, 2).prefill_unit, None);
        assert_eq!(running_mut(&mut scheduler, 2).num_computed_tokens, 2048);

        // Now that lane 2 is no longer mid-unit, shorter lane 3 leads normally.
        let plan4 = scheduler.build_plan_for_test(None);
        assert_eq!(spans(&plan4), vec![(1, 7, 8), (3, 0, 300)]);

        // Starvation safety: an overdue unstarted lane still leads ahead of a
        // non-overdue started lane.
        let mut scheduler2 = measured_scheduler(262_144, 0.0);
        push_decoder(&mut scheduler2, 1);
        push_pass_prefill(&mut scheduler2, 2, 40_000, 0);
        let mut exec2 = passes(3, &[40_000], 95_000);
        step(&mut scheduler2, &mut exec2);
        assert_eq!(
            running_mut(&mut scheduler2, 2).prefill_unit,
            Some((0, 2048))
        );
        push_pass_prefill(&mut scheduler2, 3, 50_000, 0);
        running_mut(&mut scheduler2, 3).overtaken = mlx_core::engine::scheduler::MAX_OVERTAKES;
        let overdue_plan = scheduler2.build_plan_for_test(None);
        assert_eq!(
            spans(&overdue_plan),
            vec![(1, 5, 6), (3, 0, 2048)],
            "overdue lane must still take priority over non-overdue started lane"
        );

        // Projection overtake fidelity:
        // (a) An older unserved peer 1 overtake below `MAX_OVERTAKES` becomes overdue
        //     when the younger started unit finishes, so `serves_candidate_after_started_passes`
        //     must NOT admit a short candidate ahead of it.
        let mut scheduler3 = measured_scheduler(262_144, 0.0);
        push_decoder(&mut scheduler3, 1);
        push_pass_prefill(&mut scheduler3, 2, 50_000, 0); // older peer (arrival_order 1)
        push_pass_prefill(&mut scheduler3, 3, 40_000, 0); // younger peer (arrival_order 2)
        running_mut(&mut scheduler3, 2).overtaken = mlx_core::engine::scheduler::MAX_OVERTAKES - 1;
        let mut exec3 = passes(3, &[40_000], 95_000);
        step(&mut scheduler3, &mut exec3);
        assert_eq!(
            running_mut(&mut scheduler3, 3).prefill_unit,
            Some((0, 2048))
        );
        assert!(
            !scheduler3.serves_candidate_after_started_passes(9, 0, 300, None, 0, true, None),
            "older peer crossing MAX_OVERTAKES after younger held unit completes must block short newcomer"
        );

        // (b) An overdue started lane resets its `overtaken` count to 0 when its held
        //     unit completes, so a shorter candidate leads next once the unit finishes.
        let mut scheduler4 = measured_scheduler(262_144, 0.0);
        push_decoder(&mut scheduler4, 1);
        push_pass_prefill(&mut scheduler4, 2, 40_000, 0);
        running_mut(&mut scheduler4, 2).overtaken = mlx_core::engine::scheduler::MAX_OVERTAKES;
        let mut exec4 = passes(3, &[40_000], 95_000);
        step(&mut scheduler4, &mut exec4);
        assert_eq!(
            running_mut(&mut scheduler4, 2).prefill_unit,
            Some((0, 2048))
        );
        assert!(
            scheduler4.serves_candidate_after_started_passes(9, 0, 300, None, 0, true, None),
            "overdue started lane clears overdue once its held unit completes, letting shorter candidate lead"
        );

        // (c) With two pass units simultaneously in flight, the single-unit
        //     projection returns `false` conservatively rather than undercounting
        //     overtakes across multiple completions.
        running_mut(&mut scheduler3, 2).prefill_unit = Some((0, 2048));
        assert!(
            !scheduler3.serves_candidate_after_started_passes(9, 0, 300, None, 0, true, None),
            "two simultaneously held pass units must defer conservatively"
        );
    }

    #[test]
    fn try_reserve_memory_classifies_block_vs_state_deferrals_and_check_is_pure() {
        let telemetry = MemoryTelemetry {
            capacity_bytes: 100 * 4096,
            free_bytes: 10 * 4096,
            reclaimable_bytes: 0,
        };
        let mut scheduler = Scheduler::<(), (), ()>::new(4, 4).expect("scheduler");

        // Pure probe leaves telemetry snapshot and deferral counters untouched.
        let probe_blocks = scheduler.check_reserve_memory(telemetry, 12, 4096, 0, 0, 0.05);
        assert!(!probe_blocks.admitted);
        let probe_state = scheduler.check_reserve_memory(telemetry, 6, 4096, 0, 5 * 4096, 0.05);
        assert!(!probe_state.admitted);
        assert_eq!(scheduler.stats().admission_deferred_blocks, 0);
        assert_eq!(scheduler.stats().admission_deferred_state, 0);
        assert_eq!(scheduler.stats().memory_capacity_bytes, 0);

        // Pure KV block shortfall increments `admission_deferred_blocks`.
        let block_shortfall = scheduler.try_reserve_memory(telemetry, 12, 4096, 0, 0, 0.05);
        assert!(!block_shortfall.admitted);
        assert_eq!(scheduler.stats().admission_deferred_blocks, 1);
        assert_eq!(scheduler.stats().admission_deferred_state, 0);
        assert_eq!(scheduler.stats().block_capacity, 100);
        assert_eq!(scheduler.stats().free_blocks, 10);
        assert_eq!(scheduler.stats().reserved_blocks, 12);

        // Blocks fit (`6 <= 10`) but state pushes total over (`11 > 10`) -> `admission_deferred_state`.
        let state_shortfall = scheduler.try_reserve_memory(telemetry, 6, 4096, 0, 5 * 4096, 0.05);
        assert!(!state_shortfall.admitted);
        assert_eq!(scheduler.stats().admission_deferred_blocks, 1);
        assert_eq!(scheduler.stats().admission_deferred_state, 1);
    }

    #[test]
    fn measured_chunk_rows_4096_serves_two_2048_prefills_and_clears_whole_exact_slice() {
        // Control: default 2048 chunk rows cannot join a second 2048-token prefill.
        let mut default_sched = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_prefill(&mut default_sched, 1, 2048, 0);
        assert!(!default_sched.serves_candidate(2, 0, 2048, None, 0, false));

        // With 4096 measured chunk rows, two uncontended 2048-token prefills
        // share one unit and `serves_candidate` admits the second turn without
        // `SlotPrefillOrder`.
        let mut wide_sched =
            measured_scheduler(262_144, DEFAULT_DECODE_SHARE).with_measured_chunk_rows(4096);
        push_prefill(&mut wide_sched, 1, 2048, 0);
        assert!(wide_sched.serves_candidate(2, 0, 2048, None, 0, false));
        push_prefill(&mut wide_sched, 2, 2048, 0);
        let plan = wide_sched.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(1, 0, 2048), (2, 0, 2048)]);

        // `admission_lanes` clears `exact_slice_rows` for a lone
        // `whole_prompt_prefill` turn so a whole-prompt break wider than the
        // pair-halved slice does not block a joiner from admission.
        let mut whole_sched = measured_scheduler(4096, DEFAULT_DECODE_SHARE);
        let mut whole_leader =
            TurnState::new(1, vec![1; 6596], 4096, vec![6596], None, "w").expect("turn");
        whole_leader.status = TurnStatus::Running;
        whole_leader.set_arrival_order_for_test(whole_sched.take_order_for_test());
        whole_leader.overtaken = MAX_OVERTAKES;
        whole_leader.whole_prompt_prefill = true;
        whole_sched.running_vec_mut_for_test().push(whole_leader);
        assert!(
            whole_sched.serves_candidate(2, 0, 1024, None, 0, false),
            "clearing whole_prompt_prefill must also clear its whole-prompt exact_slice_rows"
        );

        // Non-whole `exact_prefill_breaks` turns keep their exact slice width
        // in `admission_lanes` (not repinned on newcomer admission).
        let mut exact_sched = measured_scheduler(4096, DEFAULT_DECODE_SHARE);
        let mut exact_leader =
            TurnState::new(1, vec![1; 6596], 4096, vec![6596], None, "e").expect("turn");
        exact_leader.status = TurnStatus::Running;
        exact_leader.set_arrival_order_for_test(exact_sched.take_order_for_test());
        exact_leader.overtaken = MAX_OVERTAKES;
        exact_leader.exact_prefill_breaks = true;
        exact_sched.running_vec_mut_for_test().push(exact_leader);
        assert!(
            !exact_sched.serves_candidate(2, 0, 1024, None, 0, false),
            "non-whole exact_prefill_breaks must preserve exact_slice_rows during admission check"
        );
    }

    /// Regression for Codex Finding 1: with `chunk_rows = 4096` and an exact-pinned
    /// 2,500-row leader (e.g. Qwen4), a 5,000-row candidate's actual first slice
    /// after admission is 4,096 rows (not its 904-row tail `(5000-1)%4096+1`),
    /// which cannot fit beside the leader (`2500 + 4096 > 4096`), so
    /// `serves_candidate` must return `false` instead of admitting it unserved.
    #[test]
    fn exact_prefill_candidate_uses_first_slice_not_tail_with_chunk_rows_4096() {
        let make_exact_leader = |sched: &mut Scheduler<&'static str, (), ()>, whole: bool| {
            let mut leader =
                TurnState::new(1, vec![1; 2500], 0, vec![2500], None, "leader").expect("leader");
            leader.status = TurnStatus::Running;
            leader.set_arrival_order_for_test(sched.take_order_for_test());
            leader.exact_prefill_breaks = true;
            leader.whole_prompt_prefill = whole;
            sched.running_vec_mut_for_test().push(leader);
        };

        // Non-whole exact 2,500-row leader + 5,000-row candidate: first slice is
        // 4,096 rows (`2500 + 4096 > 4096`), so candidate must wait in SlotPrefillOrder.
        let mut sched =
            measured_scheduler(262_144, DEFAULT_DECODE_SHARE).with_measured_chunk_rows(4096);
        make_exact_leader(&mut sched, false);
        assert!(
            !sched.serves_candidate(2, 0, 5000, None, 0, false),
            "exact 5,000-row candidate (4,096 first slice) must not falsely join 2,500-row leader"
        );
        assert!(
            !sched.serves_candidate_with_first_slice(2, 0, 5000, None, 0, false, Some(4096)),
            "explicit 4,096 first slice must wait behind 2,500-row leader"
        );
        // A 1,500-row candidate fits (`1500 + 2500 = 4000 <= 4096`) and is served.
        assert!(
            sched.serves_candidate(2, 0, 1500, None, 0, false),
            "1,500-row candidate fits beside 2,500-row leader within 4,096 chunk rows"
        );
        // Verify post-admission `plan_unit` agrees if a 5,000-row exact turn were admitted.
        let mut exact_joiner =
            TurnState::new(2, vec![1; 5000], 0, vec![4096, 5000], None, "cand").expect("cand");
        exact_joiner.status = TurnStatus::Running;
        exact_joiner.set_arrival_order_for_test(sched.take_order_for_test());
        exact_joiner.exact_prefill_breaks = true;
        sched.running_vec_mut_for_test().push(exact_joiner);
        let plan = sched.build_plan_for_test(None);
        assert_eq!(
            spans(&plan),
            vec![(1, 0, 2500)],
            "post-admission plan_unit cannot serve the 4,096-row first slice beside 2,500"
        );

        // Lone `whole_prompt_prefill && exact_prefill_breaks` 2,500-row leader also
        // keeps exact slice semantics and rejects the 5,000-row candidate.
        let mut whole_exact =
            measured_scheduler(262_144, DEFAULT_DECODE_SHARE).with_measured_chunk_rows(4096);
        make_exact_leader(&mut whole_exact, true);
        assert!(
            !whole_exact.serves_candidate(2, 0, 5000, None, 0, false),
            "whole+exact 2,500-row leader must still reject 5,000-row candidate's 4,096 first slice"
        );
        assert!(whole_exact.serves_candidate(2, 0, 1500, None, 0, false));

        // Contrast: non-exact Splash leader + non-exact 5,000-row candidate actually
        // runs the 904-row tail `(5000-1)%4096+1` in `plan_unit`, so both agree on `true`.
        let mut non_exact =
            measured_scheduler(262_144, DEFAULT_DECODE_SHARE).with_measured_chunk_rows(4096);
        push_prefill(&mut non_exact, 1, 2500, 0);
        assert!(non_exact.serves_candidate(2, 0, 5000, None, 0, false));
        push_prefill(&mut non_exact, 2, 5000, 0);
        let plan = non_exact.build_plan_for_test(None);
        assert_eq!(spans(&plan), vec![(1, 0, 2500), (2, 0, 904)]);
    }

    /// Host I/O wait (`StepResult::prefill_io_wait_micros`, e.g. offloaded PLE
    /// `pread` + decode) is subtracted from `decode_debt_ms` so offloaded PLE
    /// latency does not starve prefill behind phantom decode debt, while
    /// `prefill_wall_micros` remains true wall time for `contended_prefill`
    /// latency histograms and metrics.
    #[test]
    fn prefill_io_wait_micros_excluded_from_decode_debt_but_kept_in_wall_metrics() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 2);
        push_pass_prefill(&mut scheduler, 1, 4096, 0);

        // Contended pass: 300 ms wall, of which 200 ms is host PLE I/O wait,
        // leaving 100 ms of GPU prefill compute, beside a 10 ms inline decode.
        // With decode_share = 0.5, net decode_debt_ms = 0.5 * 100 - 10 = 40 ms
        // (not 140 ms), while contended_prefill histogram keeps full 300 ms.
        let mut exec = passes(2, &[300_000], 10_000);
        exec.prefill_io_wait_micros = 200_000;
        let _ = step(&mut scheduler, &mut exec);
        assert!(
            (decode_debt(&scheduler) - 40.0).abs() < 1e-6,
            "decode_debt_ms should accrue 0.5 * (300 - 200) - 10 = 40.0 ms, got {}",
            decode_debt(&scheduler)
        );
        let snap = scheduler.counters().snapshot();
        assert_eq!(snap.contended_prefill.samples, 1);
        assert!(
            (snap.contended_prefill.max_ms - 300.0).abs() < 1e-6,
            "contended_prefill histogram must keep true 300 ms wall time, got {}",
            snap.contended_prefill.max_ms
        );

        // Oversized `prefill_io_wait_micros > prefill_wall_micros` saturates
        // cleanly at 0 debt without underflow while keeping true wall metrics.
        let mut sat_sched = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut sat_sched, 2);
        push_pass_prefill(&mut sat_sched, 1, 4096, 0);
        let plan = sat_sched.build_plan_for_test(None);
        let result = StepResult {
            rows: plan
                .rows
                .iter()
                .map(|row| RowStepResult {
                    seq_id: row.seq_id,
                    num_computed_tokens: if row.kind == StepKind::Prefill {
                        0
                    } else {
                        row.num_tokens
                    },
                    generated_token: (row.kind == StepKind::Decode).then_some(9),
                    speculative: None,
                    finished: false,
                    allocation_blocked: false,
                    prefill_micros: if row.kind == StepKind::Prefill {
                        120_000
                    } else {
                        0
                    },
                    prefill_in_flight: row.kind == StepKind::Prefill,
                })
                .collect(),
            executed_decode_batch: 1,
            executed_greedy_epilogue_batch: 0,
            rows_alloc_evicted: 0,
            prefill_wall_micros: 120_000,
            prefill_io_wait_micros: 250_000,
            decode_wall_micros: 10_000,
        };
        sat_sched.apply_result_for_test(&plan, result).unwrap();
        assert_eq!(decode_debt(&sat_sched), 0.0);
        let sat_snap = sat_sched.counters().snapshot();
        assert_eq!(sat_snap.contended_prefill.samples, 1);
        assert!((sat_snap.contended_prefill.max_ms - 120.0).abs() < 1e-6);
    }

    /// Regression for the `decode_debt_ms` pre-clamp bug: in a contended step
    /// running both decode (`D = 40 ms`) and a prefill pass (`P = 115 ms`,
    /// `decode_share = 0.5`), inline decode credit must offset prefill accrual
    /// BEFORE clamping to zero (`0.5 * 115 - 40 = 17.5 ms <= paid (40 ms)`).
    /// Step 2 must immediately run `Dec + Pref` (no spurious extra decode-only
    /// wave every pass), deferring prefill only once cumulative net debt
    /// exceeds `paid`, and converging to `decode_wall / prefill_wall == 0.5`.
    #[test]
    fn mixed_step_decode_debt_offsets_inline_decode_before_clamping() {
        let mut scheduler = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut scheduler, 2);
        push_pass_prefill(&mut scheduler, 1, 200_000, 0);
        let mut exec = passes(200, &[115_000], 40_000);

        // Step 1: Dec(40) + Pref(115) -> net debt = 57.5 - 40.0 = 17.5 ms <= 40.0 ms.
        let p1 = step(&mut scheduler, &mut exec);
        assert!(p1.rows.iter().any(|r| r.kind == StepKind::Prefill));
        assert!((decode_debt(&scheduler) - 17.5).abs() < 1e-9);

        // Step 2: immediately runs Dec(40) + Pref(115) -> net debt = 35.0 ms <= 40.0 ms.
        let p2 = step(&mut scheduler, &mut exec);
        assert!(p2.rows.iter().any(|r| r.kind == StepKind::Prefill));
        assert!((decode_debt(&scheduler) - 35.0).abs() < 1e-9);

        // Step 3: runs Dec(40) + Pref(115) -> net debt = 52.5 ms > 40.0 ms.
        let p3 = step(&mut scheduler, &mut exec);
        assert!(p3.rows.iter().any(|r| r.kind == StepKind::Prefill));
        assert!((decode_debt(&scheduler) - 52.5).abs() < 1e-9);

        // Step 4: decode-only wave works off 40 ms -> net debt = 12.5 ms <= 40.0 ms.
        let p4 = step(&mut scheduler, &mut exec);
        assert!(p4.rows.iter().all(|r| r.kind == StepKind::Decode));
        assert!((decode_debt(&scheduler) - 12.5).abs() < 1e-9);

        // Step 5: resumes Dec(40) + Pref(115) -> net debt = 30.0 ms.
        let p5 = step(&mut scheduler, &mut exec);
        assert!(p5.rows.iter().any(|r| r.kind == StepKind::Prefill));
        assert!((decode_debt(&scheduler) - 30.0).abs() < 1e-9);

        // Over 100 total steps, decode/prefill time ratio converges to 0.5
        // (whereas pre-clamping forced a decode-only wave every other step,
        // giving 80/115 = 0.696).
        let mut decode_steps = 5u64;
        let mut prefill_passes = 4u64;
        for _ in 5..100 {
            let plan = step(&mut scheduler, &mut exec);
            decode_steps += 1;
            if plan.rows.iter().any(|r| r.kind == StepKind::Prefill) {
                prefill_passes += 1;
            }
        }
        let ratio = (decode_steps as f64 * 40.0) / (prefill_passes as f64 * 115.0);
        assert!(
            (ratio - DEFAULT_DECODE_SHARE).abs() < 0.02,
            "steady-state decode/prefill ratio should track 0.5, got {ratio:.4} \
             (decode_steps={decode_steps}, prefill_passes={prefill_passes})"
        );
    }

    /// `Scheduler::with_prefill_pass_ms` configures per-family contended pass
    /// target walls while preserving `PREFILL_PASS_MS` as the default and
    /// `None` for uncontended plans.
    #[test]
    fn with_prefill_pass_ms_configures_contended_pass_budget() {
        let mut default_sched = measured_scheduler(262_144, DEFAULT_DECODE_SHARE);
        push_decoder(&mut default_sched, 2);
        push_pass_prefill(&mut default_sched, 1, 40_000, 0);
        assert_eq!(
            default_sched.build_plan_for_test(None).prefill_pass_ms,
            Some(PREFILL_PASS_MS)
        );

        let mut custom =
            measured_scheduler(262_144, DEFAULT_DECODE_SHARE).with_prefill_pass_ms(150);
        push_decoder(&mut custom, 2);
        push_pass_prefill(&mut custom, 1, 40_000, 0);
        assert_eq!(custom.build_plan_for_test(None).prefill_pass_ms, Some(150));

        // Uncontended plans still emit `prefill_pass_ms = None`.
        running_mut(&mut custom, 2).status = TurnStatus::Draining;
        assert_eq!(custom.build_plan_for_test(None).prefill_pass_ms, None);

        // Zero clamps cleanly to 1 ms.
        let mut zero_clamped =
            measured_scheduler(262_144, DEFAULT_DECODE_SHARE).with_prefill_pass_ms(0);
        push_decoder(&mut zero_clamped, 2);
        push_pass_prefill(&mut zero_clamped, 1, 40_000, 0);
        assert_eq!(
            zero_clamped.build_plan_for_test(None).prefill_pass_ms,
            Some(1)
        );
    }

    /// `Scheduler::with_decode_share_per_extra_lane` scales decode debt accrual
    /// linearly with active decoding lane count beyond the first while keeping
    /// the default `0.0` behavior 100% flat and capping at
    /// `MAX_SCALED_DECODE_SHARE` (`1.25`).
    #[test]
    fn with_decode_share_per_extra_lane_scales_debt_by_active_decoders_and_caps() {
        // Helper: run one Dec(20 ms) + Pref(100 ms) pass with `n_decoders` active
        // decoding lanes and return the resulting `decode_debt_ms`.
        let debt_for = |base_share: f64, per_extra: f64, n_decoders: usize| -> f64 {
            let mut sched =
                measured_scheduler(262_144, base_share).with_decode_share_per_extra_lane(per_extra);
            for i in 0..n_decoders {
                push_decoder(&mut sched, 10 + i as SeqId);
            }
            push_pass_prefill(&mut sched, 1, 200_000, 0);
            let mut exec = passes(10, &[100_000], 20_000);
            let plan = step(&mut sched, &mut exec);
            assert!(plan.rows.iter().any(|r| r.kind == StepKind::Prefill));
            decode_debt(&sched)
        };

        // 1. Default `0.0` (flat) is completely unchanged regardless of decoder count.
        let flat_1 = debt_for(0.45, 0.0, 1);
        let flat_4 = debt_for(0.45, 0.0, 4);
        assert!((flat_1 - 25.0).abs() < 1e-9, "got {flat_1}");
        assert!((flat_4 - 25.0).abs() < 1e-9, "got {flat_4}");

        // 2. Non-positive or NaN clamps cleanly to `0.0`.
        assert!((debt_for(0.45, -0.5, 4) - 25.0).abs() < 1e-9);
        assert!((debt_for(0.45, f64::NAN, 4) - 25.0).abs() < 1e-9);

        // 3. `decode_share == 0.0` still accrues zero debt even with `per_extra > 0.0`.
        assert_eq!(debt_for(0.0, 0.20, 4), 0.0);

        // 4. NemoChonk Round 2 config (`0.45 + 0.20 * (active - 1)` capped at `1.25`):
        //    1 -> 0.45 * 100 - 20 = 25 ms
        //    2 -> 0.65 * 100 - 20 = 45 ms
        //    3 -> 0.85 * 100 - 20 = 65 ms
        //    4 -> 1.05 * 100 - 20 = 85 ms
        //    5 -> min(1.25, 1.25) * 100 - 20 = 105 ms
        //    6 -> min(1.45, 1.25) * 100 - 20 = 105 ms (capped at MAX_SCALED_DECODE_SHARE)
        assert!((debt_for(0.45, 0.20, 1) - 25.0).abs() < 1e-9);
        assert!((debt_for(0.45, 0.20, 2) - 45.0).abs() < 1e-9);
        assert!((debt_for(0.45, 0.20, 3) - 65.0).abs() < 1e-9);
        assert!((debt_for(0.45, 0.20, 4) - 85.0).abs() < 1e-9);
        let capped_5 = debt_for(0.45, 0.20, 5);
        let capped_6 = debt_for(0.45, 0.20, 6);
        let expected_cap_debt = MAX_SCALED_DECODE_SHARE * 100.0 - 20.0;
        assert!((capped_5 - expected_cap_debt).abs() < 1e-9);
        assert!((capped_6 - expected_cap_debt).abs() < 1e-9);

        // 5. Stream-paused decoders are NOT counted in `active_decoders`.
        let mut paused_sched =
            measured_scheduler(262_144, 0.45).with_decode_share_per_extra_lane(0.20);
        push_decoder(&mut paused_sched, 10);
        push_decoder(&mut paused_sched, 11);
        push_decoder(&mut paused_sched, 12);
        running_mut(&mut paused_sched, 11).stream_paused = true;
        running_mut(&mut paused_sched, 12).stream_paused = true;
        push_pass_prefill(&mut paused_sched, 1, 200_000, 0);
        let mut exec = passes(10, &[100_000], 20_000);
        let _ = step(&mut paused_sched, &mut exec);
        assert!(
            (decode_debt(&paused_sched) - 25.0).abs() < 1e-9,
            "stream-paused decoders must not inflate effective decode_share, got {}",
            decode_debt(&paused_sched)
        );

        // 6. Steady-state ratio at B=4 decoders with 90 ms pass and 50 ms decode wave
        //    converges near effective share 1.05 (giving ~51% GPU time to decode instead
        //    of 26% under flat 0.35).
        let mut steady = measured_scheduler(262_144, 0.45)
            .with_prefill_pass_ms(90)
            .with_decode_share_per_extra_lane(0.20);
        for id in 10..14 {
            push_decoder(&mut steady, id);
        }
        push_pass_prefill(&mut steady, 1, 200_000, 0);
        let mut steady_exec = passes(400, &[90_000], 50_000);
        let mut decode_steps = 0u64;
        let mut prefill_passes = 0u64;
        for _ in 0..160 {
            let plan = step(&mut steady, &mut steady_exec);
            decode_steps += 1;
            if plan.rows.iter().any(|r| r.kind == StepKind::Prefill) {
                prefill_passes += 1;
            }
        }
        let ratio = (decode_steps as f64 * 50.0) / (prefill_passes as f64 * 90.0);
        assert!(
            (ratio - 1.05).abs() < 0.05,
            "B=4 steady-state decode/prefill ratio should track 1.05, got {ratio:.4}"
        );
    }

    #[test]
    fn measured_max_prefill_lanes_one_skips_serial_joiners_while_admission_admits_short_peers() {
        let mut scheduler = measured_scheduler(262_144, 0.0).with_measured_max_prefill_lanes(1);
        push_prefill(&mut scheduler, 1, 900, 0);
        // Admission still allows a short peer whose leader finishes in 1 unit
        // to admit onto a scheduled lane immediately.
        assert!(scheduler.serves_candidate(2, 0, 1000, None, 0, false));
        push_prefill(&mut scheduler, 2, 1000, 0);

        // Execution plan runs ONLY leader 1 (no uncontended serial joiner 2),
        // so leader 1 can immediately enter decode and emit Token 0 in the next
        // step instead of stalling behind joiner 2's serial forward pass.
        let plan = scheduler.build_plan_for_test(None);
        assert!(!plan.contended);
        assert_eq!(spans(&plan), vec![(1, 0, 900)]);

        // Step 1 finishes leader 1; step 2 decodes leader 1 beside prefiller 2
        // (with `decode_share == 0.0` so no decode-only debt step intervenes).
        let mut exec = timed(100);
        let plan1 = step(&mut scheduler, &mut exec);
        assert_eq!(spans(&plan1), vec![(1, 0, 900)]);
        let plan2 = scheduler.build_plan_for_test(None);
        assert!(plan2.contended);
        assert_eq!(spans(&plan2), vec![(1, 900, 901), (2, 0, 1000)]);
    }
}
