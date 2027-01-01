//! One packed verifier wave, followed by independent owner commits and emission.
use super::*;
use engine::backend::DsparkProposal;
use engine::dspark_timeline::{self as timeline, Mark};
use engine::dspark_turn::{
    BatchedDenseSampled, BatchedDenseSampledHost, BatchedSampledRows, BatchedSampledRowsHost,
    CycleStop, DenseSampledLane, GreedyLane, SampledRows, clamp_dspark_cycle,
    reasoning_tracker_cuts_after_prefix, sampled_rows_take,
    submit_dense_sampled_lane_with_prompt_len, submit_dense_sampled_lanes_batched,
    submit_greedy_lane_with_prompt_len, submit_sampled_rows, submit_sampled_rows_batched_group,
};
use engine::penalties::ThinkingCut;
use engine::scheduler::SpeculativeRowResult;

fn multi_lane_tree_lane_allowed(lanes: usize, max_lanes: usize) -> bool {
    (2..=max_lanes).contains(&lanes)
}

struct VerifyWork {
    plan_index: usize,
    turn_index: usize,
    anchor: u32,
    cap: usize,
    remaining: usize,
    proposal: DsparkProposal,
    cut: Option<ThinkingCut>,
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    #[doc(hidden)]
    pub static TEST_DRAFT_OVERRIDE: std::cell::RefCell<
        Option<Box<dyn FnMut(u32, u32, usize) -> Option<Vec<i32>>>>,
    > = const { std::cell::RefCell::new(None) };
    #[doc(hidden)]
    pub static TEST_POST_BATCH_PROPOSAL_HOOK: std::cell::RefCell<
        Option<Box<dyn FnMut(&[u32], &mut [Result<DsparkProposal>])>>,
    > = const { std::cell::RefCell::new(None) };
    #[doc(hidden)]
    pub static TEST_SOLO_PROPOSAL_HOOK: std::cell::RefCell<
        Option<Box<dyn FnMut(u32, Result<DsparkProposal>) -> Result<DsparkProposal>>>,
    > = const { std::cell::RefCell::new(None) };
    #[doc(hidden)]
    pub static TEST_DRAFT_EVAL_OVERRIDE: std::cell::RefCell<
        Option<Box<dyn FnMut(&[&MxArray], &'static str) -> Option<Result<()>>>>,
    > = const { std::cell::RefCell::new(None) };
    #[doc(hidden)]
    pub static TEST_DRAFT_EVAL_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    #[doc(hidden)]
    pub static TEST_VERIFY_EVAL_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn eval_scheduled_verify_arrays(arrays: &[&MxArray], context: &'static str) -> Result<()> {
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_VERIFY_EVAL_COUNT.with(|c| c.set(c.get() + 1));
    MxArray::eval_arrays_with_context(arrays, context)
}

enum PreparedAccept {
    Greedy(GreedyLane),
    SampledRows(SampledRows),
    DenseSampled(DenseSampledLane),
}

/// Host-resident draft IDs unpacked from ONE batched `to_int32()` D2H transfer
/// across all device-draft lanes in a verify wave (replaces `B` per-lane D2H
/// reads inside `DsparkProposal::materialize_draft_ids_only`).
struct BatchedDraftIdsHost {
    all_ids: Vec<i32>,
    ranges: Vec<Option<(usize, usize)>>,
}

fn materialize_lane_draft_ids(
    proposal: &mut DsparkProposal,
    batched: Option<&BatchedDraftIdsHost>,
    lane_idx: usize,
) -> Result<()> {
    if let Some(batch) = batched
        && let Some((off, len)) = batch.ranges.get(lane_idx).copied().flatten()
    {
        proposal.device_draft_ids = None;
        proposal.draft_ids = batch.all_ids[off..off + len].to_vec();
        if proposal.draft_ids.iter().any(|&id| id < 0) {
            return Err(Error::from_reason(
                "device draft has no positive probability mass",
            ));
        }
        return Ok(());
    }
    proposal.materialize_draft_ids_only()
}

#[cfg(not(feature = "test-hooks"))]
fn collect_proposal_device_arrays<'a>(prop: &'a DsparkProposal, out: &mut Vec<&'a MxArray>) {
    collect_proposal_device_arrays_impl(prop, out);
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn collect_proposal_device_arrays<'a>(prop: &'a DsparkProposal, out: &mut Vec<&'a MxArray>) {
    collect_proposal_device_arrays_impl(prop, out);
}

fn collect_proposal_device_arrays_impl<'a>(prop: &'a DsparkProposal, out: &mut Vec<&'a MxArray>) {
    if let Some(ref ids) = prop.device_draft_ids
        && !ids.is_available()
    {
        out.push(ids);
    }
    if let Some(ref sparse) = prop.device_draft_sparse {
        if !sparse.ids.is_available() {
            out.push(&sparse.ids);
        }
        if !sparse.probs.is_available() {
            out.push(&sparse.probs);
        }
    }
}

fn eval_scheduled_draft_arrays(arrays: &[&MxArray], context: &'static str) -> Result<()> {
    #[cfg(any(test, feature = "test-hooks"))]
    TEST_DRAFT_EVAL_COUNT.with(|c| c.set(c.get() + 1));
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(override_res) = TEST_DRAFT_EVAL_OVERRIDE
        .with(|slot| slot.borrow_mut().as_mut().and_then(|f| f(arrays, context)))
    {
        return override_res;
    }
    MxArray::eval_arrays_with_context(arrays, context)
}

fn empty_proposal() -> DsparkProposal {
    DsparkProposal {
        draft_ids: Vec::new(),
        device_draft_ids: None,
        device_draft_sparse: None,
        draft_dists: Vec::new(),
        draft_sparse_dists: Vec::new(),
        keep_probabilities: None,
    }
}

impl<B: HybridSchedulerBackend> HybridStepExecutor<'_, B> {
    fn speculative_failure(
        turn: &mut TurnState<ScheduledTurn<B::PrefixState>>,
        row: &engine::scheduler::StepRow,
        error: Error,
    ) -> RowStepResult {
        let mut result = Self::fail(turn, row, error);
        result.num_computed_tokens = 0;
        result.speculative = Some(SpeculativeRowResult {
            verified_tokens: 0,
            generated_tokens: Vec::new(),
            tree_verified: false,
        });
        result
    }

    pub(super) fn downgrade_missing_draft_owner(
        &mut self,
        turn: &mut TurnState<ScheduledTurn<B::PrefixState>>,
    ) {
        if turn.payload.scheduled_speculation.is_some()
            && !self.inner.has_scheduled_draft_owner(turn.seq_id)
        {
            self.inner.release_scheduled_speculation(turn.seq_id);
            turn.payload.scheduled_speculation = None;
            turn.decode_draft_allowance = 0;
            turn.recurrent_state_bytes = self.inner.recurrent_state_bytes();
            turn.scheduled_state_bytes = 0;
        }
    }

    fn solo_retry_proposal(
        &mut self,
        seq_id: SeqId,
        anchor: u32,
        cap: usize,
        turn_index: usize,
        running: &mut [TurnState<ScheduledTurn<B::PrefixState>>],
        profiling: bool,
    ) -> Result<DsparkProposal> {
        let payload = &mut running[turn_index].payload;
        let rng = payload.scheduled_speculation.as_mut().ok_or_else(|| {
            Error::from_reason("scheduled speculation state missing for capped row")
        })?;
        self.inner.restore_scheduled_draft_handles(seq_id);
        let solo =
            self.inner
                .propose_scheduled(seq_id, anchor, cap, &payload.params, rng, profiling);
        #[cfg(any(test, feature = "test-hooks"))]
        let solo = TEST_SOLO_PROPOSAL_HOOK.with(|slot| {
            if let Some(f) = slot.borrow_mut().as_mut() {
                f(seq_id, solo)
            } else {
                solo
            }
        });
        solo.and_then(|prop| {
            let mut lane_refs: Vec<&MxArray> = Vec::new();
            collect_proposal_device_arrays(&prop, &mut lane_refs);
            if !lane_refs.is_empty() {
                eval_scheduled_draft_arrays(&lane_refs, "scheduled_draft_proposal_solo_retry")?;
            }
            Ok(prop)
        })
    }

    /// Target rows for `queries` and the draft state the step grows
    /// outside the pool. A refusal blocks the row, so the scheduler
    /// reclaims or preempts instead of the draft caches outgrowing memory.
    /// A family on the ledger had the growth admitted by the row's step
    /// claim.
    fn reserve_speculative_step(
        &mut self,
        running: &[Turn<B>],
        turn_index: usize,
        queries: usize,
    ) -> Result<bool> {
        let seq_id = running[turn_index].seq_id;
        if !self.inner.reserve_scheduled_speculation(seq_id, queries)? {
            return Ok(false);
        }
        if self.inner.reclaims_in_order() {
            return Ok(true);
        }
        let own = &running[turn_index];
        let others: Vec<&Turn<B>> = running
            .iter()
            .filter(|turn| turn.seq_id != own.seq_id)
            .collect();
        let queries = u32::try_from(queries).unwrap_or(u32::MAX);
        Ok(draft_shortfall(&*self.inner, own, &others, queries)? == 0)
    }

    pub(super) fn execute_speculative_rows(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<ScheduledTurn<B::PrefixState>>],
    ) -> Result<(Vec<(usize, RowStepResult)>, usize, usize)> {
        let mut results = Vec::new();
        let mut work = Vec::new();
        for (plan_index, row) in plan
            .rows
            .iter()
            .enumerate()
            .filter(|(_, row)| row.kind == StepKind::Decode)
        {
            let turn_index = running
                .iter()
                .position(|turn| turn.seq_id == row.seq_id)
                .ok_or_else(|| Error::from_reason("scheduled verifier lost its owner"))?;
            let turn = &mut running[turn_index];
            timeline::lane_cycle_start(row.seq_id, turn.token_history.len());
            let Some(&anchor) = turn.token_history.last() else {
                results.push((
                    plan_index,
                    Self::speculative_failure(
                        turn,
                        row,
                        Error::from_reason("missing speculative anchor"),
                    ),
                ));
                continue;
            };
            // Prefill creates an un-emitted seed. Every later cycle emits its
            // boundary immediately, leaving that same token pending for KV.
            if !turn.payload.pending_token_emitted {
                turn.payload.generated_tokens.push(anchor);
                turn.payload.profiler.step();
                let eos =
                    anchor == turn.payload.eos_id || turn.payload.extra_eos_ids.contains(&anchor);
                let repetition = check_repetition_cutoff(
                    &turn.payload.generated_tokens,
                    turn.payload.params.max_consecutive_tokens,
                    turn.payload.params.max_ngram_repeats,
                    turn.payload.params.ngram_size,
                );
                let observed = !row.cancel_snapshot
                    && !(eos && !B::STREAM_EOS_TOKEN)
                    && turn
                        .payload
                        .turn_token_observer
                        .as_mut()
                        .is_some_and(|observer| observer.observe_token_id(anchor));
                let seed = PreparedDecodeRow {
                    plan_index,
                    seq_id: row.seq_id,
                    token_id: anchor,
                    terminal: eos || row.cancel_snapshot || repetition.is_some() || observed,
                    at_length: turn.payload.generated_tokens.len()
                        >= turn.payload.params.max_new_tokens.max(0) as usize,
                    stops_at_eos: eos,
                    cancelled: row.cancel_snapshot,
                    repetition,
                    observer_stopped: observed,
                    batch_index: None,
                };
                let is_reasoning = turn.payload.reasoning_tracker.observe_token(anchor);
                Self::finish_decode_row(turn, &seed, is_reasoning);
                turn.payload.pending_token_emitted = true;
                if seed.terminal || seed.at_length {
                    turn.payload.profiler.snapshot_memory_after();
                    turn.payload.profiler.report();
                    timeline::end_lane(row.seq_id);
                    results.push((
                        plan_index,
                        RowStepResult {
                            seq_id: row.seq_id,
                            num_computed_tokens: 0,
                            generated_token: None,
                            speculative: Some(SpeculativeRowResult {
                                verified_tokens: 0,
                                generated_tokens: Vec::new(),
                                tree_verified: false,
                            }),
                            finished: true,
                            allocation_blocked: false,
                            prefill_micros: 0,
                            prefill_in_flight: false,
                        },
                    ));
                    continue;
                }
            }
            if row.cancel_snapshot {
                turn.payload.finish_reason = "cancelled".into();
                turn.payload.profiler.snapshot_memory_after();
                turn.payload.profiler.report();
                timeline::end_lane(row.seq_id);
                results.push((
                    plan_index,
                    RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: 0,
                        generated_token: None,
                        speculative: Some(SpeculativeRowResult {
                            verified_tokens: 0,
                            generated_tokens: Vec::new(),
                            tree_verified: false,
                        }),
                        finished: true,
                        allocation_blocked: false,
                        prefill_micros: 0,
                        prefill_in_flight: false,
                    },
                ));
                continue;
            }
            timeline::lane_mark(row.seq_id, Mark::StopChecks);
            self.downgrade_missing_draft_owner(turn);
            let max_new = turn.payload.params.max_new_tokens.max(0) as usize;
            let remaining = max_new.saturating_sub(turn.payload.generated_tokens.len());
            let mut cap = if turn.payload.scheduled_speculation.is_some() {
                (row.num_tokens as usize).saturating_sub(1)
            } else {
                0
            };
            cap = cap.min(remaining.saturating_sub(1));
            // A thinking cut is a row of this verify: the row keeps its cap.
            let cut = turn.payload.reasoning_tracker.thinking_cut();
            // Reserve before proposal construction. On pressure retry only the
            // known anchor; the scheduler can preempt if even that cannot fit.
            let reserve = self
                .reserve_speculative_step(running, turn_index, cap + 1)
                .and_then(|reserved| {
                    if reserved {
                        Ok(true)
                    } else {
                        cap = 0;
                        self.reserve_speculative_step(running, turn_index, 1)
                    }
                });
            match reserve {
                Ok(true) => timeline::lane_mark(row.seq_id, Mark::Plan),
                Ok(false) => {
                    results.push((plan_index, Self::blocked(row)));
                    continue;
                }
                Err(error) => {
                    results.push((
                        plan_index,
                        Self::speculative_failure(&mut running[turn_index], row, error),
                    ));
                    continue;
                }
            }
            work.push(VerifyWork {
                plan_index,
                turn_index,
                anchor,
                cap,
                remaining,
                proposal: empty_proposal(),
                cut,
            });
        }
        if work.is_empty() {
            return Ok((results, 0, 0));
        }
        if work.len() == 1 {
            #[cfg(any(test, feature = "test-hooks"))]
            let has_test_hooks = TEST_DRAFT_OVERRIDE.with(|slot| slot.borrow().is_some())
                || TEST_POST_BATCH_PROPOSAL_HOOK.with(|slot| slot.borrow().is_some())
                || TEST_SOLO_PROPOSAL_HOOK.with(|slot| slot.borrow().is_some())
                || TEST_DRAFT_EVAL_OVERRIDE.with(|slot| slot.borrow().is_some())
                || TEST_VALIDATE_SCHEDULED_VERIFY_ROW.with(|slot| slot.borrow().is_some());
            #[cfg(not(any(test, feature = "test-hooks")))]
            let has_test_hooks = false;

            let backend_max_nodes = self.inner.solo_tree_max_nodes().clamp(16, 32);
            let mut tree_max_nodes: usize = backend_max_nodes;
            let mut tree_max_depth: usize = work[0]
                .remaining
                .saturating_sub(1)
                .min(tree_max_nodes.saturating_sub(1));
            if let Some(cut) = work[0].cut.as_ref()
                && tree_max_nodes > 16
                && cut.touches(tree_max_depth)
            {
                tree_max_nodes = 16;
                tree_max_depth = work[0].remaining.saturating_sub(1).min(15);
            }
            let solo_tree_eligible = !has_test_hooks
                && work[0].cap >= 1
                && work[0].remaining > 1
                && !work[0]
                    .cut
                    .as_ref()
                    .is_some_and(|c| c.touches(tree_max_depth))
                && running[work[0].turn_index]
                    .payload
                    .scheduled_speculation
                    .is_some();

            if solo_tree_eligible {
                let item_plan_index = work[0].plan_index;
                let item_turn_index = work[0].turn_index;
                let item_anchor = work[0].anchor;
                let item_remaining = work[0].remaining;
                let row = &plan.rows[item_plan_index];
                let seq_id = row.seq_id;
                let first_position = row.token_start;
                let (suppressed_open_token, stop_tokens) = {
                    let turn = &running[item_turn_index];
                    let suppressed = turn.payload.reasoning_tracker.suppressed_open_token();
                    let mut stops = Vec::with_capacity(
                        1 + turn.payload.extra_eos_ids.len()
                            + turn.payload.params.extra_eos_ids.len(),
                    );
                    stops.push(turn.payload.eos_id);
                    for &id in turn
                        .payload
                        .extra_eos_ids
                        .iter()
                        .chain(&turn.payload.params.extra_eos_ids)
                    {
                        if !stops.contains(&id) {
                            stops.push(id);
                        }
                    }
                    (suppressed, stops)
                };
                let solo_prof = running[item_turn_index].payload.profiler.is_enabled();
                let verify_t0 = solo_prof.then(Instant::now);
                let solo_tree_res = {
                    let turn = &mut running[item_turn_index];
                    let token_history = &turn.token_history;
                    let params = &turn.payload.params;
                    let rng = turn.payload.scheduled_speculation.as_mut().ok_or_else(|| {
                        Error::from_reason("scheduled speculation state missing for solo tree")
                    })?;
                    let _stream_context = StreamContext::new(Stream::default(DeviceType::Gpu));
                    let _focus = timeline::focus_lane(seq_id);
                    self.inner
                        .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                            seq_id,
                            anchor: item_anchor,
                            first_position,
                            max_nodes: tree_max_nodes,
                            max_depth: tree_max_depth,
                            token_history,
                            params,
                            suppressed_open_token,
                            stop_tokens: &stop_tokens,
                            rng,
                        })
                };
                match solo_tree_res {
                    Ok(None) => {
                        // Fall straight through to the 1D speculative wave with zero overhead.
                    }
                    Err(error) => {
                        self.inner.abort_scheduled_solo_verify_tree(seq_id);
                        self.inner.release_scheduled_speculation(seq_id);
                        results.push((
                            item_plan_index,
                            Self::speculative_failure(&mut running[item_turn_index], row, error),
                        ));
                        return Ok((results, 0, 0));
                    }
                    Ok(Some(solo_out)) => {
                        if let Some(t0) = verify_t0 {
                            let d = t0.elapsed();
                            running[item_turn_index]
                                .payload
                                .profiler
                                .record_duration("tree_verify", d);
                        }
                        let accept_t0 = solo_prof.then(Instant::now);
                        let ScheduledSoloTreeVerifyResult {
                            tree: tree_out,
                            trailing_empty_row_error,
                        } = solo_out;
                        if let Some(budget) = self.inner.scheduled_verification_budget() {
                            budget.clear();
                        }
                        let valid_tree_out = !tree_out.emitted_tokens.is_empty()
                            && tree_out.accepted_nodes.len() == tree_out.emitted_tokens.len()
                            && tree_out.accepted_nodes.first() == Some(&0)
                            && tree_out.tree_nodes >= tree_out.accepted_nodes.len()
                            && tree_out.tree_nodes <= tree_max_nodes
                            && tree_out.emitted_tokens.len() <= item_remaining
                            && tree_out
                                .accepted_nodes
                                .iter()
                                .all(|&node| node < tree_out.tree_nodes)
                            && tree_out.accepted_nodes.windows(2).all(|w| w[0] < w[1]);
                        if !valid_tree_out {
                            self.inner.abort_scheduled_solo_verify_tree(seq_id);
                            self.inner.release_scheduled_speculation(seq_id);
                            let error = Error::from_reason(format!(
                                "scheduled solo verify tree contract violation: emitted={}, accepted_nodes={:?}, tree_nodes={}, remaining={item_remaining}",
                                tree_out.emitted_tokens.len(),
                                tree_out.accepted_nodes,
                                tree_out.tree_nodes,
                            ));
                            results.push((
                                item_plan_index,
                                Self::speculative_failure(
                                    &mut running[item_turn_index],
                                    row,
                                    error,
                                ),
                            ));
                            return Ok((results, 0, 0));
                        }
                        timeline::lane_mark(seq_id, Mark::VerifyWait);
                        timeline::lane_mark(seq_id, Mark::Accept);
                        let raw_emitted_len = tree_out.emitted_tokens.len();
                        let (tokens, clamp, effective_count, prefix_ends_or_cuts) = {
                            let turn = &mut running[item_turn_index];
                            let mut tokens = tree_out.emitted_tokens;
                            let raw_accepted_drafts =
                                tree_out.accepted_nodes.len().saturating_sub(1);
                            let budget_limit = turn
                                .payload
                                .reasoning_tracker
                                .speculative_wave_limit(&tokens);
                            let truncated_by_budget = budget_limit < raw_emitted_len;
                            let effective_count = if truncated_by_budget {
                                tokens.truncate(budget_limit);
                                budget_limit.saturating_sub(1)
                            } else {
                                raw_accepted_drafts
                            };
                            let cancelled = turn.cancelled.as_ref();
                            let observer = &mut turn.payload.turn_token_observer;
                            let max_new = turn.payload.params.max_new_tokens.max(0) as usize;
                            let clamp = clamp_dspark_cycle(
                                &turn.payload.generated_tokens,
                                &tokens,
                                effective_count,
                                &turn.payload.params,
                                max_new,
                                turn.payload.eos_id,
                                || cancelled.is_some_and(|flag| flag.load(Ordering::Relaxed)),
                                |token| {
                                    observer
                                        .as_mut()
                                        .is_some_and(|observer| observer.observe_token_id(token))
                                },
                            );
                            tokens.truncate(clamp.emit_count);
                            let prefix_ends_or_cuts = clamp.stop.is_some()
                                || turn
                                    .payload
                                    .generated_tokens
                                    .len()
                                    .saturating_add(clamp.emit_count)
                                    >= max_new
                                || truncated_by_budget
                                || clamp.emit_count < raw_emitted_len
                                || (trailing_empty_row_error.is_some()
                                    && reasoning_tracker_cuts_after_prefix(
                                        &turn.payload.reasoning_tracker,
                                        &tokens,
                                    ));
                            timeline::lane_counts(
                                seq_id,
                                tree_out.draft_count,
                                effective_count,
                                clamp.emit_count,
                            );
                            timeline::lane_mark(seq_id, Mark::StopClamp);
                            (tokens, clamp, effective_count, prefix_ends_or_cuts)
                        };
                        if let Some(err_msg) = trailing_empty_row_error
                            && !prefix_ends_or_cuts
                        {
                            self.inner.abort_scheduled_solo_verify_tree(seq_id);
                            self.inner.release_scheduled_speculation(seq_id);
                            results.push((
                                item_plan_index,
                                Self::speculative_failure(
                                    &mut running[item_turn_index],
                                    row,
                                    Error::from_reason(err_msg),
                                ),
                            ));
                            return Ok((results, 0, 0));
                        }
                        let keep_nodes = &tree_out.accepted_nodes[..clamp.keep];
                        let keep_contiguous = keep_nodes
                            .iter()
                            .enumerate()
                            .all(|(idx, &node)| idx == node);
                        let will_continue = {
                            let turn = &running[item_turn_index];
                            let max_new = turn.payload.params.max_new_tokens.max(0) as usize;
                            let remaining_after = max_new.saturating_sub(
                                turn.payload
                                    .generated_tokens
                                    .len()
                                    .saturating_add(tokens.len()),
                            );
                            clamp.stop.is_none()
                                && remaining_after > 1
                                && !reasoning_tracker_cuts_after_prefix(
                                    &turn.payload.reasoning_tracker,
                                    &tokens,
                                )
                        };
                        if let Some(t0) = accept_t0 {
                            let d = t0.elapsed();
                            running[item_turn_index]
                                .payload
                                .profiler
                                .record_duration("tree_accept", d);
                        }
                        let commit_t0 = solo_prof.then(Instant::now);
                        let commit_res =
                            self.inner.commit_scheduled_solo_verify_tree_with_continue(
                                seq_id,
                                keep_nodes,
                                keep_contiguous,
                                &tokens,
                                will_continue,
                            );
                        if let Some(t0) = commit_t0 {
                            let d = t0.elapsed();
                            running[item_turn_index]
                                .payload
                                .profiler
                                .record_duration("tree_commit", d);
                        }
                        if let Err(error) = commit_res {
                            self.inner.abort_scheduled_solo_verify_tree(seq_id);
                            self.inner.release_scheduled_speculation(seq_id);
                            results.push((
                                item_plan_index,
                                Self::speculative_failure(
                                    &mut running[item_turn_index],
                                    row,
                                    error,
                                ),
                            ));
                            return Ok((results, 0, 0));
                        }
                        crate::array::maybe_clear_cache_for_paged_step(plan.global_step as i32);
                        let turn = &mut running[item_turn_index];
                        self.downgrade_missing_draft_owner(turn);
                        if tree_out.draft_count >= 1 {
                            turn.payload.profiler.record_mtp_cycle(
                                tree_out.draft_count,
                                tree_out.accepted_draft_count.min(effective_count),
                            );
                        }
                        timeline::lane_mark(seq_id, Mark::PostCommit);
                        for (index, &token) in tokens.iter().enumerate() {
                            turn.payload.generated_tokens.push(token);
                            turn.payload.profiler.step();
                            let reasoning = turn.payload.reasoning_tracker.observe_token(token);
                            turn.payload.last_is_reasoning = reasoning;
                            turn.payload.profiler.mark_first_token();
                            let cancel_token = clamp.stop == Some(CycleStop::Cancelled)
                                && index + 1 == tokens.len();
                            let eos = token == turn.payload.eos_id
                                || turn.payload.extra_eos_ids.contains(&token);
                            if !cancel_token
                                && !(eos && !B::STREAM_EOS_TOKEN)
                                && turn.payload.response.sink().is_some()
                            {
                                Self::stream_token(turn, token, reasoning);
                            }
                        }
                        if !tokens.is_empty() {
                            turn.payload.clock.token_event();
                        }
                        timeline::lane_mark(seq_id, Mark::Emit);
                        let finished = clamp.stop.is_some()
                            || turn.payload.generated_tokens.len()
                                >= turn.payload.params.max_new_tokens.max(0) as usize;
                        if let Some(stop) = clamp.stop {
                            turn.payload.finish_reason = match stop {
                                CycleStop::Length => "length",
                                CycleStop::Stop => "stop",
                                CycleStop::Cancelled => "cancelled",
                                CycleStop::Repetition(reason) => reason,
                            }
                            .into();
                        }
                        if finished {
                            turn.payload.profiler.snapshot_memory_after();
                            turn.payload.profiler.report();
                            timeline::end_lane(seq_id);
                        }
                        results.push((
                            item_plan_index,
                            RowStepResult {
                                seq_id: turn.seq_id,
                                num_computed_tokens: clamp.keep as u32,
                                generated_token: None,
                                speculative: Some(SpeculativeRowResult {
                                    verified_tokens: tree_out.tree_nodes as u32,
                                    generated_tokens: tokens,
                                    tree_verified: true,
                                }),
                                finished,
                                allocation_blocked: false,
                                prefill_micros: 0,
                                prefill_in_flight: false,
                            },
                        ));
                        return Ok((results, 1, 0));
                    }
                }
            }
        }
        if multi_lane_tree_lane_allowed(work.len(), self.inner.multi_lane_tree_max_lanes()) {
            #[cfg(any(test, feature = "test-hooks"))]
            let has_test_hooks = TEST_DRAFT_OVERRIDE.with(|slot| slot.borrow().is_some())
                || TEST_POST_BATCH_PROPOSAL_HOOK.with(|slot| slot.borrow().is_some())
                || TEST_SOLO_PROPOSAL_HOOK.with(|slot| slot.borrow().is_some())
                || TEST_DRAFT_EVAL_OVERRIDE.with(|slot| slot.borrow().is_some())
                || TEST_VALIDATE_SCHEDULED_VERIFY_ROW.with(|slot| slot.borrow().is_some());
            #[cfg(not(any(test, feature = "test-hooks")))]
            let has_test_hooks = false;

            const MULTI_LANE_TREE_MAX_TOTAL_ROWS: usize = 32;
            const MULTI_LANE_TREE_MAX_LANE_NODES: usize = 16;

            let is_spec_lane: Vec<bool> = work
                .iter()
                .map(|item| {
                    item.cap >= 1
                        && item.remaining > 1
                        && running[item.turn_index]
                            .payload
                            .scheduled_speculation
                            .is_some()
                })
                .collect();
            let spec_lanes = is_spec_lane.iter().filter(|&&s| s).count();
            // Lift the flat symmetric `32 / spec_lanes` cap to per-lane upper bounds
            // `min(16, item.remaining)` (`1` for AR peers) while enforcing the
            // wave-level `sum(tree_nodes) <= 32` budget below so the backend's joint
            // survival-probability allocator can assign ragged trees (e.g. `[15, 3, 2, 2]`).
            let lane_budgets: Vec<(usize, usize)> = work
                .iter()
                .zip(&is_spec_lane)
                .map(|(item, &is_spec)| {
                    if is_spec {
                        let max_nodes = MULTI_LANE_TREE_MAX_LANE_NODES.min(item.remaining);
                        let max_depth = item
                            .remaining
                            .saturating_sub(1)
                            .min(max_nodes.saturating_sub(1))
                            .min(15);
                        (max_nodes, max_depth)
                    } else {
                        (1, 0)
                    }
                })
                .collect();
            let multi_tree_eligible = !has_test_hooks
                && spec_lanes >= 1
                && work.len() < MULTI_LANE_TREE_MAX_TOTAL_ROWS
                && work
                    .iter()
                    .zip(&lane_budgets)
                    .all(|(item, &(_, max_depth))| {
                        !item.cut.as_ref().is_some_and(|c| c.touches(max_depth))
                    });

            if multi_tree_eligible {
                let mut suppressed_per_lane: Vec<Option<u32>> = Vec::with_capacity(work.len());
                let mut stop_tokens_per_lane: Vec<Vec<u32>> = Vec::with_capacity(work.len());
                let mut seq_ids: Vec<SeqId> = Vec::with_capacity(work.len());
                for item in &work {
                    let row = &plan.rows[item.plan_index];
                    seq_ids.push(row.seq_id);
                    let turn = &running[item.turn_index];
                    let suppressed = turn.payload.reasoning_tracker.suppressed_open_token();
                    let mut stops = Vec::with_capacity(
                        1 + turn.payload.extra_eos_ids.len()
                            + turn.payload.params.extra_eos_ids.len(),
                    );
                    stops.push(turn.payload.eos_id);
                    for &id in turn
                        .payload
                        .extra_eos_ids
                        .iter()
                        .chain(&turn.payload.params.extra_eos_ids)
                    {
                        if !stops.contains(&id) {
                            stops.push(id);
                        }
                    }
                    suppressed_per_lane.push(suppressed);
                    stop_tokens_per_lane.push(stops);
                }

                let wave_prof = work
                    .iter()
                    .any(|item| running[item.turn_index].payload.profiler.is_enabled());
                let verify_t0 = wave_prof.then(Instant::now);
                let multi_tree_res = {
                    let mut by_turn: HashMap<usize, &mut TurnState<ScheduledTurn<B::PrefixState>>> =
                        running.iter_mut().enumerate().collect();
                    let mut reqs: Vec<ScheduledMultiLaneTreeLaneRequest<'_>> =
                        Vec::with_capacity(work.len());
                    for (idx, item) in work.iter().enumerate() {
                        let row = &plan.rows[item.plan_index];
                        let turn = by_turn.remove(&item.turn_index).ok_or_else(|| {
                            Error::from_reason("scheduled multi-lane tree duplicate turn")
                        })?;
                        let token_history: &[u32] = &turn.token_history;
                        let payload = &mut turn.payload;
                        let params: &engine::params::ChatParams = &payload.params;
                        let rng = payload
                            .scheduled_speculation
                            .as_mut()
                            .map(|r| r as &mut dyn rand::Rng);
                        let (max_nodes, max_depth) = lane_budgets[idx];
                        reqs.push(ScheduledMultiLaneTreeLaneRequest {
                            seq_id: row.seq_id,
                            anchor: item.anchor,
                            first_position: row.token_start,
                            max_nodes,
                            max_depth,
                            speculative: is_spec_lane[idx],
                            token_history,
                            params,
                            suppressed_open_token: suppressed_per_lane[idx],
                            stop_tokens: &stop_tokens_per_lane[idx],
                            rng,
                        });
                    }
                    let _stream_context = StreamContext::new(Stream::default(DeviceType::Gpu));
                    self.inner.try_verify_scheduled_multi_lane_tree(&mut reqs)
                };

                match multi_tree_res {
                    Ok(None) => {
                        // Fall straight through to the 1D speculative wave with zero overhead.
                    }
                    Err(error) => {
                        self.inner.abort_scheduled_multi_lane_verify_tree(&seq_ids);
                        for (idx, item) in work.iter().enumerate() {
                            let seq_id = seq_ids[idx];
                            self.inner.release_scheduled_speculation(seq_id);
                            results.push((
                                item.plan_index,
                                Self::speculative_failure(
                                    &mut running[item.turn_index],
                                    &plan.rows[item.plan_index],
                                    Error::from_reason(error.reason.clone()),
                                ),
                            ));
                        }
                        return Ok((results, 0, 0));
                    }
                    Ok(Some(lane_outputs)) => {
                        if let Some(t0) = verify_t0 {
                            let verify_elapsed = t0.elapsed();
                            for item in &work {
                                let turn = &mut running[item.turn_index];
                                if turn.payload.profiler.is_enabled() {
                                    turn.payload
                                        .profiler
                                        .record_duration("tree_verify", verify_elapsed);
                                }
                            }
                        }
                        let accept_t0 = wave_prof.then(Instant::now);
                        if lane_outputs.len() != work.len() {
                            self.inner.abort_scheduled_multi_lane_verify_tree(&seq_ids);
                            let err_msg = format!(
                                "scheduled multi-lane verify tree output count {} != work len {}",
                                lane_outputs.len(),
                                work.len()
                            );
                            for (idx, item) in work.iter().enumerate() {
                                self.inner.release_scheduled_speculation(seq_ids[idx]);
                                results.push((
                                    item.plan_index,
                                    Self::speculative_failure(
                                        &mut running[item.turn_index],
                                        &plan.rows[item.plan_index],
                                        Error::from_reason(err_msg.clone()),
                                    ),
                                ));
                            }
                            return Ok((results, 0, 0));
                        }
                        let total_tree_nodes: usize = lane_outputs
                            .iter()
                            .filter_map(|res| res.as_ref().ok())
                            .fold(0usize, |acc, out| acc.saturating_add(out.tree.tree_nodes));
                        if total_tree_nodes > MULTI_LANE_TREE_MAX_TOTAL_ROWS {
                            self.inner.abort_scheduled_multi_lane_verify_tree(&seq_ids);
                            let err_msg = format!(
                                "scheduled multi-lane verify tree wave contract violation: total tree_nodes {total_tree_nodes} > {MULTI_LANE_TREE_MAX_TOTAL_ROWS}"
                            );
                            for (idx, item) in work.iter().enumerate() {
                                self.inner.release_scheduled_speculation(seq_ids[idx]);
                                results.push((
                                    item.plan_index,
                                    Self::speculative_failure(
                                        &mut running[item.turn_index],
                                        &plan.rows[item.plan_index],
                                        Error::from_reason(err_msg.clone()),
                                    ),
                                ));
                            }
                            return Ok((results, 0, 0));
                        }
                        if let Some(budget) = self.inner.scheduled_verification_budget() {
                            budget.clear();
                        }

                        struct StagedMultiLaneTree {
                            work_idx: usize,
                            seq_id: SeqId,
                            tree_out: engine::backend::DsparkTreeGreedyResult,
                            tokens: Vec<u32>,
                            clamp: engine::dspark_turn::DsparkCycleDecision,
                            effective_count: usize,
                            keep_contiguous: bool,
                            will_continue: bool,
                        }

                        let mut staged: Vec<StagedMultiLaneTree> = Vec::with_capacity(work.len());
                        for (idx, (item, lane_res)) in work.iter().zip(lane_outputs).enumerate() {
                            let row = &plan.rows[item.plan_index];
                            let seq_id = row.seq_id;
                            let lane_out = match lane_res {
                                Ok(out) => out,
                                Err(error) => {
                                    self.inner.abort_scheduled_multi_lane_verify_tree(&[seq_id]);
                                    self.inner.release_scheduled_speculation(seq_id);
                                    results.push((
                                        item.plan_index,
                                        Self::speculative_failure(
                                            &mut running[item.turn_index],
                                            row,
                                            error,
                                        ),
                                    ));
                                    continue;
                                }
                            };
                            let (lane_max_nodes, _) = lane_budgets[idx];
                            let ScheduledSoloTreeVerifyResult {
                                tree: tree_out,
                                trailing_empty_row_error,
                            } = lane_out;
                            let valid_tree_out = !tree_out.emitted_tokens.is_empty()
                                && tree_out.accepted_nodes.len() == tree_out.emitted_tokens.len()
                                && tree_out.accepted_nodes.first() == Some(&0)
                                && tree_out.tree_nodes >= tree_out.accepted_nodes.len()
                                && tree_out.tree_nodes <= lane_max_nodes
                                && tree_out.emitted_tokens.len() <= item.remaining
                                && tree_out
                                    .accepted_nodes
                                    .iter()
                                    .all(|&node| node < tree_out.tree_nodes)
                                && tree_out.accepted_nodes.windows(2).all(|w| w[0] < w[1]);
                            if !valid_tree_out {
                                self.inner.abort_scheduled_multi_lane_verify_tree(&[seq_id]);
                                self.inner.release_scheduled_speculation(seq_id);
                                let error = Error::from_reason(format!(
                                    "scheduled multi-lane verify tree contract violation: emitted={}, accepted_nodes={:?}, tree_nodes={}, max_nodes={lane_max_nodes}, remaining={}",
                                    tree_out.emitted_tokens.len(),
                                    tree_out.accepted_nodes,
                                    tree_out.tree_nodes,
                                    item.remaining,
                                ));
                                results.push((
                                    item.plan_index,
                                    Self::speculative_failure(
                                        &mut running[item.turn_index],
                                        row,
                                        error,
                                    ),
                                ));
                                continue;
                            }
                            timeline::lane_mark(seq_id, Mark::VerifyWait);
                            timeline::lane_mark(seq_id, Mark::Accept);
                            let raw_emitted_len = tree_out.emitted_tokens.len();
                            let (tokens, clamp, effective_count, prefix_ends_or_cuts) = {
                                let turn = &mut running[item.turn_index];
                                let mut tokens = tree_out.emitted_tokens.clone();
                                let raw_accepted_drafts =
                                    tree_out.accepted_nodes.len().saturating_sub(1);
                                let budget_limit = turn
                                    .payload
                                    .reasoning_tracker
                                    .speculative_wave_limit(&tokens);
                                let truncated_by_budget = budget_limit < raw_emitted_len;
                                let effective_count = if truncated_by_budget {
                                    tokens.truncate(budget_limit);
                                    budget_limit.saturating_sub(1)
                                } else {
                                    raw_accepted_drafts
                                };
                                let cancelled = turn.cancelled.as_ref();
                                let observer = &mut turn.payload.turn_token_observer;
                                let max_new = turn.payload.params.max_new_tokens.max(0) as usize;
                                let clamp = clamp_dspark_cycle(
                                    &turn.payload.generated_tokens,
                                    &tokens,
                                    effective_count,
                                    &turn.payload.params,
                                    max_new,
                                    turn.payload.eos_id,
                                    || cancelled.is_some_and(|flag| flag.load(Ordering::Relaxed)),
                                    |token| {
                                        observer.as_mut().is_some_and(|observer| {
                                            observer.observe_token_id(token)
                                        })
                                    },
                                );
                                tokens.truncate(clamp.emit_count);
                                let prefix_ends_or_cuts = clamp.stop.is_some()
                                    || turn
                                        .payload
                                        .generated_tokens
                                        .len()
                                        .saturating_add(clamp.emit_count)
                                        >= max_new
                                    || truncated_by_budget
                                    || clamp.emit_count < raw_emitted_len
                                    || (trailing_empty_row_error.is_some()
                                        && reasoning_tracker_cuts_after_prefix(
                                            &turn.payload.reasoning_tracker,
                                            &tokens,
                                        ));
                                timeline::lane_counts(
                                    seq_id,
                                    tree_out.draft_count,
                                    effective_count,
                                    clamp.emit_count,
                                );
                                timeline::lane_mark(seq_id, Mark::StopClamp);
                                (tokens, clamp, effective_count, prefix_ends_or_cuts)
                            };
                            if let Some(err_msg) = trailing_empty_row_error
                                && !prefix_ends_or_cuts
                            {
                                self.inner.abort_scheduled_multi_lane_verify_tree(&[seq_id]);
                                self.inner.release_scheduled_speculation(seq_id);
                                results.push((
                                    item.plan_index,
                                    Self::speculative_failure(
                                        &mut running[item.turn_index],
                                        row,
                                        Error::from_reason(err_msg),
                                    ),
                                ));
                                continue;
                            }
                            let keep_nodes = &tree_out.accepted_nodes[..clamp.keep];
                            let keep_contiguous =
                                keep_nodes.iter().enumerate().all(|(i, &node)| i == node);
                            let will_continue = {
                                let turn = &running[item.turn_index];
                                let max_new = turn.payload.params.max_new_tokens.max(0) as usize;
                                let remaining_after = max_new.saturating_sub(
                                    turn.payload
                                        .generated_tokens
                                        .len()
                                        .saturating_add(tokens.len()),
                                );
                                clamp.stop.is_none()
                                    && remaining_after > 1
                                    && !reasoning_tracker_cuts_after_prefix(
                                        &turn.payload.reasoning_tracker,
                                        &tokens,
                                    )
                            };
                            staged.push(StagedMultiLaneTree {
                                work_idx: idx,
                                seq_id,
                                tree_out,
                                tokens,
                                clamp,
                                effective_count,
                                keep_contiguous,
                                will_continue,
                            });
                        }
                        if let Some(t0) = accept_t0
                            && !staged.is_empty()
                        {
                            let accept_elapsed = t0.elapsed();
                            for st in &staged {
                                let turn = &mut running[work[st.work_idx].turn_index];
                                if turn.payload.profiler.is_enabled() {
                                    turn.payload
                                        .profiler
                                        .record_duration("tree_accept", accept_elapsed);
                                }
                            }
                        }

                        let commit_results: Vec<Result<()>> = if staged.is_empty() {
                            Vec::new()
                        } else {
                            let commit_reqs: Vec<ScheduledMultiLaneTreeCommit<'_>> = staged
                                .iter()
                                .map(|st| ScheduledMultiLaneTreeCommit {
                                    seq_id: st.seq_id,
                                    keep_nodes: &st.tree_out.accepted_nodes[..st.clamp.keep],
                                    is_contiguous_prefix: st.keep_contiguous,
                                    emitted_tokens: &st.tokens,
                                })
                                .collect();
                            let will_continue_flags: Vec<bool> =
                                staged.iter().map(|st| st.will_continue).collect();
                            let commit_t0 = wave_prof.then(Instant::now);
                            let res = match self
                                .inner
                                .commit_scheduled_multi_lane_verify_tree_with_continue(
                                    &commit_reqs,
                                    &will_continue_flags,
                                ) {
                                Ok(v) if v.len() == staged.len() => v,
                                Ok(_) => (0..staged.len())
                                    .map(|_| {
                                        Err(Error::from_reason(
                                            "scheduled multi-lane tree commit count mismatch",
                                        ))
                                    })
                                    .collect(),
                                Err(err) => (0..staged.len())
                                    .map(|_| Err(Error::from_reason(err.reason.clone())))
                                    .collect(),
                            };
                            if let Some(t0) = commit_t0 {
                                let commit_elapsed = t0.elapsed();
                                for st in &staged {
                                    let turn = &mut running[work[st.work_idx].turn_index];
                                    if turn.payload.profiler.is_enabled() {
                                        turn.payload
                                            .profiler
                                            .record_duration("tree_commit", commit_elapsed);
                                    }
                                }
                            }
                            res
                        };
                        crate::array::maybe_clear_cache_for_paged_step(plan.global_step as i32);

                        let mut committed_count = 0usize;
                        for (st, commit_res) in staged.into_iter().zip(commit_results) {
                            let item = &work[st.work_idx];
                            let row = &plan.rows[item.plan_index];
                            if let Err(error) = commit_res {
                                self.inner
                                    .abort_scheduled_multi_lane_verify_tree(&[st.seq_id]);
                                self.inner.release_scheduled_speculation(st.seq_id);
                                results.push((
                                    item.plan_index,
                                    Self::speculative_failure(
                                        &mut running[item.turn_index],
                                        row,
                                        error,
                                    ),
                                ));
                                continue;
                            }
                            committed_count += 1;
                            let turn = &mut running[item.turn_index];
                            self.downgrade_missing_draft_owner(turn);
                            if st.tree_out.draft_count >= 1 {
                                turn.payload.profiler.record_mtp_cycle(
                                    st.tree_out.draft_count,
                                    st.tree_out.accepted_draft_count.min(st.effective_count),
                                );
                            }
                            timeline::lane_mark(st.seq_id, Mark::PostCommit);
                            for (index, &token) in st.tokens.iter().enumerate() {
                                turn.payload.generated_tokens.push(token);
                                turn.payload.profiler.step();
                                let reasoning = turn.payload.reasoning_tracker.observe_token(token);
                                turn.payload.last_is_reasoning = reasoning;
                                turn.payload.profiler.mark_first_token();
                                let cancel_token = st.clamp.stop == Some(CycleStop::Cancelled)
                                    && index + 1 == st.tokens.len();
                                let eos = token == turn.payload.eos_id
                                    || turn.payload.extra_eos_ids.contains(&token);
                                if !cancel_token
                                    && !(eos && !B::STREAM_EOS_TOKEN)
                                    && turn.payload.response.sink().is_some()
                                {
                                    Self::stream_token(turn, token, reasoning);
                                }
                            }
                            if !st.tokens.is_empty() {
                                turn.payload.clock.token_event();
                            }
                            timeline::lane_mark(st.seq_id, Mark::Emit);
                            let finished = st.clamp.stop.is_some()
                                || turn.payload.generated_tokens.len()
                                    >= turn.payload.params.max_new_tokens.max(0) as usize;
                            if let Some(stop) = st.clamp.stop {
                                turn.payload.finish_reason = match stop {
                                    CycleStop::Length => "length",
                                    CycleStop::Stop => "stop",
                                    CycleStop::Cancelled => "cancelled",
                                    CycleStop::Repetition(reason) => reason,
                                }
                                .into();
                            }
                            if finished {
                                turn.payload.profiler.snapshot_memory_after();
                                turn.payload.profiler.report();
                                timeline::end_lane(st.seq_id);
                            }
                            results.push((
                                item.plan_index,
                                RowStepResult {
                                    seq_id: turn.seq_id,
                                    num_computed_tokens: st.clamp.keep as u32,
                                    generated_token: None,
                                    speculative: Some(SpeculativeRowResult {
                                        verified_tokens: st.tree_out.tree_nodes as u32,
                                        generated_tokens: st.tokens,
                                        tree_verified: true,
                                    }),
                                    finished,
                                    allocation_blocked: false,
                                    prefill_micros: 0,
                                    prefill_in_flight: false,
                                },
                            ));
                        }
                        return Ok((results, committed_count, 0));
                    }
                }
            }
        }
        // A mixed fixed/adaptive speculative wave keeps the fixed policy.
        // A speculative owner can temporarily have cap zero under pressure or
        // forcing; that does not turn it into an ordinary AR peer.
        let eligible = work.iter().any(|item| item.cap > 0)
            && work.iter().all(|item| {
                let params = &running[item.turn_index].payload.params;
                running[item.turn_index]
                    .payload
                    .scheduled_speculation
                    .is_none()
                    || (params.mtp_adaptive_depth
                        && crate::sampling::is_greedy_temperature(
                            params
                                .sampling_config
                                .and_then(|c| c.temperature)
                                .unwrap_or(1.0),
                        ))
            });
        let profile_rows = work
            .iter()
            .map(|item| {
                let row = &plan.rows[item.plan_index];
                engine::verification_budget::ScheduledBudgetRow {
                    seq_id: row.seq_id,
                    context_band: row.token_start / 2048,
                    cap: item.cap,
                }
            })
            .collect::<Vec<_>>();
        let mut profiling = false;
        let probe = self
            .inner
            .scheduled_verification_budget()
            .and_then(|policy| {
                if eligible {
                    policy.configure(&profile_rows);
                    profiling = true;
                    policy.next_probe()
                } else {
                    policy.clear();
                    None
                }
            });
        let seq_ids = profile_rows
            .iter()
            .map(|row| row.seq_id)
            .collect::<Vec<_>>();
        if profiling {
            self.inner.complete_scheduled_draft_state(&seq_ids)?;
        }
        let wave_started = profiling.then(Instant::now);
        let wave_prof_enabled = work
            .iter()
            .any(|item| running[item.turn_index].payload.profiler.is_enabled());
        let zero_probe = probe
            .as_ref()
            .is_some_and(|shape| shape.iter().all(|&n| n == 0));
        let mut proposals: Vec<Result<DsparkProposal>> =
            (0..work.len()).map(|_| Ok(empty_proposal())).collect();
        let mut eligible_work_indices = Vec::new();
        for (wi, item) in work.iter().enumerate() {
            if item.cap > 0 && !zero_probe {
                if running[item.turn_index]
                    .payload
                    .scheduled_speculation
                    .is_some()
                {
                    eligible_work_indices.push(wi);
                } else {
                    proposals[wi] = Err(Error::from_reason(
                        "scheduled speculation state missing for capped row",
                    ));
                    timeline::lane_mark(plan.rows[item.plan_index].seq_id, Mark::DraftSubmit);
                }
            }
        }
        let draft_started =
            (wave_prof_enabled && !eligible_work_indices.is_empty()).then(Instant::now);
        if !eligible_work_indices.is_empty() {
            let mut by_turn: HashMap<usize, &mut TurnState<ScheduledTurn<B::PrefixState>>> =
                running.iter_mut().enumerate().collect();
            let mut batch_reqs = Vec::with_capacity(eligible_work_indices.len());
            for &wi in &eligible_work_indices {
                let item = &work[wi];
                let row = &plan.rows[item.plan_index];
                let turn = by_turn
                    .remove(&item.turn_index)
                    .ok_or_else(|| Error::from_reason("scheduled verifier duplicate turn"))?;
                let payload = &mut turn.payload;
                let rng = payload.scheduled_speculation.as_mut().ok_or_else(|| {
                    Error::from_reason("scheduled speculation state missing for capped row")
                })?;
                batch_reqs.push(ScheduledProposalRequest {
                    seq_id: row.seq_id,
                    anchor: item.anchor,
                    max_drafts: item.cap,
                    params: &payload.params,
                    rng,
                    confidence: profiling,
                });
            }
            let batch_out = if batch_reqs.len() == 1 {
                let _focus = timeline::focus_lane(batch_reqs[0].seq_id);
                self.inner.propose_scheduled_batch(&mut batch_reqs)
            } else {
                self.inner.propose_scheduled_batch(&mut batch_reqs)
            };
            let mut batch_iter = batch_out.into_iter();
            for &wi in &eligible_work_indices {
                timeline::lane_mark(plan.rows[work[wi].plan_index].seq_id, Mark::DraftSubmit);
                proposals[wi] = batch_iter.next().unwrap_or_else(|| {
                    Err(Error::from_reason("scheduled proposal width mismatch"))
                });
            }
        }
        #[cfg(any(test, feature = "test-hooks"))]
        {
            let wave_seqs: Vec<u32> = work
                .iter()
                .map(|item| plan.rows[item.plan_index].seq_id)
                .collect();
            TEST_POST_BATCH_PROPOSAL_HOOK.with(|slot| {
                if let Some(f) = slot.borrow_mut().as_mut() {
                    f(&wave_seqs, &mut proposals);
                }
            });
        }
        let mut proposed = Vec::with_capacity(work.len());
        #[cfg(any(test, feature = "test-hooks"))]
        let has_test_draft_override = TEST_DRAFT_OVERRIDE.with(|slot| slot.borrow().is_some());
        #[cfg(not(any(test, feature = "test-hooks")))]
        let has_test_draft_override = false;
        let has_any_device_draft = proposals
            .iter()
            .any(|p| p.as_ref().is_ok_and(|pr| pr.device_draft_ids.is_some()));
        let use_device_verify = self.inner.supports_device_scheduled_verify()
            && has_any_device_draft
            && !profiling
            && !has_test_draft_override
            && work.iter().zip(&proposals).all(|(item, p)| {
                let params = &running[item.turn_index].payload.params;
                let penalties_no_op = params.repetition_penalty == 1.0
                    && params.presence_penalty == 0.0
                    && params.frequency_penalty == 0.0;
                let greedy = crate::sampling::is_greedy_temperature(
                    params
                        .sampling_config
                        .and_then(|c| c.temperature)
                        .unwrap_or(1.0),
                );
                p.as_ref().is_ok_and(|pr| {
                    let Ok(len) = pr.draft_len() else {
                        return false;
                    };
                    if len > item.cap {
                        return false;
                    }
                    if item.cut.as_ref().is_some_and(|c| c.touches(len)) {
                        return false;
                    }
                    if pr.device_draft_ids.is_some() {
                        penalties_no_op
                            && (greedy
                                || len == 0
                                || pr.device_draft_sparse.is_some()
                                || (pr.draft_dists.len() == len
                                    && pr.draft_sparse_dists.is_empty()))
                    } else {
                        pr.draft_ids.len() == len && pr.draft_ids.iter().all(|&tok| tok >= 0)
                    }
                })
            });
        if use_device_verify {
            for (mut item, proposal) in work.into_iter().zip(proposals) {
                let turn = &mut running[item.turn_index];
                let row = &plan.rows[item.plan_index];
                match proposal {
                    Ok(proposal)
                        if proposal
                            .draft_len()
                            .map(|len| len <= item.cap)
                            .unwrap_or(false) =>
                    {
                        item.proposal = proposal;
                        proposed.push(item);
                    }
                    outcome => {
                        let error = outcome.err().unwrap_or_else(|| {
                            Error::from_reason("invalid scheduled draft proposal")
                        });
                        self.inner.release_scheduled_speculation(turn.seq_id);
                        results
                            .push((item.plan_index, Self::speculative_failure(turn, row, error)));
                    }
                }
            }
        } else {
            // Materialize ALL device-resident draft proposals in ONE single GPU sync instead of N.
            // If that batched eval fails, NEVER re-evaluate outputs from the failed Metal command
            // buffer (MLX may already have marked those arrays evaluated): preserve the original
            // error, discard all affected batch handles, restore each eligible lane's committed
            // draft-ring handles, and rebuild fresh solo proposals so healthy peers survive cleanly.
            let mut evaluated_in_batch = vec![false; proposals.len()];
            let batch_eval_err = {
                let mut eval_refs: Vec<&MxArray> = Vec::new();
                for (wi, prop) in proposals.iter().enumerate() {
                    if let Ok(prop) = prop {
                        let before = eval_refs.len();
                        collect_proposal_device_arrays(prop, &mut eval_refs);
                        evaluated_in_batch[wi] = eval_refs.len() > before;
                    }
                }
                if eval_refs.is_empty() {
                    None
                } else {
                    eval_scheduled_draft_arrays(&eval_refs, "scheduled_draft_proposals").err()
                }
            };
            if let Some(batch_err) = batch_eval_err {
                self.inner.abort_scheduled_propose_eval();
                let mut solo_retry_indices = Vec::new();
                for (wi, res) in proposals.iter_mut().enumerate() {
                    if !evaluated_in_batch[wi] {
                        continue;
                    }
                    *res = Err(Error::from_reason(batch_err.reason.clone()));
                    if eligible_work_indices.len() > 1 && eligible_work_indices.contains(&wi) {
                        solo_retry_indices.push(wi);
                    }
                }
                for wi in solo_retry_indices {
                    let item = &work[wi];
                    if running[item.turn_index]
                        .payload
                        .scheduled_speculation
                        .is_none()
                    {
                        continue;
                    }
                    let row = &plan.rows[item.plan_index];
                    proposals[wi] = self.solo_retry_proposal(
                        row.seq_id,
                        item.anchor,
                        item.cap,
                        item.turn_index,
                        running,
                        profiling,
                    );
                }
            } else {
                self.inner.finish_scheduled_propose_eval();
            }
            for (mut item, proposal) in work.into_iter().zip(proposals) {
                let turn = &mut running[item.turn_index];
                let row = &plan.rows[item.plan_index];
                // Normalize device draft IDs to host while keeping `device_draft_sparse`
                // resident on GPU for zero-bounce acceptance (`submit_sampled_rows` /
                // `submit_dense_sampled_lane`).
                match proposal.and_then(|mut proposal| {
                    proposal.materialize_draft_ids_only()?;
                    Ok(proposal)
                }) {
                    Ok(proposal)
                        if proposal
                            .draft_len()
                            .map(|len| len <= item.cap)
                            .unwrap_or(false)
                            && proposal.draft_ids.iter().all(|&token| token >= 0) =>
                    {
                        item.proposal = proposal;
                        #[cfg(any(test, feature = "test-hooks"))]
                        if let Some(override_ids) = TEST_DRAFT_OVERRIDE.with(|slot| {
                            slot.borrow_mut()
                                .as_mut()
                                .and_then(|f| f(row.seq_id, item.anchor, item.cap))
                        }) {
                            let len = override_ids.len().min(item.cap);
                            item.proposal.draft_ids = override_ids[..len].to_vec();
                            item.proposal.device_draft_sparse = None;
                            item.proposal.draft_dists.clear();
                            item.proposal.draft_sparse_dists.clear();
                            item.proposal.keep_probabilities = None;
                        }
                        // At row 0 the end tokens are the first proposals; their
                        // keep probability is 1 before the wave's budget reads it.
                        let replaced = match &item.cut {
                            Some(cut) => {
                                let len = item.proposal.draft_ids.len();
                                item.proposal.replace_prefix(cut.proposals(len))
                            }
                            None => Ok(()),
                        };
                        match replaced {
                            Ok(()) => proposed.push(item),
                            Err(error) => {
                                self.inner.release_scheduled_speculation(turn.seq_id);
                                results.push((
                                    item.plan_index,
                                    Self::speculative_failure(turn, row, error),
                                ));
                            }
                        }
                    }
                    outcome => {
                        let error = outcome.err().unwrap_or_else(|| {
                            Error::from_reason("invalid scheduled draft proposal")
                        });
                        self.inner.release_scheduled_speculation(turn.seq_id);
                        results
                            .push((item.plan_index, Self::speculative_failure(turn, row, error)));
                    }
                }
            }
        }
        let mut work = proposed;
        if let Some(t0) = draft_started {
            let elapsed = t0.elapsed();
            for item in &work {
                running[item.turn_index]
                    .payload
                    .profiler
                    .record_duration("mtp_draft", elapsed);
            }
        }
        if profiling
            && (work.len() != profile_rows.len()
                || (!zero_probe
                    && work.iter().any(|item| {
                        item.proposal
                            .draft_len()
                            .map(|len| len != item.cap)
                            .unwrap_or(true)
                    })))
        {
            profiling = false;
            if let Some(budget) = self.inner.scheduled_verification_budget() {
                budget.clear();
            }
        }
        if work.is_empty() {
            return Ok((results, 0, 0));
        }
        let choice = if profiling {
            probe.map(|shape| (shape, true)).or_else(|| {
                let confidence = work
                    .iter()
                    .map(|item| item.proposal.keep_probabilities.as_deref().unwrap_or(&[]))
                    .collect::<Vec<_>>();
                self.inner
                    .scheduled_verification_budget()
                    .and_then(|budget| budget.choose(&confidence))
            })
        } else {
            None
        };
        let fallback = choice
            .as_ref()
            .is_some_and(|(shape, calibration)| !calibration && shape.iter().all(|&n| n == 0));
        if let Some((shape, _)) = choice {
            for (item, keep) in work.iter_mut().zip(shape) {
                item.proposal.truncate(keep);
                if fallback {
                    let turn = &mut running[item.turn_index];
                    self.inner.release_scheduled_speculation(turn.seq_id);
                    turn.payload.scheduled_speculation = None;
                    turn.decode_draft_allowance = 0;
                }
            }
        }
        // Note: a failed verify wave (forward or eval) always fails every lane
        // of the wave cleanly rather than solo-retrying (MLX throws a failed GPU
        // command's error once, so retrying a failed verify step violates the
        // one-shot fault contract tested by `a_failed_wave_fails_its_sessions_*`
        // and `a_failed_sampled_rows_eval_fails_the_greedy_lane_of_the_step`).
        // Draft-stage batch errors still solo-retry above via `solo_retry_proposal`.
        let mut seen_verify_seqs = std::collections::HashSet::with_capacity(work.len());
        let mut valid_work = Vec::with_capacity(work.len());
        let mut valid_verify_rows = Vec::with_capacity(work.len());
        for item in work {
            let row = &plan.rows[item.plan_index];
            timeline::lane_mark(row.seq_id, Mark::DraftPost);
            let tokens = if item.proposal.device_draft_ids.is_some() {
                let draft_len = item.proposal.draft_len().unwrap_or(0);
                let mut placeholders = vec![0u32; draft_len + 1];
                placeholders[0] = item.anchor;
                placeholders
            } else {
                let mut host = Vec::with_capacity(item.proposal.draft_ids.len() + 1);
                host.push(item.anchor);
                host.extend(item.proposal.draft_ids.iter().map(|&token| token as u32));
                host
            };
            let verify_row = ScheduledVerifyRow {
                seq_id: row.seq_id,
                first_position: row.token_start,
                tokens,
                speculative: running[item.turn_index]
                    .payload
                    .scheduled_speculation
                    .is_some(),
            };
            let valid = if !seen_verify_seqs.insert(verify_row.seq_id) {
                Err(Error::from_reason(
                    "duplicate or empty scheduled verifier row",
                ))
            } else {
                self.inner.validate_scheduled_verify_row(&verify_row)
            };
            match valid {
                Ok(()) => {
                    valid_work.push(item);
                    valid_verify_rows.push(verify_row);
                }
                Err(error) => {
                    let turn = &mut running[item.turn_index];
                    results.push((item.plan_index, Self::speculative_failure(turn, row, error)));
                }
            }
        }
        let mut active_work = valid_work;
        let verify_rows = valid_verify_rows;
        if profiling && active_work.len() != profile_rows.len() {
            profiling = false;
            if let Some(budget) = self.inner.scheduled_verification_budget() {
                budget.clear();
            }
        }
        if active_work.is_empty() {
            return Ok((results, 0, 0));
        }
        let any_suppressed_open = active_work.iter().any(|item| {
            running[item.turn_index]
                .payload
                .reasoning_tracker
                .suppressed_open_token()
                .is_some()
        });
        let all_unpenalized_greedy = !any_suppressed_open
            && active_work.iter().all(|item| {
                let params = &running[item.turn_index].payload.params;
                crate::sampling::is_greedy_temperature(
                    params
                        .sampling_config
                        .and_then(|config| config.temperature)
                        .unwrap_or(1.0),
                ) && params.repetition_penalty == 1.0
                    && params.presence_penalty == 0.0
                    && params.frequency_penalty == 0.0
            });
        let total_rows: usize = verify_rows.iter().map(|row| row.tokens.len()).sum();
        let use_greedy_argmax = all_unpenalized_greedy
            && self.inner.supports_greedy_scheduled_verify()
            && total_rows <= 32;
        let any_device_row = active_work
            .iter()
            .any(|item| item.proposal.device_draft_ids.is_some());
        crate::array::maybe_clear_cache_for_paged_step(plan.global_step as i32);
        let verify_started = wave_prof_enabled.then(Instant::now);
        let logits = {
            let _stream_context = StreamContext::new(Stream::default(DeviceType::Gpu));
            if any_device_row || use_greedy_argmax {
                let device_draft_ids: Vec<Option<&MxArray>> = active_work
                    .iter()
                    .map(|item| item.proposal.device_draft_ids.as_ref())
                    .collect();
                self.inner.run_scheduled_verify_device(
                    &verify_rows,
                    &device_draft_ids,
                    use_greedy_argmax,
                )
            } else {
                self.inner.run_scheduled_verify(&verify_rows)
            }
        };
        if let Some(t0) = verify_started {
            let elapsed = t0.elapsed();
            for item in &active_work {
                running[item.turn_index]
                    .payload
                    .profiler
                    .record_duration("mtp_verify_dispatch", elapsed);
            }
        }
        let logits = match logits {
            Ok(logits) => logits,
            Err(error) => {
                // Always drain any in-flight GPU work (host or device verify) before
                // turn cleanup retracts tickets and returns KV pages to the allocator.
                crate::array::synchronize();
                for item in active_work {
                    let turn = &mut running[item.turn_index];
                    results.push((
                        item.plan_index,
                        Self::speculative_failure(
                            turn,
                            &plan.rows[item.plan_index],
                            Error::from_reason(error.reason.clone()),
                        ),
                    ));
                }
                return Ok((results, 0, 0));
            }
        };
        // A failed eval or read fails every row: MLX throws a failed GPU
        // command's error once, so a per-row fallback would read what it wrote.
        let mut verify_eval_elapsed = std::time::Duration::ZERO;
        let mut accept_build_elapsed = std::time::Duration::ZERO;
        let mut batched_draft_ids: Option<BatchedDraftIdsHost> = None;
        let greedy_tokens: Option<Result<Vec<i32>>> = if all_unpenalized_greedy {
            let build_t0 = wave_prof_enabled.then(Instant::now);
            let tokens_res = if use_greedy_argmax {
                if logits.dtype().ok() == Some(crate::array::DType::Int32) {
                    Ok(logits.clone())
                } else {
                    logits.astype(crate::array::DType::Int32)
                }
            } else {
                logits
                    .argmax(-1, None)
                    .and_then(|t| t.astype(crate::array::DType::Int32))
            };
            // Pack verify argmax tokens + all lanes' 1D `device_draft_ids` into
            // ONE contiguous Int32 vector so eval + D2H readback crosses the GPU
            // boundary ONCE instead of `1 + B` times.
            let packed_res = tokens_res.and_then(|tokens| {
                let mut draft_ranges: Vec<Option<(usize, usize)>> = vec![None; active_work.len()];
                let mut total_draft_elems = 0usize;
                let mut parts: Vec<MxArray> = Vec::with_capacity(1 + active_work.len());
                for (lane_idx, item) in active_work.iter().enumerate() {
                    if let Some(ref ids) = item.proposal.device_draft_ids
                        && ids.ndim().ok() == Some(1)
                        && let Ok(n) = ids.shape_at(0)
                        && n > 0
                    {
                        if parts.is_empty() {
                            parts.push(tokens.reshape(&[-1])?);
                        }
                        let ids_i32 = if ids.dtype()? == crate::array::DType::Int32 {
                            ids.clone()
                        } else {
                            ids.astype(crate::array::DType::Int32)?
                        };
                        let n_usize = n as usize;
                        draft_ranges[lane_idx] = Some((total_draft_elems, n_usize));
                        total_draft_elems += n_usize;
                        parts.push(ids_i32);
                    }
                }
                if total_draft_elems > 0 {
                    let refs: Vec<&MxArray> = parts.iter().collect();
                    let packed = MxArray::concatenate_many(refs, Some(0))?;
                    Ok((packed, Some((draft_ranges, total_draft_elems))))
                } else {
                    Ok((tokens, None))
                }
            });
            let res = match packed_res {
                Ok((readback_arr, packed_draft_meta)) => {
                    let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(1 + active_work.len());
                    eval_refs.push(&readback_arr);
                    for (lane_idx, item) in active_work.iter().enumerate() {
                        let in_packed = packed_draft_meta
                            .as_ref()
                            .is_some_and(|(ranges, _)| ranges[lane_idx].is_some());
                        if !in_packed
                            && let Some(ref ids) = item.proposal.device_draft_ids
                            && !ids.is_available()
                        {
                            eval_refs.push(ids);
                        }
                    }
                    if let Some(t0) = build_t0 {
                        accept_build_elapsed = t0.elapsed();
                    }
                    let eval_t0 = wave_prof_enabled.then(Instant::now);
                    let eval_res =
                        eval_scheduled_verify_arrays(&eval_refs, "scheduled_verify_greedy");
                    if let Some(t0) = eval_t0 {
                        verify_eval_elapsed = t0.elapsed();
                    }
                    match eval_res {
                        Ok(()) => {
                            for row in &verify_rows {
                                timeline::lane_mark(row.seq_id, Mark::VerifyWait);
                            }
                            match readback_arr.to_int32() {
                                Ok(arr) => {
                                    let slice = arr.as_ref();
                                    let expected_total = total_rows
                                        + packed_draft_meta.as_ref().map_or(0, |(_, n)| *n);
                                    if slice.len() != expected_total {
                                        Err(Error::from_reason(format!(
                                            "scheduled greedy verify token count {} != expected {expected_total}",
                                            slice.len()
                                        )))
                                    } else {
                                        if let Some((ranges, _)) = packed_draft_meta {
                                            batched_draft_ids = Some(BatchedDraftIdsHost {
                                                all_ids: slice[total_rows..].to_vec(),
                                                ranges,
                                            });
                                        }
                                        Ok(slice[..total_rows].to_vec())
                                    }
                                }
                                Err(err) => {
                                    let failed_seqs: Vec<SeqId> =
                                        verify_rows.iter().map(|r| r.seq_id).collect();
                                    self.inner
                                        .note_scheduled_verify_failed(&failed_seqs, &err.reason);
                                    Err(err)
                                }
                            }
                        }
                        Err(err) => {
                            // Drain any in-flight async verify GPU work before commit rollback.
                            crate::array::synchronize();
                            let failed_seqs: Vec<SeqId> =
                                verify_rows.iter().map(|r| r.seq_id).collect();
                            self.inner
                                .note_scheduled_verify_failed(&failed_seqs, &err.reason);
                            Err(err)
                        }
                    }
                }
                Err(err) => {
                    // Drain any in-flight async verify GPU work before commit rollback.
                    crate::array::synchronize();
                    let failed_seqs: Vec<SeqId> = verify_rows.iter().map(|r| r.seq_id).collect();
                    self.inner
                        .note_scheduled_verify_failed(&failed_seqs, &err.reason);
                    Err(err)
                }
            };
            Some(res)
        } else {
            None
        };
        let greedy_occupancy = if matches!(greedy_tokens, Some(Ok(_))) {
            active_work.len()
        } else {
            0
        };
        // Unified single-eval pass for every non-all-greedy wave: prepare every
        // lane lazily (Greedy, SampledRows, or DenseSampled), collect all roots,
        // and execute ONE GPU eval across the entire wave.
        let mut prepared: Vec<Result<PreparedAccept>> = Vec::with_capacity(active_work.len());
        let mut batched_sampled_host: Option<BatchedSampledRowsHost> = None;
        let mut batched_dense_host: Option<BatchedDenseSampledHost> = None;
        if greedy_tokens.is_none() {
            let build_t0 = wave_prof_enabled.then(Instant::now);
            let rows_route = self.inner.scheduled_sampled_rows();
            let mut batched_done = false;
            let mut batched_sampled: Option<BatchedSampledRows> = None;
            let mut batched_dense_sampled: Option<BatchedDenseSampled> = None;
            if rows_route && active_work.len() >= 2 && total_rows <= 64 {
                let first_turn = &running[active_work[0].turn_index];
                let first_params = &first_turn.payload.params;
                let first_suppressed = first_turn.payload.reasoning_tracker.suppressed_open_token();
                let sampling_key = |params: &engine::params::ChatParams| {
                    let cfg = params.sampling_config.unwrap_or_default();
                    (
                        (cfg.temperature.unwrap_or(1.0) as f32).to_bits(),
                        cfg.top_k.unwrap_or(0),
                        (cfg.top_p.unwrap_or(1.0) as f32).to_bits(),
                        (cfg.min_p.unwrap_or(0.0) as f32).to_bits(),
                    )
                };
                let first_key = sampling_key(first_params);
                let all_match = sampled_rows_take(first_params)
                    && active_work.iter().all(|item| {
                        let turn = &running[item.turn_index];
                        turn.payload.scheduled_speculation.is_some()
                            && sampled_rows_take(&turn.payload.params)
                            && sampling_key(&turn.payload.params) == first_key
                            && turn.payload.reasoning_tracker.suppressed_open_token()
                                == first_suppressed
                    });
                if all_match {
                    let shared_params = first_params.clone();
                    let proposals: Vec<&DsparkProposal> =
                        active_work.iter().map(|item| &item.proposal).collect();
                    let expected_rows: Vec<usize> =
                        verify_rows.iter().map(|row| row.tokens.len()).collect();
                    let batched_res: Result<Option<BatchedSampledRows>> = (|| {
                        let batched_logits = match first_suppressed {
                            Some(open_id) => {
                                engine::penalties::mask_suppressed_token(&logits, open_id)?
                            }
                            None => logits.clone(),
                        };
                        submit_sampled_rows_batched_group(
                            &batched_logits,
                            &proposals,
                            &expected_rows,
                            &shared_params,
                            |idx, rows, draft_len| {
                                use rand::RngExt;
                                let rng = running[active_work[idx].turn_index]
                                    .payload
                                    .scheduled_speculation
                                    .as_mut()
                                    .ok_or_else(|| {
                                        Error::from_reason("missing scheduled speculation RNG")
                                    })?;
                                let draws: Vec<f32> =
                                    (0..rows).map(|_| rng.random::<f32>()).collect();
                                let coins: Vec<f64> =
                                    (0..draft_len).map(|_| rng.random::<f64>()).collect();
                                Ok((draws, coins))
                            },
                        )
                    })();
                    match batched_res {
                        Ok(Some(batched)) => {
                            batched_sampled = Some(batched);
                            batched_done = true;
                        }
                        Ok(None) => {}
                        Err(error) => {
                            for _ in 0..active_work.len() {
                                prepared.push(Err(Error::from_reason(error.reason.clone())));
                            }
                            batched_done = true;
                        }
                    }
                }
            }
            if !batched_done && active_work.len() >= 2 {
                let first_turn = &running[active_work[0].turn_index];
                let first_params = &first_turn.payload.params;
                let first_suppressed = first_turn.payload.reasoning_tracker.suppressed_open_token();
                let sampling_key = |params: &engine::params::ChatParams| {
                    let cfg = params.sampling_config.unwrap_or_default();
                    (
                        (cfg.temperature.unwrap_or(1.0) as f32).to_bits(),
                        cfg.top_k.unwrap_or(0),
                        (cfg.top_p.unwrap_or(1.0) as f32).to_bits(),
                        (cfg.min_p.unwrap_or(0.0) as f32).to_bits(),
                    )
                };
                let dense_eligible = |params: &engine::params::ChatParams| {
                    let temp = params
                        .sampling_config
                        .and_then(|c| c.temperature)
                        .unwrap_or(1.0);
                    !crate::sampling::is_greedy_temperature(temp)
                        && params.repetition_penalty == 1.0
                        && params.presence_penalty == 0.0
                        && params.frequency_penalty == 0.0
                };
                // Preserve per-lane SampledRows (and solo-vs-batch seed parity) when
                // `rows_route` only skipped the batched SampledRows fast path because
                // `total_rows > 64` while every lane still fits per-lane SampledRows.
                let skip_for_per_lane_sampled_rows = rows_route
                    && total_rows > 64
                    && sampled_rows_take(first_params)
                    && active_work.iter().zip(&verify_rows).all(|(item, verify)| {
                        verify.tokens.len() <= 64
                            && (verify.tokens.len() <= 1
                                || item.proposal.device_draft_sparse.is_some()
                                || !item.proposal.draft_sparse_dists.is_empty())
                    });
                let first_key = sampling_key(first_params);
                let all_match = !skip_for_per_lane_sampled_rows
                    && dense_eligible(first_params)
                    && active_work.iter().zip(&verify_rows).all(|(item, verify)| {
                        let turn = &running[item.turn_index];
                        let draft_len = verify.tokens.len().saturating_sub(1);
                        let cut_touches = item.cut.as_ref().is_some_and(|c| c.touches(draft_len));
                        turn.payload.scheduled_speculation.is_some()
                            && dense_eligible(&turn.payload.params)
                            && sampling_key(&turn.payload.params) == first_key
                            && turn.payload.reasoning_tracker.suppressed_open_token()
                                == first_suppressed
                            && !cut_touches
                    });
                if all_match {
                    let shared_params = first_params.clone();
                    let proposals: Vec<&DsparkProposal> =
                        active_work.iter().map(|item| &item.proposal).collect();
                    let expected_rows: Vec<usize> =
                        verify_rows.iter().map(|row| row.tokens.len()).collect();
                    let batched_res: Result<Option<BatchedDenseSampled>> = (|| {
                        let batched_logits = match first_suppressed {
                            Some(open_id) => {
                                engine::penalties::mask_suppressed_token(&logits, open_id)?
                            }
                            None => logits.clone(),
                        };
                        submit_dense_sampled_lanes_batched(
                            &batched_logits,
                            &proposals,
                            &expected_rows,
                            &shared_params,
                            |idx, draft_len| {
                                use rand::RngExt;
                                let rng = running[active_work[idx].turn_index]
                                    .payload
                                    .scheduled_speculation
                                    .as_mut()
                                    .ok_or_else(|| {
                                        Error::from_reason("missing scheduled speculation RNG")
                                    })?;
                                let coins: Vec<f32> =
                                    (0..draft_len).map(|_| rng.random::<f32>()).collect();
                                let seeds: Vec<u64> =
                                    (0..=draft_len).map(|_| rng.random::<u64>()).collect();
                                Ok((coins, seeds))
                            },
                        )
                    })();
                    match batched_res {
                        Ok(Some(batched)) => {
                            batched_dense_sampled = Some(batched);
                            batched_done = true;
                        }
                        Ok(None) => {}
                        Err(error) => {
                            for _ in 0..active_work.len() {
                                prepared.push(Err(Error::from_reason(error.reason.clone())));
                            }
                            batched_done = true;
                        }
                    }
                }
            }
            if !batched_done {
                let mut offset = 0i64;
                for (item, verify) in active_work.iter().zip(&verify_rows) {
                    let end = offset + verify.tokens.len() as i64;
                    let turn = &mut running[item.turn_index];
                    let params = &turn.payload.params;
                    let temperature = params
                        .sampling_config
                        .and_then(|config| config.temperature)
                        .unwrap_or(1.0);
                    let rows_slice = if offset == 0 && end == total_rows as i64 {
                        Ok(logits.clone())
                    } else {
                        logits.slice_axis(0, offset, end)
                    };
                    let lane = rows_slice.and_then(|rows_slice| {
                        let rows_slice = engine::penalties::apply_suppressed_open_token(
                            rows_slice,
                            &turn.payload.reasoning_tracker,
                        )?;
                        if crate::sampling::is_greedy_temperature(temperature) {
                            let row_1bv = rows_slice.transpose(Some(&[1, 0, 2]))?;
                            submit_greedy_lane_with_prompt_len(
                                &row_1bv,
                                &item.proposal,
                                &turn.token_history,
                                turn.initial_prompt_tokens,
                                params,
                            )
                            .map(PreparedAccept::Greedy)
                        } else {
                            if rows_route
                                && let Some(rng) = turn.payload.scheduled_speculation.as_mut()
                                && let Some(rows) =
                                    submit_sampled_rows(&rows_slice, &item.proposal, params, rng)?
                            {
                                return Ok(PreparedAccept::SampledRows(rows));
                            }
                            let row_1bv = rows_slice.transpose(Some(&[1, 0, 2]))?;
                            if let Some(rng) = turn.payload.scheduled_speculation.as_mut() {
                                submit_dense_sampled_lane_with_prompt_len(
                                    &row_1bv,
                                    &item.proposal,
                                    &turn.token_history,
                                    turn.initial_prompt_tokens,
                                    params,
                                    rng,
                                    item.cut.as_ref(),
                                )
                                .map(PreparedAccept::DenseSampled)
                            } else {
                                let mut fallback_rng = rand::rng();
                                submit_dense_sampled_lane_with_prompt_len(
                                    &row_1bv,
                                    &item.proposal,
                                    &turn.token_history,
                                    turn.initial_prompt_tokens,
                                    params,
                                    &mut fallback_rng,
                                    item.cut.as_ref(),
                                )
                                .map(PreparedAccept::DenseSampled)
                            }
                        }
                    });
                    prepared.push(lane);
                    offset = end;
                }
            }
            // Pack `>= 2` lanes' 1D `device_draft_ids` into ONE contiguous Int32
            // array so eval + D2H readback does ONE `to_int32()` instead of `B`.
            let mut packed_dev_ids: Option<(MxArray, Vec<Option<(usize, usize)>>, usize)> = {
                let mut dev_ranges: Vec<Option<(usize, usize)>> = vec![None; active_work.len()];
                let mut parts: Vec<MxArray> = Vec::with_capacity(active_work.len());
                let mut total_dev_elems = 0usize;
                let mut ok_to_pack = true;
                for (lane_idx, item) in active_work.iter().enumerate() {
                    let lane_ok = batched_sampled.is_some()
                        || batched_dense_sampled.is_some()
                        || prepared.get(lane_idx).is_some_and(Result::is_ok);
                    if !lane_ok {
                        continue;
                    }
                    if let Some(ref ids) = item.proposal.device_draft_ids
                        && ids.ndim().ok() == Some(1)
                        && let Ok(n) = ids.shape_at(0)
                        && n > 0
                    {
                        match if ids.dtype().ok() == Some(crate::array::DType::Int32) {
                            Ok(ids.clone())
                        } else {
                            ids.astype(crate::array::DType::Int32)
                        } {
                            Ok(ids_i32) => {
                                let n_usize = n as usize;
                                dev_ranges[lane_idx] = Some((total_dev_elems, n_usize));
                                total_dev_elems += n_usize;
                                parts.push(ids_i32);
                            }
                            Err(_) => {
                                ok_to_pack = false;
                                break;
                            }
                        }
                    }
                }
                if ok_to_pack && parts.len() >= 2 {
                    let refs: Vec<&MxArray> = parts.iter().collect();
                    MxArray::concatenate_many(refs, Some(0))
                        .ok()
                        .map(|arr| (arr, dev_ranges, total_dev_elems))
                } else {
                    None
                }
            };
            let mut eval_refs: Vec<&MxArray> = Vec::new();
            let mut has_sampled_rows = false;
            if let Some(ref batched) = batched_sampled {
                has_sampled_rows = true;
                eval_refs.push(batched.records());
            } else if let Some(ref batched) = batched_dense_sampled {
                eval_refs.push(batched.results());
            } else {
                for prep in prepared.iter().flatten() {
                    match prep {
                        PreparedAccept::Greedy(lane) => lane.push_eval_arrays(&mut eval_refs),
                        PreparedAccept::SampledRows(rows) => {
                            has_sampled_rows = true;
                            eval_refs.push(rows.records());
                        }
                        PreparedAccept::DenseSampled(lane) => lane.push_eval_arrays(&mut eval_refs),
                    }
                }
            }
            if let Some((ref packed_arr, ref dev_ranges, _)) = packed_dev_ids {
                eval_refs.push(packed_arr);
                for (lane_idx, item) in active_work.iter().enumerate() {
                    let lane_ok = batched_sampled.is_some()
                        || batched_dense_sampled.is_some()
                        || prepared.get(lane_idx).is_some_and(Result::is_ok);
                    if lane_ok
                        && dev_ranges[lane_idx].is_none()
                        && let Some(ref ids) = item.proposal.device_draft_ids
                        && !ids.is_available()
                    {
                        eval_refs.push(ids);
                    }
                }
            } else {
                for (lane_idx, item) in active_work.iter().enumerate() {
                    let lane_ok = batched_sampled.is_some()
                        || batched_dense_sampled.is_some()
                        || prepared.get(lane_idx).is_some_and(Result::is_ok);
                    if lane_ok
                        && let Some(ref ids) = item.proposal.device_draft_ids
                        && !ids.is_available()
                    {
                        eval_refs.push(ids);
                    }
                }
            }
            let eval_context = if has_sampled_rows {
                "scheduled_verify_sampled_rows"
            } else {
                "scheduled_verify_accept"
            };
            // A failed eval fails every lane of the step, as above.
            // If every lane errored during graph build before submitting any
            // eval root (or if eval failed), drain any in-flight async verify
            // GPU work before commit rolls back KV blocks.
            if let Some(t0) = build_t0 {
                accept_build_elapsed = t0.elapsed();
            }
            let eval_t0 = wave_prof_enabled.then(Instant::now);
            let eval_ok = if eval_refs.is_empty() {
                crate::array::synchronize();
                let failed_seqs: Vec<SeqId> = verify_rows.iter().map(|r| r.seq_id).collect();
                self.inner.note_scheduled_verify_failed(
                    &failed_seqs,
                    "scheduled verify accept graph build failed before eval",
                );
                false
            } else if let Err(error) = eval_scheduled_verify_arrays(&eval_refs, eval_context) {
                crate::array::synchronize();
                let failed_seqs: Vec<SeqId> = verify_rows.iter().map(|r| r.seq_id).collect();
                self.inner
                    .note_scheduled_verify_failed(&failed_seqs, &error.reason);
                if batched_sampled.take().is_some() || batched_dense_sampled.take().is_some() {
                    for _ in 0..active_work.len() {
                        prepared.push(Err(Error::from_reason(error.reason.clone())));
                    }
                } else {
                    for slot in &mut prepared {
                        *slot = Err(Error::from_reason(error.reason.clone()));
                    }
                }
                false
            } else {
                true
            };
            if let Some(t0) = eval_t0 {
                verify_eval_elapsed = t0.elapsed();
            }
            for verify in &verify_rows {
                timeline::lane_mark(verify.seq_id, Mark::VerifyWait);
            }
            if eval_ok {
                let readback_t0 = wave_prof_enabled.then(Instant::now);
                if let Some(batched) = batched_sampled.take() {
                    match batched.read_host() {
                        Ok(host) => batched_sampled_host = Some(host),
                        Err(error) => {
                            let failed_seqs: Vec<SeqId> =
                                verify_rows.iter().map(|r| r.seq_id).collect();
                            self.inner
                                .note_scheduled_verify_failed(&failed_seqs, &error.reason);
                            for _ in 0..active_work.len() {
                                prepared.push(Err(Error::from_reason(error.reason.clone())));
                            }
                        }
                    }
                } else if let Some(batched) = batched_dense_sampled.take() {
                    match batched.read_host() {
                        Ok(host) => batched_dense_host = Some(host),
                        Err(error) => {
                            let failed_seqs: Vec<SeqId> =
                                verify_rows.iter().map(|r| r.seq_id).collect();
                            self.inner
                                .note_scheduled_verify_failed(&failed_seqs, &error.reason);
                            for _ in 0..active_work.len() {
                                prepared.push(Err(Error::from_reason(error.reason.clone())));
                            }
                        }
                    }
                }
                if let Some((arr, ranges, expected_len)) = packed_dev_ids.take()
                    && let Ok(host_ids) = arr.to_int32()
                    && host_ids.as_ref().len() == expected_len
                {
                    batched_draft_ids = Some(BatchedDraftIdsHost {
                        all_ids: host_ids.as_ref().to_vec(),
                        ranges,
                    });
                }
                if let Some(t0) = readback_t0 {
                    accept_build_elapsed = accept_build_elapsed.saturating_add(t0.elapsed());
                }
            }
        }
        if wave_prof_enabled {
            for item in &active_work {
                running[item.turn_index]
                    .payload
                    .profiler
                    .record_duration("mtp_wave_eval", verify_eval_elapsed);
            }
        }
        let accept_started = wave_prof_enabled.then(Instant::now);
        let mut decisions = Vec::with_capacity(active_work.len());
        let mut commits = Vec::with_capacity(active_work.len());
        let mut offset = 0i64;
        let mut prepared_iter = prepared.into_iter();
        for (lane_idx, (item, verify)) in active_work.iter_mut().zip(&verify_rows).enumerate() {
            let turn = &mut running[item.turn_index];
            let end = offset + verify.tokens.len() as i64;
            let was_device_row = item.proposal.device_draft_ids.is_some();
            let focus = timeline::focus_lane(verify.seq_id);
            let accepted = if let Some(tokens) = greedy_tokens.as_ref() {
                tokens
                    .as_ref()
                    .map_err(|error| Error::from_reason(error.reason.clone()))
                    .and_then(|tokens| {
                        materialize_lane_draft_ids(
                            &mut item.proposal,
                            batched_draft_ids.as_ref(),
                            lane_idx,
                        )?;
                        if item.proposal.draft_ids.len() + 1 != verify.tokens.len() {
                            return Err(Error::from_reason(
                                "device draft proposal width mismatch after verify",
                            ));
                        }
                        let mut target = tokens[offset as usize..end as usize].to_vec();
                        if let Some(forced) = item
                            .cut
                            .as_ref()
                            .map(|c| c.targets(&item.proposal.draft_ids))
                        {
                            for (row, token) in target.iter_mut().enumerate() {
                                if let Some(end_tok) = forced.at(row) {
                                    *token = end_tok as i32;
                                }
                            }
                        }
                        let mut count = 0;
                        while count < item.proposal.draft_ids.len()
                            && target[count] == item.proposal.draft_ids[count]
                        {
                            count += 1;
                        }
                        Ok((count, target[count] as u32))
                    })
            } else if let Some(ref batched_host) = batched_sampled_host {
                materialize_lane_draft_ids(&mut item.proposal, batched_draft_ids.as_ref(), lane_idx)
                    .and_then(|()| {
                        if item.proposal.draft_ids.len() + 1 != verify.tokens.len() {
                            return Err(Error::from_reason(
                                "device draft proposal width mismatch after verify",
                            ));
                        }
                        batched_host.accept_lane(lane_idx, &mut item.proposal, item.cut.as_ref())
                    })
            } else if let Some(ref batched_host) = batched_dense_host {
                materialize_lane_draft_ids(&mut item.proposal, batched_draft_ids.as_ref(), lane_idx)
                    .and_then(|()| {
                        if item.proposal.draft_ids.len() + 1 != verify.tokens.len() {
                            return Err(Error::from_reason(
                                "device draft proposal width mismatch after verify",
                            ));
                        }
                        batched_host.accept_lane(lane_idx, &mut item.proposal)
                    })
            } else {
                prepared_iter
                    .next()
                    .unwrap_or_else(|| {
                        Err(Error::from_reason("prepared lane missing for work item"))
                    })
                    .and_then(|prep| {
                        materialize_lane_draft_ids(
                            &mut item.proposal,
                            batched_draft_ids.as_ref(),
                            lane_idx,
                        )?;
                        if item.proposal.draft_ids.len() + 1 != verify.tokens.len() {
                            return Err(Error::from_reason(
                                "device draft proposal width mismatch after verify",
                            ));
                        }
                        match prep {
                            PreparedAccept::Greedy(lane) => {
                                lane.accept(&mut item.proposal, item.cut.as_ref())
                            }
                            PreparedAccept::SampledRows(rows) => {
                                rows.accept(&mut item.proposal, item.cut.as_ref())
                            }
                            PreparedAccept::DenseSampled(lane) => lane.accept(&mut item.proposal),
                        }
                    })
            };
            drop(focus);
            timeline::lane_mark(verify.seq_id, Mark::Accept);
            offset = end;
            let decision = accepted.map(|(count, boundary)| {
                let mut tokens = item.proposal.draft_ids[..count]
                    .iter()
                    .map(|&token| token as u32)
                    .collect::<Vec<_>>();
                tokens.push(boundary);
                let budget_limit = turn
                    .payload
                    .reasoning_tracker
                    .speculative_wave_limit(&tokens);
                let effective_count = if budget_limit < tokens.len() {
                    tokens.truncate(budget_limit);
                    budget_limit.saturating_sub(1)
                } else {
                    count
                };
                let cancelled = turn.cancelled.as_ref();
                let observer = &mut turn.payload.turn_token_observer;
                let clamp = clamp_dspark_cycle(
                    &turn.payload.generated_tokens,
                    &tokens,
                    effective_count,
                    &turn.payload.params,
                    turn.payload.params.max_new_tokens.max(0) as usize,
                    turn.payload.eos_id,
                    || cancelled.is_some_and(|flag| flag.load(Ordering::Relaxed)),
                    |token| {
                        observer
                            .as_mut()
                            .is_some_and(|observer| observer.observe_token_id(token))
                    },
                );
                tokens.truncate(clamp.emit_count);
                timeline::lane_counts(
                    verify.seq_id,
                    item.proposal.draft_ids.len(),
                    effective_count,
                    clamp.emit_count,
                );
                timeline::lane_mark(verify.seq_id, Mark::StopClamp);
                (tokens, clamp, effective_count)
            });
            let decision = if was_device_row {
                decision.and_then(|dec| {
                    let mut real_tokens = Vec::with_capacity(item.proposal.draft_ids.len() + 1);
                    real_tokens.push(item.anchor);
                    real_tokens.extend(item.proposal.draft_ids.iter().map(|&tok| tok as u32));
                    self.inner
                        .patch_scheduled_verify_tokens(verify.seq_id, &real_tokens)?;
                    Ok(dec)
                })
            } else {
                decision
            };
            commits.push(ScheduledVerifyCommit {
                seq_id: verify.seq_id,
                keep: decision.as_ref().map_or(0, |(_, clamp, _)| clamp.keep),
            });
            decisions.push(decision);
        }
        if let Some(t0) = accept_started {
            let elapsed = accept_build_elapsed.saturating_add(t0.elapsed());
            for item in &active_work {
                running[item.turn_index]
                    .payload
                    .profiler
                    .record_duration("mtp_accept", elapsed);
            }
        }
        // This closes every ticket, including failed acceptance owners with
        // keep=0. Publication and owner reuse happen only after all commits.
        // The zero probe must retain its draft context for later calibration.
        // Permanent AR drops that maintenance. Use the completed target and
        // acceptance cost as a conservative AR lower bound, excluding commit
        // as well as calibration-only draft append/materialization. This can
        // prefer AR too early, but cannot credit speculation for an inflated
        // AR baseline.
        let zero_probe_ns = if profiling && zero_probe {
            wave_started.map_or(0, |t| {
                t.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
            })
        } else {
            0
        };
        let commit_started = wave_prof_enabled.then(Instant::now);
        let committed = self.inner.commit_scheduled_verify(&commits);
        if let Some(t0) = commit_started {
            let elapsed = t0.elapsed();
            for item in &active_work {
                running[item.turn_index]
                    .payload
                    .profiler
                    .record_duration("mtp_commit", elapsed);
            }
        }
        let mut committed = match committed {
            Ok(results) if results.len() == active_work.len() => results,
            outcome => {
                let reason = outcome.err().map_or_else(
                    || "scheduled commit result width mismatch".into(),
                    |error| error.reason,
                );
                active_work
                    .iter()
                    .map(|_| Err(Error::from_reason(reason.clone())))
                    .collect()
            }
        };
        let all_draft_owners_intact = active_work.iter().all(|item| {
            let turn = &running[item.turn_index];
            turn.payload.scheduled_speculation.is_none()
                || self.inner.has_scheduled_draft_owner(turn.seq_id)
        });
        if profiling
            && !fallback
            && committed.iter().all(Result::is_ok)
            && decisions.iter().all(Result::is_ok)
        {
            if all_draft_owners_intact {
                match self.inner.complete_scheduled_draft_state(&seq_ids) {
                    Ok(()) => {
                        let shape = verify_rows
                            .iter()
                            .map(|row| row.tokens.len() - 1)
                            .collect::<Vec<_>>();
                        if let Some(budget) = self.inner.scheduled_verification_budget() {
                            budget.record(
                                &shape,
                                if zero_probe {
                                    zero_probe_ns
                                } else {
                                    wave_started.map_or(0, |t| {
                                        t.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
                                    })
                                },
                            );
                        }
                    }
                    Err(error) => {
                        for result in &mut committed {
                            *result = Err(Error::from_reason(error.reason.clone()));
                        }
                        if let Some(budget) = self.inner.scheduled_verification_budget() {
                            budget.clear();
                        }
                    }
                }
            } else if let Some(budget) = self.inner.scheduled_verification_budget() {
                budget.clear();
            }
        }
        let occupancy = active_work.len();
        for (((item, verify), decision), commit) in active_work
            .into_iter()
            .zip(verify_rows)
            .zip(decisions)
            .zip(committed)
        {
            let turn = &mut running[item.turn_index];
            let planned = &plan.rows[item.plan_index];
            let (tokens, clamp, accepted_count) =
                match decision.and_then(|decision| commit.map(|()| decision)) {
                    Ok(decision) => decision,
                    Err(error) => {
                        self.inner.release_scheduled_speculation(turn.seq_id);
                        results.push((
                            item.plan_index,
                            Self::speculative_failure(turn, planned, error),
                        ));
                        continue;
                    }
                };
            self.downgrade_missing_draft_owner(turn);
            let drafted = item.proposal.draft_ids.len();
            let replaced = item.cut.as_ref().map_or(0, |c| c.replaced(drafted));
            if drafted > replaced {
                turn.payload
                    .profiler
                    .record_mtp_cycle(drafted - replaced, accepted_count.saturating_sub(replaced));
            }
            timeline::lane_mark(turn.seq_id, Mark::PostCommit);
            for (index, &token) in tokens.iter().enumerate() {
                turn.payload.generated_tokens.push(token);
                turn.payload.profiler.step();
                let reasoning = turn.payload.reasoning_tracker.observe_token(token);
                turn.payload.last_is_reasoning = reasoning;
                turn.payload.profiler.mark_first_token();
                let cancel_token =
                    clamp.stop == Some(CycleStop::Cancelled) && index + 1 == tokens.len();
                let eos =
                    token == turn.payload.eos_id || turn.payload.extra_eos_ids.contains(&token);
                if !cancel_token
                    && !(eos && !B::STREAM_EOS_TOKEN)
                    && turn.payload.response.sink().is_some()
                {
                    Self::stream_token(turn, token, reasoning);
                }
            }
            if !tokens.is_empty() {
                turn.payload.clock.token_event();
            }
            timeline::lane_mark(turn.seq_id, Mark::Emit);
            let finished = clamp.stop.is_some()
                || turn.payload.generated_tokens.len()
                    >= turn.payload.params.max_new_tokens.max(0) as usize;
            if let Some(stop) = clamp.stop {
                turn.payload.finish_reason = match stop {
                    CycleStop::Length => "length",
                    CycleStop::Stop => "stop",
                    CycleStop::Cancelled => "cancelled",
                    CycleStop::Repetition(reason) => reason,
                }
                .into();
            }
            if finished {
                turn.payload.profiler.snapshot_memory_after();
                turn.payload.profiler.report();
                timeline::end_lane(turn.seq_id);
            }
            results.push((
                item.plan_index,
                RowStepResult {
                    seq_id: turn.seq_id,
                    num_computed_tokens: clamp.keep as u32,
                    generated_token: None,
                    speculative: Some(SpeculativeRowResult {
                        verified_tokens: verify.tokens.len() as u32,
                        generated_tokens: tokens,
                        tree_verified: false,
                    }),
                    finished,
                    allocation_blocked: false,
                    prefill_micros: 0,
                    prefill_in_flight: false,
                },
            ));
        }
        Ok((results, occupancy, greedy_occupancy))
    }
}

/// Bytes the off-pool state of `own` (at its `queries` rows) and of
/// `others`, the idle owners' parked rows, and the bookings not yet in the
/// pool lack of what the pool may still hand out after the step's target
/// rows: free, reclaimable, marked and not yet grown up to its max; 0 when
/// it fits. State lives outside the pool, so target growth never takes it
/// out of those bytes and the pool never grows for it (Splash grows only
/// for KV pages, `KvPool::acquirePages`).
fn draft_shortfall<B: HybridSchedulerBackend>(
    inner: &B,
    own: &Turn<B>,
    others: &[&Turn<B>],
    queries: u32,
) -> Result<u64> {
    if !inner.scheduler_books_on_demand()
        || !own.recurrent_state_reservation_active
        || own.payload.scheduled_speculation.is_none()
    {
        return Ok(0);
    }
    let Some(snapshot) = inner.scheduler_cache_snapshot()? else {
        return Ok(0);
    };
    let need = std::iter::once((own, true))
        .chain(others.iter().map(|turn| (*turn, false)))
        .fold(0u64, |sum, (turn, is_own)| {
            let tokens = if is_own {
                turn.num_tokens.saturating_add(queries)
            } else {
                turn.num_tokens.saturating_add(turn.decode_draft_allowance)
            };
            sum.saturating_add(step_state_bytes(
                inner,
                turn,
                tokens,
                snapshot.bytes_per_block,
            ))
        });
    let owned = std::iter::once(own)
        .chain(others.iter().copied())
        .filter(|turn| {
            turn.recurrent_state_reservation_active && inner.has_scheduled_recurrent(turn.seq_id)
        })
        .count() as u64;
    let need = need.saturating_add(
        inner
            .scheduled_recurrent_bytes()
            .saturating_sub(inner.recurrent_state_bytes().saturating_mul(owned)),
    );
    let ungrown = snapshot
        .max_total_blocks
        .saturating_sub(snapshot.blocks.total_blocks);
    // The snapshot leaves marked chains out of what `allocate` may take;
    // the draft fit is a byte estimate, not a reservation, so it counts
    // them as before.
    let marked = inner
        .paged_adapter()
        .map_or(0, PagedKVCacheAdapter::marked_blocks);
    let available = u64::from(snapshot.blocks.free_blocks)
        .saturating_add(u64::from(snapshot.blocks.reclaimable_blocks))
        .saturating_add(u64::from(marked))
        .saturating_add(u64::from(ungrown))
        .saturating_mul(snapshot.bytes_per_block);
    Ok(need.saturating_sub(available))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn thinking_budget_wave_limit_for_test(
    tracker: &engine::penalties::ReasoningTracker,
    setup: engine::backend::ThinkingSetup,
    close: &engine::backend::ThinkEndResolution,
    tokens: &[u32],
) -> usize {
    engine::dspark_turn::thinking_budget_wave_limit(tracker, setup, close, tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_lane_tree_gate_keeps_solo_unchanged_and_honors_a_wide_cap() {
        for cap in [4usize, 8] {
            assert!(!multi_lane_tree_lane_allowed(1, cap));
            assert!(multi_lane_tree_lane_allowed(2, cap));
            assert!(multi_lane_tree_lane_allowed(4, cap));
        }
        assert!(!multi_lane_tree_lane_allowed(5, 4));
        assert!(!multi_lane_tree_lane_allowed(6, 4));
        for lanes in 5..=8 {
            assert!(multi_lane_tree_lane_allowed(lanes, 8));
        }
        assert!(!multi_lane_tree_lane_allowed(9, 8));
    }
}
