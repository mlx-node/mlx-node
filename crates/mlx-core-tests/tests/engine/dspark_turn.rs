mod tests {
    //! `run_dspark_turn` tests over a scripted [`MockDsparkStepper`] — NO
    //! model, NO Metal-heavy ops (tiny vocab-16 arrays only). Mirrors the
    //! `mtp_turn` mock-test approach: a per-cycle script drives
    //! propose/verify deterministically and an ordered call ledger records
    //! every stepper call so the tests assert the REAL sequencing
    //! (propose → verify → commit(keep, total) → eval_boundary), the
    //! emitted token stream, the finish-reason strings, `last_in_cache`,
    //! and the profiler's acceptance stats.

    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use napi::bindgen_prelude::*;

    use mlx_core::array::MxArray;
    use mlx_core::decode_profiler::DecodeProfiler;
    use mlx_core::engine::backend::{
        ChatBackend, ChunkSink, DefaultStreamEmitter, DsparkBackend, DsparkProposal, DsparkStepper,
        DsparkVerifyOutput, FinalizeArgs, ResetScope, SaveStateArgs, TurnSetup, TurnTokenObserver,
    };
    use mlx_core::engine::decode::StreamingCtx;
    use mlx_core::engine::params::ChatParams;
    use mlx_core::engine::penalties::{ReasoningClose, ReasoningOutcome, ReasoningTracker};
    use mlx_core::engine::types::{ChatResult, ChatStreamChunk};
    use mlx_core::sampling::SamplingConfig;
    use mlx_core::stream::Stream;
    use mlx_core::tokenizer::Qwen3Tokenizer;

    use mlx_core::engine::dspark_turn::{
        DSPARK_BREAK_EVEN_SPEC_CYCLES, DsparkBreakEvenChoice, DsparkBreakEvenPolicy,
        DsparkMeasurementCycle, DsparkTurnArgs, accept_dspark_proposal,
        penalized_greedy_accept_for_test, run_dspark_turn, submit_dense_sampled_lane,
        submit_greedy_lane,
    };
    use mlx_core::engine::penalties::apply_all_penalties;

    #[test]
    fn break_even_policy_falls_back_when_speculation_loses() {
        let mut policy = DsparkBreakEvenPolicy::new(true);
        assert_eq!(policy.plan_cycle(7), (0, DsparkMeasurementCycle::ArProbe));
        assert!(
            policy
                .record_cycle(DsparkMeasurementCycle::ArProbe, 10_000_000, 1)
                .is_none()
        );

        for cycle in 0..DSPARK_BREAK_EVEN_SPEC_CYCLES {
            assert_eq!(policy.plan_cycle(7), (7, DsparkMeasurementCycle::SpecProbe));
            let decision = policy.record_cycle(DsparkMeasurementCycle::SpecProbe, 100_000_000, 2);
            if cycle + 1 < DSPARK_BREAK_EVEN_SPEC_CYCLES {
                assert!(decision.is_none());
            } else {
                let decision = decision.expect("final calibration cycle must decide");
                assert_eq!(decision.choice, DsparkBreakEvenChoice::FallBackToAr);
                assert!(decision.spec_tokens_per_second < decision.ar_tokens_per_second);
            }
        }
        assert_eq!(
            policy.plan_cycle(7),
            (0, DsparkMeasurementCycle::None),
            "a losing draft must stay in target-only mode"
        );
    }

    #[test]
    fn break_even_policy_keeps_profitable_speculation() {
        let mut policy = DsparkBreakEvenPolicy::new(true);
        assert!(
            policy
                .record_cycle(DsparkMeasurementCycle::ArProbe, 10_000_000, 1)
                .is_none()
        );
        let mut decision = None;
        for _ in 0..DSPARK_BREAK_EVEN_SPEC_CYCLES {
            decision = policy.record_cycle(DsparkMeasurementCycle::SpecProbe, 10_000_000, 2);
        }
        let decision = decision.expect("calibration must decide after two speculative cycles");
        assert_eq!(decision.choice, DsparkBreakEvenChoice::KeepSpeculation);
        assert!(decision.spec_tokens_per_second > decision.ar_tokens_per_second);
        assert_eq!(
            policy.plan_cycle(7),
            (7, DsparkMeasurementCycle::None),
            "a winning draft must retain the caller's normal cap"
        );
    }

    #[test]
    fn break_even_policy_disabled_and_tail_cycles_are_inert() {
        let mut disabled = DsparkBreakEvenPolicy::new(false);
        assert_eq!(disabled.plan_cycle(7), (7, DsparkMeasurementCycle::None));
        assert!(
            disabled
                .record_cycle(DsparkMeasurementCycle::None, 1, 1)
                .is_none()
        );

        let enabled = DsparkBreakEvenPolicy::new(true);
        assert_eq!(
            enabled.plan_cycle(0),
            (0, DsparkMeasurementCycle::None),
            "a natural one-token tail must not consume the AR calibration probe"
        );
    }

    /// One recorded `DsparkStepper` call, tagged with the payload the loop
    /// handed it so tests assert the exact per-cycle sequencing.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Call {
        Reserve {
            rows: usize,
            granted: bool,
        },
        Propose {
            anchor: u32,
            max_len: usize,
        },
        VerifyArProbe {
            anchor: u32,
        },
        Verify {
            ids: Vec<u32>,
        },
        /// Device-resident verify — the engine hands the stepper the
        /// `[1+L]` concat itself, so the ledger keeps only the width.
        VerifyDevice {
            len: usize,
        },
        CommitArProbe,
        Commit {
            keep: usize,
            total: usize,
        },
        EnterArFallback,
        EvalBoundary {
            token: i32,
        },
        ObserveDeviceVerification {
            rows: usize,
            raw_matches: usize,
            milliseconds_bits: u64,
            synchronize_calls: u32,
            committed_state_available: bool,
        },
    }

    /// Canned per-cycle script.
    ///
    /// `draft_ids` is what `propose` returns (a script MAY exceed the
    /// requested `max_len` to exercise the engine's over-return error).
    /// `draft_dists[i]` is the full `[vocab]` f32 proposal row `q_i`
    /// (empty on greedy scripts). Verify logits come from `verify_rows`
    /// when set (explicit full rows, for penalty-sensitive tests);
    /// otherwise each row is a one-hot spike at `verify_argmax[j]`
    /// (`j` in `0..=L`; missing entries fall back to 0).
    #[derive(Clone)]
    struct CycleScript {
        draft_ids: Vec<i32>,
        draft_dists: Vec<Vec<f32>>,
        verify_argmax: Vec<i32>,
        verify_rows: Option<Vec<Vec<f32>>>,
    }

    impl CycleScript {
        fn greedy(draft_ids: Vec<i32>, verify_argmax: Vec<i32>) -> Self {
            Self {
                draft_ids,
                draft_dists: Vec::new(),
                verify_argmax,
                verify_rows: None,
            }
        }

        fn with_rows(draft_ids: Vec<i32>, verify_rows: Vec<Vec<f32>>) -> Self {
            Self {
                draft_ids,
                draft_dists: Vec::new(),
                verify_argmax: Vec::new(),
                verify_rows: Some(verify_rows),
            }
        }
    }

    /// Full-vocab one-hot f32 row (mass 1.0 at `id`).
    fn one_hot(vocab: i64, id: i32) -> Vec<f32> {
        let mut row = vec![0.0f32; vocab as usize];
        row[id as usize] = 1.0;
        row
    }

    /// `[vocab]` logits row whose argmax is `argmax_id`: spike 10.0 there,
    /// `fill` elsewhere. `fill == 0.0` for greedy scripts (only the argmax
    /// matters); `-1e30` for sampled scripts so `softmax` is EXACTLY one-hot
    /// (f32 `exp(-1e30) == 0.0` underflow) and every accept/residual/bonus
    /// draw is deterministic BY CONSTRUCTION (the mtp_turn dense-test trick).
    fn logits_row(vocab: i64, argmax_id: i32, fill: f32) -> Vec<f32> {
        let mut row = vec![fill; vocab as usize];
        if (0..vocab as i32).contains(&argmax_id) {
            row[argmax_id as usize] = 10.0;
        }
        row
    }

    /// Scripted [`DsparkStepper`] double. Records every call into the
    /// shared ordered ledger and fabricates verify logits from the current
    /// cycle's `verify_argmax`. The cycle cursor advances on `commit` (the
    /// one call every cycle makes exactly once).
    struct MockDsparkStepper {
        vocab: i64,
        cycles: Vec<CycleScript>,
        neg_fill: f32,
        cursor: Cell<usize>,
        verify_count: Cell<usize>,
        /// Flip this flag DURING the Nth (0-based) verify — models a cancel
        /// arriving mid-cycle, between the loop-top check and the clamp.
        cancel_on_verify: Option<(usize, Arc<AtomicBool>)>,
        adaptive_ar_fallback: bool,
        ar_fallback: bool,
        propose_delay: Option<Duration>,
        /// Synthetic target graph construction/dispatch inside the dedicated
        /// probe. Calibration must include this delay.
        ar_probe_target_build_delay: Option<Duration>,
        /// 0-based cycle from which `reserve_cycle_lookahead` reports pool
        /// exhaustion — the paged steppers' `Ok(false)`.
        reserve_exhausted_from: Option<usize>,
        reserve_calls: Cell<usize>,
        /// Emit `device_draft_ids` instead of host ids — exercises the
        /// engine's `verify_device` dispatch and post-eval materialization.
        /// A sampled position script also gets the device-drawn rows.
        emit_device_proposals: bool,
        sampled_rows: bool,
        device_budget_enabled: bool,
        verify_row_budget: Option<MxArray>,
        pending_committed_state: RefCell<Option<MxArray>>,
        ledger: Rc<RefCell<Vec<Call>>>,
        /// When set, targets and drafts are read from the output index each
        /// row predicts; `committed` is the anchor's index.
        positions: Option<Positions>,
        committed: Cell<usize>,
        last_verify: RefCell<Vec<u32>>,
        spans: Rc<RefCell<Vec<Span>>>,
    }

    /// The draft at a listed output index.
    const MISS: i32 = 30;

    /// The target at output index `n` is `targets[n]`; the draft for `n` is
    /// the same except at `misses`.
    #[derive(Clone)]
    struct Positions {
        targets: Vec<i32>,
        misses: Vec<usize>,
    }

    impl Positions {
        fn target(&self, n: usize) -> i32 {
            self.targets.get(n).copied().unwrap_or(0)
        }

        fn draft(&self, n: usize) -> i32 {
            if self.misses.contains(&n) {
                MISS
            } else {
                self.target(n)
            }
        }
    }

    /// One verify: the output index its row 0 predicts, its drafts, and the
    /// tokens its commit kept.
    #[derive(Clone, Copy, Debug)]
    struct Span {
        start: usize,
        drafts: usize,
        kept: usize,
    }

    impl MockDsparkStepper {
        fn script(&self) -> CycleScript {
            self.cycles
                .get(self.cursor.get())
                .cloned()
                .unwrap_or_else(|| CycleScript::greedy(Vec::new(), Vec::new()))
        }

        fn scripted_verify_output(&self, rows: usize) -> Result<DsparkVerifyOutput> {
            let script = self.script();
            let mut flat: Vec<f32> = Vec::with_capacity(rows * self.vocab as usize);
            if let Some(positions) = &self.positions {
                let start = self.committed.get() + 1;
                self.spans.borrow_mut().push(Span {
                    start,
                    drafts: rows - 1,
                    kept: 0,
                });
                for j in 0..rows {
                    flat.extend(logits_row(
                        self.vocab,
                        positions.target(start + j),
                        self.neg_fill,
                    ));
                }
                let logits = MxArray::from_float32(&flat, &[1, rows as i64, self.vocab])?;
                return Ok(DsparkVerifyOutput { logits });
            }
            for j in 0..rows {
                match script.verify_rows.as_ref().and_then(|r| r.get(j)) {
                    Some(row) => flat.extend_from_slice(row),
                    None => {
                        let argmax_id = script.verify_argmax.get(j).copied().unwrap_or(0);
                        flat.extend(logits_row(self.vocab, argmax_id, self.neg_fill));
                    }
                }
            }
            let logits = MxArray::from_float32(&flat, &[1, rows as i64, self.vocab])?;
            let n = self.verify_count.get();
            self.verify_count.set(n + 1);
            if let Some((at, flag)) = self.cancel_on_verify.as_ref()
                && *at == n
            {
                flag.store(true, Ordering::Relaxed);
            }
            Ok(DsparkVerifyOutput { logits })
        }
    }

    impl DsparkStepper for MockDsparkStepper {
        fn supports_adaptive_ar_fallback(&self) -> bool {
            self.adaptive_ar_fallback
        }

        fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
            let call = self.reserve_calls.get();
            self.reserve_calls.set(call + 1);
            let granted = self
                .reserve_exhausted_from
                .is_none_or(|exhausted_from| call < exhausted_from);
            self.ledger
                .borrow_mut()
                .push(Call::Reserve { rows, granted });
            Ok(granted)
        }

        fn enter_ar_fallback(&mut self) -> Result<()> {
            if !self.adaptive_ar_fallback {
                return Err(Error::from_reason("mock fallback is disabled"));
            }
            self.ar_fallback = true;
            self.ledger.borrow_mut().push(Call::EnterArFallback);
            Ok(())
        }

        fn verify_ar_probe(&mut self, anchor_id: u32) -> Result<DsparkVerifyOutput> {
            if let Some(delay) = self.ar_probe_target_build_delay {
                std::thread::sleep(delay);
            }
            self.ledger
                .borrow_mut()
                .push(Call::VerifyArProbe { anchor: anchor_id });
            self.scripted_verify_output(1)
        }

        fn commit_ar_probe(&mut self) -> Result<()> {
            self.ledger.borrow_mut().push(Call::CommitArProbe);
            self.committed.set(self.committed.get() + 1);
            self.cursor.set(self.cursor.get() + 1);
            Ok(())
        }

        fn propose(
            &mut self,
            anchor_id: u32,
            max_len: usize,
            params: &ChatParams,
            _rng: &mut dyn rand::Rng,
        ) -> Result<DsparkProposal> {
            if self.ar_fallback {
                return Err(Error::from_reason("mock propose after AR fallback"));
            }
            if let Some(delay) = self.propose_delay {
                std::thread::sleep(delay);
            }
            self.ledger.borrow_mut().push(Call::Propose {
                anchor: anchor_id,
                max_len,
            });
            if let Some(positions) = &self.positions {
                let draft_ids = (0..max_len)
                    .map(|i| positions.draft(self.committed.get() + 1 + i))
                    .collect::<Vec<_>>();
                let greedy = mlx_core::sampling::is_greedy_temperature(
                    params
                        .sampling_config
                        .and_then(|c| c.temperature)
                        .unwrap_or(1.0),
                );
                if self.emit_device_proposals {
                    let len = draft_ids.len() as i64;
                    let device_draft_sparse = if greedy {
                        None
                    } else {
                        let ids = draft_ids
                            .iter()
                            .flat_map(|&id| [id, (id + 1) % self.vocab as i32])
                            .collect::<Vec<_>>();
                        let probs = draft_ids
                            .iter()
                            .flat_map(|_| [1.0f32, 0.0])
                            .collect::<Vec<_>>();
                        Some(mlx_core::engine::backend::DeviceSparseRows {
                            ids: MxArray::from_int32(&ids, &[len, 2])?,
                            probs: MxArray::from_float32(&probs, &[len, 2])?,
                            vocab_size: self.vocab as usize,
                        })
                    };
                    return Ok(DsparkProposal {
                        draft_ids: Vec::new(),
                        device_draft_ids: Some(MxArray::from_int32(&draft_ids, &[len])?),
                        device_draft_sparse,
                        draft_dists: Vec::new(),
                        draft_sparse_dists: Vec::new(),
                        keep_probabilities: None,
                    });
                }
                let draft_dists = if greedy {
                    Vec::new()
                } else {
                    draft_ids
                        .iter()
                        .map(|&id| MxArray::from_float32(&one_hot(self.vocab, id), &[self.vocab]))
                        .collect::<Result<Vec<_>>>()?
                };
                return Ok(DsparkProposal {
                    draft_ids,
                    device_draft_ids: None,
                    device_draft_sparse: None,
                    draft_dists,
                    draft_sparse_dists: Vec::new(),
                    keep_probabilities: None,
                });
            }
            let script = self.script();
            self.verify_row_budget = (self.device_budget_enabled && params.mtp_adaptive_depth)
                .then(|| MxArray::from_int32(&[script.draft_ids.len() as i32 + 1], &[1]))
                .transpose()?;
            let draft_dists = script
                .draft_dists
                .iter()
                .map(|row| MxArray::from_float32(row, &[self.vocab]))
                .collect::<Result<Vec<_>>>()?;
            let (draft_ids, device_draft_ids) = if self.emit_device_proposals {
                (
                    Vec::new(),
                    Some(MxArray::from_int32(
                        &script.draft_ids,
                        &[script.draft_ids.len() as i64],
                    )?),
                )
            } else {
                (script.draft_ids.clone(), None)
            };
            Ok(DsparkProposal {
                draft_ids,
                device_draft_ids,
                device_draft_sparse: None,
                draft_dists,
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            })
        }

        fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
            if self.ar_fallback && verify_ids.len() != 1 {
                return Err(Error::from_reason(
                    "mock AR fallback requires a one-token verify",
                ));
            }
            self.ledger.borrow_mut().push(Call::Verify {
                ids: verify_ids.to_vec(),
            });
            *self.last_verify.borrow_mut() = verify_ids.to_vec();
            self.scripted_verify_output(verify_ids.len())
        }

        fn verify_device(&mut self, verify_ids: &MxArray) -> Result<DsparkVerifyOutput> {
            let len = usize::try_from(verify_ids.shape_at(0)?)
                .map_err(|_| Error::from_reason("mock verify_device bad len"))?;
            self.ledger.borrow_mut().push(Call::VerifyDevice { len });
            if self.positions.is_some() {
                *self.last_verify.borrow_mut() =
                    verify_ids.to_int32()?.iter().map(|&id| id as u32).collect();
            }
            self.scripted_verify_output(len)
        }

        fn device_verification_budget(&self) -> Option<&MxArray> {
            self.verify_row_budget.as_ref()
        }

        fn device_sampled_rows(&self) -> bool {
            self.sampled_rows
        }

        fn observe_device_verification(
            &mut self,
            rows: usize,
            raw_matches: usize,
            milliseconds: f64,
        ) -> Result<()> {
            let pending = self
                .pending_committed_state
                .take()
                .ok_or_else(|| Error::from_reason("mock observation has no committed state"))?;
            let committed_state_available =
                unsafe { mlx_sys::mlx_array_is_available(pending.as_raw_ptr()) };
            let synchronize_calls =
                mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|calls| calls.get());
            self.ledger
                .borrow_mut()
                .push(Call::ObserveDeviceVerification {
                    rows,
                    raw_matches,
                    milliseconds_bits: milliseconds.to_bits(),
                    synchronize_calls,
                    committed_state_available,
                });
            self.verify_row_budget = None;
            Ok(())
        }

        fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
            self.ledger.borrow_mut().push(Call::Commit {
                keep,
                total: total_written,
            });
            self.committed.set(self.committed.get() + keep);
            if self.positions.is_some()
                && let Some(span) = self.spans.borrow_mut().last_mut()
            {
                span.kept = keep;
            }
            if self.verify_row_budget.is_some() {
                let pending = MxArray::from_int32(&[keep as i32], &[1])?.add_scalar(1.0)?;
                *self.pending_committed_state.borrow_mut() = Some(pending);
            }
            self.cursor.set(self.cursor.get() + 1);
            Ok(())
        }

        fn commit_with_provenance(
            &mut self,
            keep: usize,
            total_written: usize,
            verified_ids: &[u32],
        ) -> Result<()> {
            if self.positions.is_some() {
                if verified_ids != self.last_verify.borrow().as_slice()
                    || verified_ids.len() != total_written
                {
                    return Err(Error::from_reason(format!(
                        "mock commit provenance mismatch: ids={verified_ids:?}, verified={:?}",
                        self.last_verify.borrow()
                    )));
                }
                return self.commit(keep, total_written);
            }
            let expected_drafts = self
                .script()
                .draft_ids
                .iter()
                .take(total_written.saturating_sub(1))
                .map(|&id| id as u32)
                .collect::<Vec<_>>();
            if verified_ids.len() != total_written
                || verified_ids.get(1..) != Some(expected_drafts.as_slice())
            {
                return Err(Error::from_reason(format!(
                    "mock commit provenance mismatch: ids={verified_ids:?}, total={total_written}, drafts={expected_drafts:?}"
                )));
            }
            self.commit(keep, total_written)
        }

        fn eval_boundary(&self, token: &MxArray) {
            let pending = self.pending_committed_state.borrow();
            if let Some(pending) = pending.as_ref() {
                MxArray::async_eval_arrays(&[token, pending]);
            } else {
                token.eval();
            }
            let id = token.item_at_int32(0).unwrap_or(-1);
            self.ledger
                .borrow_mut()
                .push(Call::EvalBoundary { token: id });
        }
    }

    /// A never-constructed `DecodeStep` so `MockDsparkBackend` satisfies the
    /// `ChatBackend::Decode<'a>` bound — `begin_decode` is never called on
    /// the DSpark path.
    struct NeverDecode;
    impl mlx_core::engine::backend::DecodeStep for NeverDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            Err(Error::from_reason("NeverDecode::forward must not run"))
        }
        fn eval_step(&mut self, _next_token: &MxArray, _logits: &MxArray, _budget_forced: bool) {}
    }

    /// Scripted [`DsparkBackend`]. `begin_dspark_decode` builds a fresh
    /// stepper wired to the shared ledger so tests read the call sequence
    /// after the turn.
    struct MockDsparkBackend {
        vocab: i64,
        cycles: Vec<CycleScript>,
        neg_fill: f32,
        cancel_on_verify: Option<(usize, Arc<AtomicBool>)>,
        adaptive_ar_fallback: bool,
        propose_delay: Option<Duration>,
        ar_probe_target_build_delay: Option<Duration>,
        reserve_exhausted_from: Option<usize>,
        /// Drafted block width the plan sizes the lookahead reservation
        /// from; `None` advertises no speculative plan at all.
        draft_block_size: Option<usize>,
        /// Forwarded to the stepper — proposals carry `device_draft_ids`.
        emit_device_proposals: bool,
        sampled_rows: bool,
        device_budget_enabled: bool,
        ledger: Rc<RefCell<Vec<Call>>>,
        begin_calls: Cell<usize>,
        /// `block_size` observed by `begin_dspark_decode` (setup plumbing).
        seen_block_size: Cell<usize>,
        positions: Option<Positions>,
        spans: Rc<RefCell<Vec<Span>>>,
    }

    impl MockDsparkBackend {
        fn greedy(vocab: i64, cycles: Vec<CycleScript>) -> Self {
            Self {
                vocab,
                cycles,
                neg_fill: 0.0,
                cancel_on_verify: None,
                adaptive_ar_fallback: false,
                propose_delay: None,
                ar_probe_target_build_delay: None,
                reserve_exhausted_from: None,
                draft_block_size: None,
                emit_device_proposals: false,
                sampled_rows: false,
                device_budget_enabled: false,
                ledger: Rc::new(RefCell::new(Vec::new())),
                begin_calls: Cell::new(0),
                seen_block_size: Cell::new(usize::MAX),
                positions: None,
                spans: Rc::new(RefCell::new(Vec::new())),
            }
        }

        /// A turn over a position script (vocab 32); `sampled` gives one-hot
        /// verify rows for the sampled path.
        fn positions(targets: Vec<i32>, misses: Vec<usize>, sampled: bool) -> Self {
            let mut backend = if sampled {
                Self::sampled(32, Vec::new())
            } else {
                Self::greedy(32, Vec::new())
            };
            backend.positions = Some(Positions { targets, misses });
            backend
        }

        fn spans(&self) -> Vec<Span> {
            self.spans.borrow().clone()
        }

        /// Sampled-path backend: `-1e30` fill makes verify softmax rows
        /// exactly one-hot (see [`logits_row`]).
        fn sampled(vocab: i64, cycles: Vec<CycleScript>) -> Self {
            let mut b = Self::greedy(vocab, cycles);
            b.neg_fill = -1.0e30;
            b
        }

        /// Advertise a draft-model speculative plan of `block_size` and
        /// exhaust the pool from the `exhausted_from`-th cycle on.
        fn with_lookahead_exhausted_from(
            mut self,
            block_size: usize,
            exhausted_from: usize,
        ) -> Self {
            self.draft_block_size = Some(block_size);
            self.reserve_exhausted_from = Some(exhausted_from);
            self
        }

        /// Stepper emits `device_draft_ids` proposals — the engine must
        /// dispatch `verify_device` and materialize ids post-eval.
        fn with_device_proposals(mut self) -> Self {
            self.emit_device_proposals = true;
            self
        }

        /// Stepper asks for the device rows of its sampled cycles.
        fn with_sampled_rows(mut self) -> Self {
            self.sampled_rows = true;
            self
        }

        fn with_device_budget(mut self) -> Self {
            self.device_budget_enabled = true;
            self
        }

        fn with_slow_adaptive_fallback(mut self) -> Self {
            self.adaptive_ar_fallback = true;
            self.propose_delay = Some(Duration::from_millis(100));
            self
        }

        fn with_slow_ar_probe_target_build(mut self) -> Self {
            self.adaptive_ar_fallback = true;
            self.propose_delay = Some(Duration::from_millis(20));
            self.ar_probe_target_build_delay = Some(Duration::from_millis(100));
            self
        }

        fn ledger_snapshot(&self) -> Vec<Call> {
            self.ledger.borrow().clone()
        }
    }

    // Minimal `ChatBackend` surface — `run_dspark_turn` calls NONE of these.
    impl ChatBackend for MockDsparkBackend {
        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            Err(Error::from_reason(
                "MockDsparkBackend::tokenizer must not run",
            ))
        }
        fn family_name(&self) -> &'static str {
            "mock_dspark"
        }
        fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
            Ok(u32::MAX)
        }
        fn cached_token_history(&self) -> &[u32] {
            &[]
        }
        fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn prefill(&mut self, _prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            Err(Error::from_reason(
                "MockDsparkBackend::prefill must not run",
            ))
        }

        type Decode<'a>
            = NeverDecode
        where
            Self: 'a;

        fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
            Err(Error::from_reason(
                "MockDsparkBackend::begin_decode must not run on the DSpark path",
            ))
        }

        fn finalize_turn(&self, _args: FinalizeArgs<'_>) -> Result<ChatResult> {
            Err(Error::from_reason(
                "MockDsparkBackend::finalize_turn must not run",
            ))
        }

        fn execution_plan(&self) -> mlx_core::engine::plan::ExecutionPlan {
            mlx_core::engine::plan::ExecutionPlan {
                speculative: self.draft_block_size.map(|_| {
                    mlx_core::engine::plan::SpeculativePlan {
                        kind: mlx_core::engine::plan::SpeculativeKind::DraftModel,
                        supported_input_media: mlx_core::engine::plan::MediaCapabilities::NONE,
                        supported_context_media: mlx_core::engine::plan::MediaCapabilities::NONE,
                        supports_paged_attention: true,
                        supports_streaming: true,
                    }
                }),
                ..mlx_core::engine::plan::ExecutionPlan::TEXT_ONLY
            }
        }
    }

    impl DsparkBackend for MockDsparkBackend {
        type DsparkDecode<'a>
            = MockDsparkStepper
        where
            Self: 'a;

        fn begin_dspark_decode(&mut self, block_size: usize) -> Result<Self::DsparkDecode<'_>> {
            self.begin_calls.set(self.begin_calls.get() + 1);
            self.seen_block_size.set(block_size);
            Ok(MockDsparkStepper {
                vocab: self.vocab,
                cycles: self.cycles.clone(),
                neg_fill: self.neg_fill,
                cursor: Cell::new(0),
                verify_count: Cell::new(0),
                cancel_on_verify: self.cancel_on_verify.clone(),
                adaptive_ar_fallback: self.adaptive_ar_fallback,
                ar_fallback: false,
                propose_delay: self.propose_delay,
                ar_probe_target_build_delay: self.ar_probe_target_build_delay,
                reserve_exhausted_from: self.reserve_exhausted_from,
                reserve_calls: Cell::new(0),
                emit_device_proposals: self.emit_device_proposals,
                sampled_rows: self.sampled_rows,
                device_budget_enabled: self.device_budget_enabled,
                verify_row_budget: None,
                pending_committed_state: RefCell::new(None),
                ledger: Rc::clone(&self.ledger),
                positions: self.positions.clone(),
                committed: Cell::new(0),
                last_verify: RefCell::new(Vec::new()),
                spans: Rc::clone(&self.spans),
            })
        }
    }

    /// T=0 greedy `ChatParams` with all penalties at their no-op defaults —
    /// drives the loop's batched-argmax fast path.
    fn greedy_params() -> ChatParams {
        ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 64,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            report_performance: false,
            perf_metrics: false,
            reuse_cache: true,
            include_reasoning: true,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 2,
            mtp_adaptive_depth: false,
        }
    }

    /// T=1.0 `ChatParams` — drives the sampled `accept_with_residual` path
    /// (deterministic via the one-hot verify rows / proposal dists).
    fn dense_params() -> ChatParams {
        ChatParams {
            sampling_config: Some(SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            ..greedy_params()
        }
    }

    struct TurnOut {
        generated: Vec<u32>,
        profiled_generated_tokens: u64,
        profiled_decode_tokens: u64,
        finish_reason: String,
        last_in_cache: bool,
        ledger: Vec<Call>,
        /// `DecodeProfiler::mtp_acceptance_summary()` — the
        /// `record_mtp_cycle` seam: `(mean accepted drafts per cycle,
        /// per-position accept rate, cycles)`, `None` when no cycle
        /// recorded.
        acceptance: Option<(f64, Vec<f64>, u32)>,
    }

    /// Raw outcome of a SYNC turn drive — keeps the `Result` so contract-
    /// error tests can assert the failure alongside the ledger state.
    struct RawTurnOut {
        outcome: ReasoningOutcome,
        result: Result<mlx_core::engine::dspark_turn::DsparkTurnOutcome>,
        generated: Vec<u32>,
        profiled_generated_tokens: u64,
        profiled_decode_tokens: u64,
        finish_reason: String,
        acceptance: Option<(f64, Vec<f64>, u32)>,
    }

    /// Drive the SYNC (non-streaming) turn over the scripted backend with a
    /// caller-supplied RNG, without unwrapping the loop result.
    fn drive_turn_raw<R: rand::Rng>(
        backend: &mut MockDsparkBackend,
        params: ChatParams,
        first_token: u32,
        eos_id: u32,
        block_size: usize,
        rng: &mut R,
    ) -> RawTurnOut {
        drive_turn_raw_with_cancel(
            backend,
            params,
            first_token,
            eos_id,
            block_size,
            rng,
            None,
            None,
        )
    }

    /// [`drive_turn_raw`] with an H2 sync cancel flag threaded into
    /// `DsparkTurnArgs.cancel_flag` — the streaming ctx stays `None`, so any
    /// "cancelled" outcome can ONLY come from the ungated sync polls.
    fn drive_turn_raw_with_cancel<R: rand::Rng>(
        backend: &mut MockDsparkBackend,
        params: ChatParams,
        first_token: u32,
        eos_id: u32,
        block_size: usize,
        rng: &mut R,
        cancel_flag: Option<&AtomicBool>,
        turn_token_observer: Option<Box<dyn TurnTokenObserver>>,
    ) -> RawTurnOut {
        drive_turn_with_tracker(
            backend,
            params,
            first_token,
            eos_id,
            block_size,
            rng,
            cancel_flag,
            turn_token_observer,
            ReasoningTracker::new(false, None, &[]),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn drive_turn_with_tracker<R: rand::Rng>(
        backend: &mut MockDsparkBackend,
        params: ChatParams,
        first_token: u32,
        eos_id: u32,
        block_size: usize,
        rng: &mut R,
        cancel_flag: Option<&AtomicBool>,
        turn_token_observer: Option<Box<dyn TurnTokenObserver>>,
        mut tracker: ReasoningTracker,
    ) -> RawTurnOut {
        let mut profiler = DecodeProfiler::new("dspark_turn_test", "test");
        let mut generated: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<Instant> = None;
        let y = MxArray::from_int32(&[first_token as i32], &[1])
            .unwrap_or_else(|e| panic!("y construction: {}", e.reason));
        let generation_stream = Stream::generation();
        let max_new_tokens = params.max_new_tokens;

        let result = run_dspark_turn(
            backend,
            rng,
            DsparkTurnArgs {
                y,
                block_size,
                params: &params,
                reasoning_tracker: &mut tracker,
                thinking: None,
                profiler: &mut profiler,
                max_new_tokens,
                eos_id,
                generated_tokens: &mut generated,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                cancel_flag,
                turn_token_observer,
            },
            None,
        );

        // The commit-exactly-once design keeps the histories in lockstep on
        // BOTH the success and the error path (emission always pushes both).
        assert_eq!(token_history, generated, "history must mirror generated");
        let (profiled_generated_tokens, profiled_decode_tokens) = profiler.token_counts_for_test();

        RawTurnOut {
            outcome: tracker.outcome(),
            result,
            generated,
            profiled_generated_tokens,
            profiled_decode_tokens,
            finish_reason,
            acceptance: profiler.mtp_acceptance_summary(),
        }
    }

    /// Drive the SYNC (non-streaming) turn over the scripted backend.
    fn drive_turn(
        backend: &mut MockDsparkBackend,
        params: ChatParams,
        first_token: u32,
        eos_id: u32,
        block_size: usize,
    ) -> TurnOut {
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0xD5_9A2B_C0DE);
        let raw = drive_turn_raw(backend, params, first_token, eos_id, block_size, &mut rng);
        let outcome = raw
            .result
            .unwrap_or_else(|e| panic!("run_dspark_turn failed: {}", e.reason));

        TurnOut {
            generated: raw.generated,
            profiled_generated_tokens: raw.profiled_generated_tokens,
            profiled_decode_tokens: raw.profiled_decode_tokens,
            finish_reason: raw.finish_reason,
            last_in_cache: outcome.last_in_cache,
            ledger: backend.ledger_snapshot(),
            acceptance: raw.acceptance,
        }
    }

    /// Counting RNG wrapper — proves the greedy accept paths consume ZERO
    /// random draws. rand 0.10: implementing `TryRng<Error = Infallible>`
    /// yields the infallible `Rng` via the blanket impl.
    struct CountingRng {
        inner: rand::rngs::StdRng,
        draws: Rc<Cell<usize>>,
    }

    impl rand::TryRng for CountingRng {
        type Error = std::convert::Infallible;

        fn try_next_u32(&mut self) -> std::result::Result<u32, Self::Error> {
            self.draws.set(self.draws.get() + 1);
            rand::TryRng::try_next_u32(&mut self.inner)
        }

        fn try_next_u64(&mut self) -> std::result::Result<u64, Self::Error> {
            self.draws.set(self.draws.get() + 1);
            rand::TryRng::try_next_u64(&mut self.inner)
        }

        fn try_fill_bytes(&mut self, dst: &mut [u8]) -> std::result::Result<(), Self::Error> {
            self.draws.set(self.draws.get() + 1);
            rand::TryRng::try_fill_bytes(&mut self.inner, dst)
        }
    }

    fn count(ledger: &[Call], pred: impl Fn(&Call) -> bool) -> usize {
        ledger.iter().filter(|c| pred(c)).count()
    }

    fn commits(ledger: &[Call]) -> Vec<(usize, usize)> {
        ledger
            .iter()
            .filter_map(|c| match c {
                Call::CommitArProbe => Some((1, 1)),
                Call::Commit { keep, total } => Some((*keep, *total)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn adaptive_fallback_excludes_ar_cycles_from_mtp_metrics() {
        // The real target is already warm from prefill. Warm the tiny mock's
        // first Metal argmax too, so shader compilation is not mistaken for
        // target AR latency by this sequencing/metrics test.
        let warm_logits = MxArray::from_float32(&[0.0; 16], &[1, 1, 16]).expect("warm logits");
        let warm_argmax = warm_logits.argmax(-1, None).expect("warm argmax");
        warm_argmax.eval();
        let _ = warm_argmax.item_at_int32(0).expect("warm argmax value");

        let mut backend = MockDsparkBackend::greedy(
            16,
            vec![
                // Target-only AR baseline probe.
                CycleScript::greedy(Vec::new(), vec![1]),
                // Two deliberately slow, full-accept speculative probes.
                CycleScript::greedy(vec![2, 3], vec![2, 3, 4]),
                CycleScript::greedy(vec![5, 6], vec![5, 6, 7]),
                // Target-only fallback tail.
                CycleScript::greedy(Vec::new(), vec![8]),
            ],
        )
        .with_slow_adaptive_fallback();
        let mut p = greedy_params();
        p.max_new_tokens = 9;
        p.mtp_adaptive_depth = true;
        let out = drive_turn(&mut backend, p, 0, 15, 2);

        assert_eq!(out.generated, (0..=8).collect::<Vec<_>>());
        assert!(
            !out.last_in_cache,
            "the final AR boundary remains unmaterialized for family save parity"
        );
        assert_eq!(
            commits(&out.ledger),
            vec![(1, 1), (3, 3), (3, 3), (1, 1)],
            "AR probe/fallback keep only the verified anchor; speculative probes keep their accepted drafts"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::Propose { .. })),
            2,
            "only the two speculative calibration cycles may propose"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::EnterArFallback)),
            1,
            "the losing draft must switch exactly once"
        );
        let fallback_at = out
            .ledger
            .iter()
            .position(|c| matches!(c, Call::EnterArFallback))
            .expect("fallback call recorded");
        assert!(
            out.ledger[fallback_at + 1..]
                .iter()
                .all(|c| !matches!(c, Call::Propose { .. })),
            "target-only fallback must never propose"
        );

        let (mean_accepted, _, cycles) = out
            .acceptance
            .expect("the two speculative probes must be profiled");
        assert_eq!(cycles, 2, "AR probe/fallback cycles are not MTP cycles");
        assert!((mean_accepted - 2.0).abs() < 1e-9);
    }

    #[test]
    fn adaptive_ar_probe_includes_target_graph_build_in_timer() {
        // Warm the exact target-force primitive used by the mock. The test
        // then puts 100 ms of synthetic TARGET graph construction/dispatch
        // inside the dedicated AR probe and 20 ms in each speculative
        // proposal. Apples-to-apples timing must include the 100 ms, making
        // speculation win. The old biased timer started after verify and
        // incorrectly chose target-only fallback for this exact script.
        let warm_logits = MxArray::from_float32(&[0.0; 16], &[1, 1, 16]).expect("warm logits");
        let warm_argmax = warm_logits.argmax(-1, None).expect("warm argmax");
        warm_argmax.eval();
        let _ = warm_argmax.item_at_int32(0).expect("warm argmax value");

        let mut backend = MockDsparkBackend::greedy(
            16,
            vec![
                CycleScript::greedy(Vec::new(), vec![1]),
                CycleScript::greedy(vec![2, 3], vec![2, 3, 4]),
                CycleScript::greedy(vec![5, 6], vec![5, 6, 7]),
                CycleScript::greedy(Vec::new(), vec![8]),
            ],
        )
        .with_slow_ar_probe_target_build();
        let mut p = greedy_params();
        p.max_new_tokens = 9;
        p.mtp_adaptive_depth = true;
        let out = drive_turn(&mut backend, p, 0, 15, 2);

        assert_eq!(out.generated, (0..=8).collect::<Vec<_>>());
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::EnterArFallback)),
            0,
            "target graph construction/dispatch must be charged to the AR probe"
        );
        assert!(
            matches!(out.ledger.first(), Some(Call::VerifyArProbe { anchor: 0 })),
            "calibration must use the dedicated no-rollback probe path"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::CommitArProbe)),
            1,
            "the dedicated probe must be committed exactly once"
        );
    }

    #[test]
    fn adaptive_guard_preserves_fixed_dspark_on_short_turns() {
        let mut backend =
            MockDsparkBackend::greedy(16, vec![CycleScript::greedy(vec![1, 2], vec![1, 2, 3])])
                .with_slow_adaptive_fallback();
        let mut p = greedy_params();
        p.max_new_tokens = 4;
        p.mtp_adaptive_depth = true;
        let out = drive_turn(&mut backend, p, 0, 15, 2);

        assert_eq!(out.generated, vec![0, 1, 2, 3]);
        assert!(matches!(out.ledger.first(), Some(Call::Propose { .. })));
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::EnterArFallback)),
            0,
            "a budget too short to finish calibration keeps the old schedule"
        );
        let (_, _, cycles) = out.acceptance.expect("fixed DSpark cycle profiled");
        assert_eq!(cycles, 1);
    }

    #[test]
    fn device_budget_observation_settles_commit_without_changing_fixed_schedule() {
        fn observations(ledger: &[Call]) -> Vec<(usize, usize, f64, u32, bool)> {
            ledger
                .iter()
                .filter_map(|call| match call {
                    Call::ObserveDeviceVerification {
                        rows,
                        raw_matches,
                        milliseconds_bits,
                        synchronize_calls,
                        committed_state_available,
                    } => Some((
                        *rows,
                        *raw_matches,
                        f64::from_bits(*milliseconds_bits),
                        *synchronize_calls,
                        *committed_state_available,
                    )),
                    _ => None,
                })
                .collect()
        }

        let scripts = vec![
            CycleScript::greedy(vec![4, 5], vec![4, 5, 6]),
            CycleScript::greedy(vec![7, 8], vec![7, 8, 9]),
        ];
        let mut backend = MockDsparkBackend::greedy(16, scripts.clone()).with_device_budget();
        let mut params = greedy_params();
        params.max_new_tokens = 7;
        params.mtp_depth = 2;
        params.mtp_adaptive_depth = true;
        mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|calls| calls.set(0));
        let out = drive_turn(&mut backend, params.clone(), 3, 15, 2);

        assert_eq!(out.generated, vec![3, 4, 5, 6, 7, 8, 9]);
        let observed = observations(&out.ledger);
        assert_eq!(observed.len(), 2);
        for (index, &(rows, raw_matches, milliseconds, synchronizes, available)) in
            observed.iter().enumerate()
        {
            assert_eq!((rows, raw_matches), (3, 2));
            assert!(milliseconds.is_finite() && milliseconds > 0.0);
            assert_eq!(synchronizes, index as u32 + 1);
            assert!(
                available,
                "cycle {index} observed an unfinished committed root"
            );
        }
        let first_observation = out
            .ledger
            .iter()
            .position(|call| matches!(call, Call::ObserveDeviceVerification { .. }))
            .expect("first observation");
        let second_proposal = out
            .ledger
            .iter()
            .enumerate()
            .filter(|(_, call)| matches!(call, Call::Propose { .. }))
            .nth(1)
            .map(|(index, _)| index)
            .expect("second proposal");
        assert!(first_observation < second_proposal);
        mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|calls| assert_eq!(calls.get(), 2));

        // The terminal path uses the same committed-state boundary and must
        // not leave its observation for finish or a later turn.
        let mut stopping =
            MockDsparkBackend::greedy(16, vec![scripts[0].clone()]).with_device_budget();
        mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|calls| calls.set(0));
        let stopped = drive_turn(&mut stopping, params, 3, 6, 2);
        assert_eq!(stopped.generated, vec![3, 4, 5, 6]);
        assert_eq!(stopped.finish_reason, "stop");
        let observed = observations(&stopped.ledger);
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].3, 1);
        assert!(observed[0].4);

        // A fixed-depth request on the same stepper adds neither an adaptive
        // synchronization nor an observation.
        let mut fixed =
            MockDsparkBackend::greedy(16, vec![scripts[0].clone()]).with_device_budget();
        let mut fixed_params = greedy_params();
        fixed_params.max_new_tokens = 4;
        fixed_params.mtp_depth = 2;
        mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|calls| calls.set(0));
        let fixed = drive_turn(&mut fixed, fixed_params, 3, 15, 2);
        assert_eq!(fixed.generated, vec![3, 4, 5, 6]);
        assert!(observations(&fixed.ledger).is_empty());
        mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|calls| assert_eq!(calls.get(), 0));
    }

    // ---- 1. emission order + per-cycle commit ledger ---------------------

    /// Pool exhaustion mid-turn drops the DRAFT BLOCK, not the turn: the
    /// exhausted cycle skips `propose` entirely and takes ONE autoregressive
    /// step through `verify` (a 1-token block, `commit(1, 1)`), so the turn
    /// still finishes on budget.
    ///
    /// The reservation is sized from the backend's `SpeculativePlan`
    /// (`lookahead_rows_for(DraftBlockSize(block_size))` = `block_size + 1`),
    /// never a local `depth + 1` (I1).
    ///
    /// Mutation this catches: ignoring `reserve_cycle_lookahead`'s `false`
    /// (the cycle then proposes and verifies a full block against an
    /// unreserved region), or erroring the turn instead of degrading.
    #[test]
    fn dspark_turn_lookahead_exhaustion_degrades_to_one_ar_step() {
        // Cycle 0 drafts 2 and both are accepted. Later cycles carry a
        // 1-token script the engine may never reach: the pool is exhausted
        // from cycle 1 on, so those cycles must skip `propose` outright.
        let backend = MockDsparkBackend::greedy(
            16,
            vec![
                CycleScript::greedy(vec![5, 6], vec![5, 6, 7]),
                CycleScript::greedy(vec![8], vec![8, 9]),
                CycleScript::greedy(vec![11], vec![11, 12]),
            ],
        )
        .with_lookahead_exhausted_from(2, 1);
        let mut backend = backend;
        let mut params = greedy_params();
        params.max_new_tokens = 6;
        params.mtp_depth = 2;
        let out = drive_turn(&mut backend, params, 6, 999, 2);

        let reserves: Vec<(usize, bool)> = out
            .ledger
            .iter()
            .filter_map(|call| match call {
                Call::Reserve { rows, granted } => Some((*rows, *granted)),
                _ => None,
            })
            .collect();
        assert!(
            reserves.iter().all(|&(rows, _)| rows == 3),
            "every cycle must reserve anchor + block_size rows from the plan, got {reserves:?}"
        );
        assert_eq!(
            reserves.first().copied(),
            Some((3, true)),
            "the first cycle must be admitted"
        );
        assert!(
            reserves.len() >= 2 && reserves[1..].iter().all(|&(_, granted)| !granted),
            "cycles from the second on must see the pool exhausted, got {reserves:?}"
        );

        let proposes = count(&out.ledger, |c| matches!(c, Call::Propose { .. }));
        assert_eq!(
            proposes, 1,
            "only the admitted cycle may draft a block; an exhausted cycle skips propose"
        );
        let verify_widths: Vec<usize> = out
            .ledger
            .iter()
            .filter_map(|call| match call {
                Call::Verify { ids } => Some(ids.len()),
                _ => None,
            })
            .collect();
        assert_eq!(
            verify_widths.first().copied(),
            Some(3),
            "the admitted cycle verifies anchor + 2 drafts"
        );
        assert!(
            verify_widths[1..].iter().all(|&width| width == 1),
            "every exhausted cycle must verify a single anchor row, got {verify_widths:?}"
        );
        assert!(
            commits(&out.ledger)[1..]
                .iter()
                .all(|&(keep, total)| keep == 1 && total == 1),
            "an exhausted cycle commits exactly its one AR row, got {:?}",
            commits(&out.ledger)
        );
        assert_eq!(
            out.finish_reason, "length",
            "exhaustion must degrade the cycle, never fail the turn"
        );
        assert_eq!(out.generated.len(), 6, "the turn still fills its budget");
    }

    /// Plain decoding over a position script: the end token when one is due,
    /// else the target, until `eos` or `max` tokens.
    fn plain(
        targets: &[i32],
        mut tracker: ReasoningTracker,
        eos: u32,
        max: usize,
    ) -> (Vec<u32>, ReasoningOutcome) {
        let mut out = Vec::new();
        while out.len() < max {
            let token = tracker
                .take_forced_token()
                .unwrap_or(targets[out.len()] as u32);
            tracker.observe_token(token);
            out.push(token);
            if token == eos {
                break;
            }
        }
        (out, tracker.outcome())
    }

    fn content(n: usize) -> i32 {
        1 + (n % 7) as i32
    }

    fn verify_widths(ledger: &[Call]) -> Vec<usize> {
        ledger
            .iter()
            .filter_map(|call| match call {
                Call::Verify { ids } => Some(ids.len()),
                Call::VerifyDevice { len } => Some(*len),
                _ => None,
            })
            .collect()
    }

    /// 510 thinking tokens of a loop, then the loop goes on: the guard hits at
    /// 512 inside the first block and the cut lands 64 tokens on, a row of a
    /// full block.
    #[test]
    fn a_cycle_hit_inside_a_dspark_block_cuts_as_a_row() {
        let mut targets = vec![5; 200];
        targets[75] = 15;
        let mut backend = MockDsparkBackend::positions(targets, Vec::new(), false);
        let mut params = greedy_params();
        params.max_new_tokens = 200;
        let mut tracker = ReasoningTracker::guarded(true, None, &[8, 9], true);
        for _ in 0..510 {
            tracker.observe_token(5);
        }
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(42);
        let out = drive_turn_with_tracker(
            &mut backend,
            params,
            5,
            15,
            2,
            &mut rng,
            None,
            None,
            tracker,
        );
        assert!(out.result.is_ok(), "{:?}", out.result.err());
        let mut expected = vec![5; 66];
        expected.extend([8, 9, 5, 5, 5, 5, 5, 5, 5, 15]);
        assert_eq!(out.generated, expected);
        assert_eq!(out.outcome.close, Some(ReasoningClose::Cycle));
        let caps: Vec<usize> = backend
            .ledger_snapshot()
            .iter()
            .filter_map(|call| match call {
                Call::Propose { max_len, .. } => Some(*max_len),
                _ => None,
            })
            .collect();
        assert!(caps.iter().all(|&cap| cap == 2), "{caps:?}");
    }

    #[test]
    fn thinking_budget_is_exact_across_dspark_cycles() {
        let end = [8, 10, 9];
        for budget in [0, 1, 2, 3, 5, 12, 16] {
            for block in [1, 3, 7] {
                for (sampled, device) in [(false, false), (true, false), (true, true)] {
                    let stop = budget as usize + end.len() + 10;
                    let mut targets: Vec<i32> = (0..200).map(content).collect();
                    targets[stop] = 15;
                    let misses = vec![2, 7, budget as usize + 1, budget as usize + 5];
                    let mut backend =
                        MockDsparkBackend::positions(targets.clone(), misses, sampled);
                    if device {
                        backend = backend.with_device_proposals();
                    }
                    let mut params = if sampled {
                        dense_params()
                    } else {
                        greedy_params()
                    };
                    params.max_new_tokens = 200;
                    params.mtp_depth = block;
                    let tracker = || ReasoningTracker::new(true, Some(budget), &end);
                    let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(42);
                    let out = drive_turn_with_tracker(
                        &mut backend,
                        params,
                        targets[0] as u32,
                        15,
                        block,
                        &mut rng,
                        None,
                        None,
                        tracker(),
                    );
                    let label = format!(
                        "budget={budget}, block={block}, sampled={sampled}, device={device}"
                    );
                    assert!(out.result.is_ok(), "{label}: {:?}", out.result.err());
                    let (expected, outcome) = plain(&targets, tracker(), 15, 200);
                    assert_eq!(out.generated, expected, "{label}");
                    assert_eq!(out.outcome, outcome, "{label}");
                    assert_eq!(out.outcome.close, Some(ReasoningClose::Budget), "{label}");
                    assert_eq!(out.outcome.cut_at, Some(budget as u32), "{label}");
                    assert_eq!(out.finish_reason, "stop", "{label}");
                    let ledger = backend.ledger_snapshot();
                    assert!(
                        verify_widths(&ledger).iter().all(|&w| w == block + 1),
                        "{label}: every block keeps its depth, {:?}",
                        verify_widths(&ledger)
                    );
                    assert_eq!(
                        commits(&ledger).iter().map(|(keep, _)| keep).sum::<usize>(),
                        out.generated.len() - 1,
                        "{label}: every token but the last is cached once"
                    );
                }
            }
        }
    }

    /// A device-drawn sampled cycle accepts on the device unless a thinking
    /// cut decides one of its rows; a budget the cycle does not reach (the
    /// server's default 12,000) leaves every cycle on the device.
    #[test]
    fn a_sampled_cycle_accepts_on_the_device_unless_a_cut_decides_a_row() {
        let end = [8u32, 10, 9];
        let turn = |tracker: ReasoningTracker| {
            let mut targets: Vec<i32> = (0..400).map(content).collect();
            targets[390] = 15;
            let misses = vec![2, 7, 19, 40, 41, 77];
            let mut backend =
                MockDsparkBackend::positions(targets.clone(), misses, true).with_device_proposals();
            let mut params = dense_params();
            params.max_new_tokens = 120;
            params.mtp_depth = 7;
            let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(42);
            mlx_core::engine::dspark_turn::TEST_SAMPLED_ACCEPTS.with(|c| c.set((0, 0)));
            let out = drive_turn_with_tracker(
                &mut backend,
                params,
                targets[0] as u32,
                15,
                7,
                &mut rng,
                None,
                None,
                tracker,
            );
            if let Err(error) = &out.result {
                panic!("{}", error.reason);
            }
            let drafted = backend
                .ledger_snapshot()
                .iter()
                .filter(|call| matches!(call, Call::Propose { .. }))
                .count();
            (
                mlx_core::engine::dspark_turn::TEST_SAMPLED_ACCEPTS.with(|c| c.get()),
                drafted,
                out,
            )
        };
        for (label, budget, thinking) in [
            ("thinking, budget 12000", Some(12_000), true),
            ("thinking, no budget", None, true),
            ("not thinking", None, false),
        ] {
            let ends: &[u32] = if thinking { &end } else { &[] };
            let ((device, host), drafted, _) = turn(ReasoningTracker::new(thinking, budget, ends));
            assert!(drafted > 0, "{label}: no cycle drafted");
            assert_eq!(
                (device, host),
                (drafted, 0),
                "{label}: (device, host) accepts"
            );
        }
        let ((device, host), drafted, out) = turn(ReasoningTracker::new(true, Some(40), &end));
        assert_eq!(out.outcome.cut_at, Some(40));
        assert!(
            (1..=2).contains(&host),
            "the cut's cycles accept on the host: {host} of {drafted}"
        );
        assert_eq!(
            device + host,
            drafted,
            "every other cycle accepts on the device"
        );
    }

    /// A sampled, unpenalized cycle takes the device rows only when its
    /// stepper asks for them and its parameters are on the kernels' list;
    /// every other cycle keeps the filter chain.
    #[test]
    fn sampled_cycles_take_the_device_rows_only_for_a_stepper_that_asks() {
        if !unsafe { mlx_sys::mlx_metal_is_available() }
            || mlx_core::test_support::apple_gpu_family_absent(
                "sampled_cycles_take_the_device_rows_only_for_a_stepper_that_asks",
            )
        {
            return;
        }
        let turn = |asks: bool, device: bool, params: ChatParams| {
            let mut targets: Vec<i32> = (0..400).map(content).collect();
            targets[390] = 15;
            let misses = vec![2, 7, 19, 40, 41, 77];
            let mut backend = MockDsparkBackend::positions(targets.clone(), misses, true);
            if device {
                backend = backend.with_device_proposals();
            }
            if asks {
                backend = backend.with_sampled_rows();
            }
            let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(42);
            mlx_core::engine::dspark_turn::TEST_SAMPLED_ACCEPTS.with(|c| c.set((0, 0)));
            mlx_core::engine::dspark_turn::TEST_SAMPLED_ROWS.with(|c| c.set(0));
            let out = drive_turn_with_tracker(
                &mut backend,
                params,
                targets[0] as u32,
                15,
                7,
                &mut rng,
                None,
                None,
                ReasoningTracker::new(false, None, &[]),
            );
            if let Err(error) = &out.result {
                panic!("{}", error.reason);
            }
            let drafted = backend
                .ledger_snapshot()
                .iter()
                .filter(|call| matches!(call, Call::Propose { .. }))
                .count();
            let (device, host) =
                mlx_core::engine::dspark_turn::TEST_SAMPLED_ACCEPTS.with(|c| c.get());
            (
                mlx_core::engine::dspark_turn::TEST_SAMPLED_ROWS.with(|c| c.get()),
                device + host,
                drafted,
            )
        };
        let app = |top_k: i32| {
            let mut params = dense_params();
            params.sampling_config = Some(SamplingConfig {
                temperature: Some(0.6),
                top_k: Some(top_k),
                top_p: Some(0.95),
                min_p: Some(0.0),
            });
            params.max_new_tokens = 120;
            params.mtp_depth = 7;
            params
        };
        let (rows, chain, drafted) = turn(true, true, app(20));
        assert!(drafted > 0);
        assert!(
            rows >= drafted && chain == 0,
            "a stepper that asks: {rows} device rows cycles, {chain} chain cycles, {drafted} drafted"
        );
        let (rows, chain, drafted) = turn(false, true, app(20));
        assert_eq!(
            (rows, chain >= drafted),
            (0, true),
            "a stepper that does not ask keeps the filter chain ({chain} of {drafted})"
        );
        let (rows, chain, drafted) = turn(true, true, app(0));
        assert!(drafted > 0);
        assert!(
            rows >= drafted && chain == 0,
            "top_k 0 takes the fused full-vocabulary device rows ({rows} rows, {chain} chain, {drafted} drafted)"
        );
        let (rows, chain, drafted) = turn(true, true, app(257));
        assert_eq!(
            (rows, chain >= drafted),
            (0, true),
            "top_k > 256 keeps the filter chain"
        );
        let mut penalized = app(20);
        penalized.repetition_penalty = 1.1;
        penalized.repetition_context_size = 64;
        let (rows, chain, drafted) = turn(true, false, penalized);
        assert_eq!(
            (rows, chain >= drafted),
            (0, true),
            "a penalized turn keeps the filter chain"
        );
        let mut greedy = app(20);
        greedy.sampling_config = greedy_params().sampling_config;
        let (rows, chain, _) = turn(true, true, greedy);
        assert_eq!((rows, chain), (0, 0), "a greedy turn draws nothing");
    }

    /// A thinking cut on cycles the device rows decide lands where the
    /// filter chain puts it: on the app's sampling (T 0.6, top_k 20, top_p
    /// 0.95), for every budget and block, the device rows turn gives the
    /// tokens, close and cut row of the same turn on the filter chain and of
    /// plain decoding, and every cycle of it, the cut's cycles too, took the
    /// device rows. The verify rows are one-hot, so the two routes see the
    /// same draws.
    #[test]
    fn a_thinking_cut_on_the_device_rows_lands_where_the_filter_chain_puts_it() {
        if !unsafe { mlx_sys::mlx_metal_is_available() }
            || mlx_core::test_support::apple_gpu_family_absent(
                "a_thinking_cut_on_the_device_rows_lands_where_the_filter_chain_puts_it",
            )
        {
            return;
        }
        let end = [8u32, 10, 9];
        for budget in [0, 1, 2, 3, 5, 12] {
            for block in [1, 3, 7] {
                let stop = budget as usize + end.len() + 10;
                let mut targets: Vec<i32> = (0..200).map(content).collect();
                targets[stop] = 15;
                let misses = vec![2, 7, budget as usize + 1, budget as usize + 5];
                let tracker = || ReasoningTracker::new(true, Some(budget), &end);
                let turn = |rows: bool| {
                    let mut backend =
                        MockDsparkBackend::positions(targets.clone(), misses.clone(), true)
                            .with_device_proposals();
                    if rows {
                        backend = backend.with_sampled_rows();
                    }
                    let mut params = dense_params();
                    params.sampling_config = Some(SamplingConfig {
                        temperature: Some(0.6),
                        top_k: Some(20),
                        top_p: Some(0.95),
                        min_p: Some(0.0),
                    });
                    params.max_new_tokens = 200;
                    params.mtp_depth = block;
                    let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(42);
                    mlx_core::engine::dspark_turn::TEST_SAMPLED_ACCEPTS.with(|c| c.set((0, 0)));
                    mlx_core::engine::dspark_turn::TEST_SAMPLED_ROWS.with(|c| c.set(0));
                    let out = drive_turn_with_tracker(
                        &mut backend,
                        params,
                        targets[0] as u32,
                        15,
                        block,
                        &mut rng,
                        None,
                        None,
                        tracker(),
                    );
                    let verifies = verify_widths(&backend.ledger_snapshot()).len();
                    (
                        out,
                        verifies,
                        mlx_core::engine::dspark_turn::TEST_SAMPLED_ROWS.with(|c| c.get()),
                        mlx_core::engine::dspark_turn::TEST_SAMPLED_ACCEPTS.with(|c| c.get()),
                    )
                };
                let label = format!("budget={budget}, block={block}");
                let (device, verifies, rows, accepts) = turn(true);
                let (chain, _, chain_rows, _) = turn(false);
                for (route, out) in [("device rows", &device), ("filter chain", &chain)] {
                    if let Err(error) = &out.result {
                        panic!("{label}, {route}: {}", error.reason);
                    }
                    assert_eq!(
                        out.outcome.close,
                        Some(ReasoningClose::Budget),
                        "{label}, {route}"
                    );
                    assert_eq!(out.outcome.cut_at, Some(budget as u32), "{label}, {route}");
                }
                let (expected, outcome) = plain(&targets, tracker(), 15, 200);
                assert_eq!(device.generated, expected, "{label}: plain decoding");
                assert_eq!(device.outcome, outcome, "{label}: plain decoding");
                assert_eq!(
                    device.generated, chain.generated,
                    "{label}: the filter chain"
                );
                assert_eq!(device.outcome, chain.outcome, "{label}: the filter chain");
                assert!(
                    verifies > 0 && rows >= verifies && accepts == (0, 0),
                    "{label}: every verify takes the device rows: {rows} rows cycles, \
                     {verifies} verifies, (device, host) accepts {accepts:?}"
                );
                assert_eq!(
                    chain_rows, 0,
                    "{label}: the chain turn takes no device rows"
                );
            }
        }
    }

    /// Plain decoding that stops on any of `stops`.
    fn plain_stops(
        targets: &[i32],
        mut tracker: ReasoningTracker,
        stops: &[u32],
        max: usize,
    ) -> (Vec<u32>, ReasoningOutcome) {
        let mut out = Vec::new();
        while out.len() < max {
            let token = tracker
                .take_forced_token()
                .unwrap_or(targets[out.len()] as u32);
            tracker.observe_token(token);
            out.push(token);
            if stops.contains(&token) {
                break;
            }
        }
        (out, tracker.outcome())
    }

    /// One turn over the position script with `end`, `max` tokens and the
    /// extra EOS ids; its transcript, outcome and finish reason.
    fn ending_turn(
        targets: &[i32],
        end: &[u32],
        budget: i32,
        max: i32,
        extra: &[u32],
        block: usize,
        sampled: bool,
    ) -> (Vec<u32>, ReasoningOutcome, String) {
        let misses = vec![2, budget as usize + 1];
        let mut backend = MockDsparkBackend::positions(targets.to_vec(), misses, sampled);
        let mut params = if sampled {
            dense_params()
        } else {
            greedy_params()
        };
        params.max_new_tokens = max;
        params.mtp_depth = block;
        params.extra_eos_ids = extra.to_vec();
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(42);
        let out = drive_turn_with_tracker(
            &mut backend,
            params,
            targets[0] as u32,
            15,
            block,
            &mut rng,
            None,
            None,
            ReasoningTracker::new(true, Some(budget), end),
        );
        if let Err(error) = &out.result {
            panic!("{}", error.reason);
        }
        (out.generated, out.outcome, out.finish_reason)
    }

    /// `max_new_tokens` reached inside the end text: the turn ends there,
    /// as plain decoding does.
    #[test]
    fn max_new_tokens_inside_the_end_matches_plain() {
        let end = [8, 10, 11, 12, 9];
        let targets: Vec<i32> = (0..200).map(content).collect();
        for budget in [0, 1, 3, 5] {
            for inside in 1..end.len() {
                for block in [1, 3, 7] {
                    for sampled in [false, true] {
                        let max = budget as usize + inside;
                        let label = format!(
                            "budget={budget}, inside={inside}, block={block}, sampled={sampled}"
                        );
                        let (generated, outcome, finish) =
                            ending_turn(&targets, &end, budget, max as i32, &[], block, sampled);
                        let tracker = ReasoningTracker::new(true, Some(budget), &end);
                        let (expected, plain_outcome) = plain(&targets, tracker, 15, max);
                        assert_eq!(generated, expected, "{label}");
                        assert_eq!(outcome, plain_outcome, "{label}");
                        assert_eq!(finish, "length", "{label}");
                    }
                }
            }
        }
    }

    /// An EOS, or an extra EOS id, inside the end text stops the turn on it,
    /// as plain decoding does.
    #[test]
    fn an_eos_inside_the_end_stops_the_turn() {
        let targets: Vec<i32> = (0..200).map(content).collect();
        for (label, end, extra) in [
            ("eos", [8, 15, 9], vec![]),
            ("extra eos", [8, 14, 9], vec![14]),
        ] {
            for budget in [0, 1, 3, 5] {
                for block in [1, 3, 7] {
                    for sampled in [false, true] {
                        let label =
                            format!("{label}: budget={budget}, block={block}, sampled={sampled}");
                        let (generated, outcome, finish) =
                            ending_turn(&targets, &end, budget, 200, &extra, block, sampled);
                        let mut stops = vec![15];
                        stops.extend(&extra);
                        let tracker = ReasoningTracker::new(true, Some(budget), &end);
                        let (expected, plain_outcome) = plain_stops(&targets, tracker, &stops, 200);
                        assert_eq!(expected.len(), budget as usize + 2, "{label}");
                        assert_eq!(generated, expected, "{label}");
                        assert_eq!(outcome, plain_outcome, "{label}");
                        assert_eq!(finish, "stop", "{label}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_64_token_end_takes_at_most_nine_cycles_at_block_7() {
        let mut end = vec![10u32; 63];
        end.push(9);
        let budget = 3;
        let mut targets: Vec<i32> = (0..200).map(content).collect();
        targets[budget + end.len() + 4] = 15;
        let mut backend = MockDsparkBackend::positions(targets.clone(), Vec::new(), false);
        let mut params = greedy_params();
        params.max_new_tokens = 200;
        params.mtp_depth = 7;
        let tracker = || ReasoningTracker::new(true, Some(budget as i32), &end);
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(42);
        let out = drive_turn_with_tracker(
            &mut backend,
            params,
            targets[0] as u32,
            15,
            7,
            &mut rng,
            None,
            None,
            tracker(),
        );
        assert!(out.result.is_ok(), "{:?}", out.result.err());
        let (expected, _) = plain(&targets, tracker(), 15, 200);
        assert_eq!(out.generated, expected);
        let ends = budget..budget + end.len();
        let spans = backend.spans();
        assert!(spans.iter().all(|span| span.drafts == 7), "{spans:?}");
        let cycles = spans
            .iter()
            .filter(|span| (span.start..span.start + span.kept).any(|n| ends.contains(&n)))
            .count();
        assert!(cycles <= 1 + (end.len() - 1).div_ceil(8), "{cycles} cycles");
    }

    #[test]
    fn a_cut_row_decides_the_accept_in_every_path() {
        let vocab = 16;
        let cut = ReasoningTracker::new(true, Some(1), &[8, 9])
            .thinking_cut()
            .expect("row 1");
        assert_eq!(cut.row, 1);
        let rows = |fill: f32| {
            [5, 6, 7, 7]
                .iter()
                .flat_map(|&id| logits_row(vocab, id, fill))
                .collect::<Vec<_>>()
        };
        let drafts = vec![5, 8, 7];
        let mut penalized = greedy_params();
        penalized.repetition_penalty = 1.1;
        penalized.repetition_context_size = 8;
        let mut sparse = dense_params();
        sparse.sampling_config.as_mut().unwrap().top_k = Some(4);
        for (label, params, sampled, sparse_q) in [
            ("greedy_fast", greedy_params(), false, false),
            ("penalized", penalized, false, false),
            ("sampled dense", dense_params(), true, false),
            ("sampled sparse", sparse, true, true),
        ] {
            let fill = if sampled { -1.0e30 } else { 0.0 };
            let logits = MxArray::from_float32(&rows(fill), &[1, 4, vocab]).unwrap();
            let mut proposal = DsparkProposal {
                draft_ids: drafts.clone(),
                device_draft_ids: None,
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            };
            if sampled && sparse_q {
                let q = drafts
                    .iter()
                    .flat_map(|&id| logits_row(vocab, id, -1.0e30))
                    .collect::<Vec<_>>();
                let q = MxArray::from_float32(&q, &[3, vocab]).unwrap();
                let config = params.sampling_config.unwrap();
                let q = mlx_core::sampling::sparse_distributions_from_logits(&q, &config)
                    .unwrap()
                    .expect("sparse rows");
                proposal.draft_sparse_dists = (0..3).map(|i| q.row_owned(i).unwrap()).collect();
            } else if sampled {
                proposal.draft_dists = drafts
                    .iter()
                    .map(|&id| MxArray::from_float32(&one_hot(vocab, id), &[vocab]).unwrap())
                    .collect();
            }
            let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(9);
            let accepted = accept_dspark_proposal(
                &logits,
                &mut proposal,
                &[1, 2],
                &params,
                &mut rng,
                Some(&cut),
            )
            .unwrap_or_else(|e| panic!("{label}: {}", e.reason));
            assert_eq!(accepted, (2, 9), "{label}");
        }
    }

    #[test]
    fn dspark_turn_multi_cycle_greedy_emission_and_commit_ledger() {
        // vocab 16, eos 15 (never produced). Three cycles:
        //   cycle0 depth 2: drafts [4,5], verify [4,5,6] → full accept k=2,
        //          boundary 6, emits [4,5,6], commit(keep 3, total 3).
        //   cycle1 depth 2: drafts [7,8], verify [7,9,0] → k=1 (9 != 8),
        //          residual boundary 9, emits [7,9], commit(keep 2, total 3).
        //   cycle2 near-tail: remaining 2 → l_cap 1 → propose(max_len 1),
        //          drafts [10], verify [10,11] → k=1, boundary 11, emits
        //          [10,11], commit(keep 2, total 2).
        // Budget 8: seed [3] + 3+2+2 cycle tokens = 8 → clean loop-top
        // length exit.
        let mut backend = MockDsparkBackend::greedy(
            16,
            vec![
                CycleScript::greedy(vec![4, 5], vec![4, 5, 6]),
                CycleScript::greedy(vec![7, 8], vec![7, 9, 0]),
                CycleScript::greedy(vec![10], vec![10, 11]),
            ],
        );
        let mut p = greedy_params();
        p.max_new_tokens = 8;
        p.mtp_depth = 2;
        let out = drive_turn(&mut backend, p, 3, 15, 2);

        assert_eq!(
            out.generated,
            vec![3, 4, 5, 6, 7, 9, 10, 11],
            "seed + per-cycle accepted prefix + boundary, in cycle order"
        );
        assert_eq!(out.profiled_generated_tokens, out.generated.len() as u64);
        assert_eq!(
            out.profiled_decode_tokens,
            out.generated.len().saturating_sub(1) as u64,
            "variable DSpark cycle commits must obey the shared profiler invariant"
        );
        assert_eq!(out.finish_reason, "length");
        assert!(
            !out.last_in_cache,
            "the last emitted token is cycle2's boundary — no K/V slot"
        );
        assert_eq!(
            backend.begin_calls.get(),
            1,
            "exactly one begin_dspark_decode"
        );
        assert_eq!(backend.seen_block_size.get(), 2, "setup carries block_size");

        assert_eq!(
            out.ledger,
            vec![
                Call::Propose {
                    anchor: 3,
                    max_len: 2
                },
                Call::Verify { ids: vec![3, 4, 5] },
                Call::Commit { keep: 3, total: 3 },
                Call::EvalBoundary { token: 6 },
                Call::Propose {
                    anchor: 6,
                    max_len: 2
                },
                Call::Verify { ids: vec![6, 7, 8] },
                Call::Commit { keep: 2, total: 3 },
                Call::EvalBoundary { token: 9 },
                Call::Propose {
                    anchor: 9,
                    max_len: 1
                },
                Call::Verify { ids: vec![9, 10] },
                Call::Commit { keep: 2, total: 2 },
                Call::EvalBoundary { token: 11 },
            ],
            "per cycle: propose → verify([anchor, drafts..]) → \
             commit(keep = 1 + k, total = 1 + L) → eval_boundary(boundary)"
        );

        // Stats seam: cycles (L, k) = (2,2), (2,1), (1,1) → mean 4/3,
        // per-position rates [3/3, 1/2], 3 cycles.
        let (mean, per_pos, cycles) = out.acceptance.expect("3 cycles recorded");
        assert!((mean - 4.0 / 3.0).abs() < 1e-9);
        assert_eq!(per_pos, vec![1.0, 0.5]);
        assert_eq!(cycles, 3);
    }

    /// The same script driven over `device_draft_ids` proposals: the engine
    /// must concat anchor + device path into `verify_device` (never `verify`),
    /// materialize host ids only inside acceptance, and emit the exact same
    /// token stream as the host-proposal run.
    #[test]
    fn dspark_turn_device_proposals_dispatch_verify_device() {
        let script = vec![
            CycleScript::greedy(vec![4, 5], vec![4, 5, 6]),
            CycleScript::greedy(vec![7, 8], vec![7, 9, 0]),
            CycleScript::greedy(vec![10], vec![10, 11]),
        ];
        let mut device_backend =
            MockDsparkBackend::greedy(16, script.clone()).with_device_proposals();
        let mut host_backend = MockDsparkBackend::greedy(16, script);
        let mut p = greedy_params();
        p.max_new_tokens = 8;
        p.mtp_depth = 2;
        let device_out = drive_turn(&mut device_backend, p.clone(), 3, 15, 2);
        let host_out = drive_turn(&mut host_backend, p, 3, 15, 2);

        assert_eq!(device_out.generated, host_out.generated);
        assert_eq!(
            device_out.ledger,
            vec![
                Call::Propose {
                    anchor: 3,
                    max_len: 2
                },
                Call::VerifyDevice { len: 3 },
                Call::Commit { keep: 3, total: 3 },
                Call::EvalBoundary { token: 6 },
                Call::Propose {
                    anchor: 6,
                    max_len: 2
                },
                Call::VerifyDevice { len: 3 },
                Call::Commit { keep: 2, total: 3 },
                Call::EvalBoundary { token: 9 },
                Call::Propose {
                    anchor: 9,
                    max_len: 1
                },
                Call::VerifyDevice { len: 2 },
                Call::Commit { keep: 2, total: 2 },
                Call::EvalBoundary { token: 11 },
            ],
            "device proposals: propose → verify_device(1+L) → commit → boundary"
        );
        assert_eq!(
            count(&device_out.ledger, |c| matches!(c, Call::Verify { .. })),
            0,
            "device proposals must never reach the host verify path"
        );
    }

    // ---- 2. keep math (stop-clamp BEFORE commit) --------------------------

    #[test]
    fn dspark_turn_eos_at_accepted_draft_keep_math() {
        // depth 3: drafts [4,15,6] all accepted (verify [4,15,6,7]) + bonus
        // 7 → accepted = [4,15,6,7]. EOS (15) is accepted draft j=1: the
        // clamp cuts INCLUSIVE at it → emit j+1 = 2 tokens. AR-PARITY: the
        // EOS itself is NEVER committed (AR never forwards its final token
        // on a stop and the save drops it from history) → keep = 1 + j = 2
        // (anchor + draft 4 only), total = 4, reason "stop", and
        // last_in_cache FALSE so the save drops the EOS from history too.
        let mut backend = MockDsparkBackend::greedy(
            16,
            vec![CycleScript::greedy(vec![4, 15, 6], vec![4, 15, 6, 7])],
        );
        let mut p = greedy_params();
        p.mtp_depth = 3;
        let out = drive_turn(&mut backend, p, 3, 15, 3);

        assert_eq!(out.generated, vec![3, 4, 15], "emit stops at the EOS draft");
        assert_eq!(out.finish_reason, "stop");
        assert!(
            !out.last_in_cache,
            "EOS at accepted draft j: its slot is excluded from keep → \
             last_in_cache = false (save drops it, matching AR)"
        );
        assert_eq!(
            commits(&out.ledger),
            vec![(2, 4)],
            "keep = 1 + j = 2 (EOS slot excluded), total = 1+L = 4"
        );
        // The clamp resolves the stop BEFORE commit — no second cycle runs.
        assert_eq!(count(&out.ledger, |c| matches!(c, Call::Verify { .. })), 1);
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::EvalBoundary { .. })),
            0,
            "stop cycles do not schedule a next-anchor eval"
        );
        // Acceptance is recorded from the ACCEPT result (k=3), not the
        // clamped emission.
        let (mean, _, cycles) = out.acceptance.expect("one cycle recorded");
        assert!((mean - 3.0).abs() < 1e-9);
        assert_eq!(cycles, 1);
    }

    #[test]
    fn dspark_turn_eos_at_first_accepted_draft_keeps_anchor_only() {
        // AR-parity edge: EOS is the FIRST accepted draft (j=0). emit = 1,
        // its slot is excluded → keep = 1 (anchor only, kept_drafts = 0),
        // total = 1+L = 4, last_in_cache FALSE. Post-turn state is
        // identical to an AR turn that generated [anchor, EOS] and dropped
        // the EOS: only the anchor's K/V (and history entry) survive.
        let mut backend = MockDsparkBackend::greedy(
            16,
            vec![CycleScript::greedy(vec![15, 5, 6], vec![15, 5, 6, 7])],
        );
        let mut p = greedy_params();
        p.mtp_depth = 3;
        let out = drive_turn(&mut backend, p, 3, 15, 3);

        assert_eq!(out.generated, vec![3, 15], "emit stops at the EOS draft");
        assert_eq!(out.finish_reason, "stop");
        assert!(!out.last_in_cache);
        assert_eq!(
            commits(&out.ledger),
            vec![(1, 4)],
            "keep = 1 (anchor only): the EOS slot and all later verify rows roll back"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::EvalBoundary { .. })),
            0
        );
    }

    #[test]
    fn dspark_turn_eos_at_boundary_keep_math() {
        // depth 2: drafts [4,5] accepted, boundary (bonus) IS the EOS 15 →
        // accepted = [4,5,15], emit all 3, keep = 1+k = 3, total = 3,
        // reason "stop". The boundary has NO K/V slot → last_in_cache FALSE.
        let mut backend =
            MockDsparkBackend::greedy(16, vec![CycleScript::greedy(vec![4, 5], vec![4, 5, 15])]);
        let p = greedy_params();
        let out = drive_turn(&mut backend, p, 3, 15, 2);

        assert_eq!(out.generated, vec![3, 4, 5, 15]);
        assert_eq!(out.finish_reason, "stop");
        assert!(
            !out.last_in_cache,
            "EOS at the boundary: no K/V slot → last_in_cache = false"
        );
        assert_eq!(commits(&out.ledger), vec![(3, 3)], "keep = 1 + k = 3");
    }

    #[test]
    fn dspark_turn_budget_exact_fit_no_mid_block_cut() {
        // With the over-return contract enforced, a compliant cycle emits at
        // most `l_cap + 1 <= remaining` tokens, so a mid-block BUDGET cut is
        // arithmetically unreachable (the clamp's budget arm is defensive).
        // The tightest compliant case lands EXACTLY on the budget: the cycle
        // completes uncut (full keep, eval_boundary fired) and the run exits
        // "length" at the next loop top.
        let mut backend =
            MockDsparkBackend::greedy(16, vec![CycleScript::greedy(vec![4, 5], vec![4, 5, 6])]);
        let mut p = greedy_params();
        p.max_new_tokens = 4; // seed + l_cap(2) drafts + boundary = exactly 4
        let out = drive_turn(&mut backend, p, 3, 15, 2);

        assert_eq!(
            out.generated,
            vec![3, 4, 5, 6],
            "exact fit: every cycle token emitted, no clamp cut"
        );
        assert_eq!(out.finish_reason, "length");
        assert!(
            !out.last_in_cache,
            "clean length exit lands on the unverified boundary token"
        );
        assert_eq!(
            commits(&out.ledger),
            vec![(3, 3)],
            "full keep — no clamp cut"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::EvalBoundary { .. })),
            1,
            "the cycle completed (no mid-block stop) before the loop-top length exit"
        );
    }

    #[test]
    fn dspark_turn_overlong_proposal_is_rejected() {
        // propose returns 3 drafts for a cap of 2 — the engine must hard-
        // error at the proposal boundary, BEFORE verify writes any
        // target-cache slot (the stop-clamp runs after verify and could not
        // protect the near-tail slot budget).
        let mut backend = MockDsparkBackend::greedy(
            16,
            vec![CycleScript::greedy(vec![4, 5, 6], vec![4, 5, 6, 7])],
        );
        let mut p = greedy_params();
        p.max_new_tokens = 8;
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0xD5_9A2B_C0DE);
        let raw = drive_turn_raw(&mut backend, p, 3, 15, 2, &mut rng);

        let err = match raw.result {
            Ok(_) => panic!("over-long proposal must be rejected"),
            Err(e) => e,
        };
        assert!(
            err.reason.contains("over-returned"),
            "error names the contract violation, got: {}",
            err.reason
        );
        assert_eq!(
            backend.ledger_snapshot(),
            vec![Call::Propose {
                anchor: 3,
                max_len: 2
            }],
            "hard error fires before verify — no target-cache slots written"
        );
        assert_eq!(raw.generated, vec![3], "only the seed was committed");
    }

    fn serial_penalized_accept(
        logits: &MxArray,
        drafts: &[i32],
        history: &[u32],
        p: &ChatParams,
    ) -> Result<(usize, u32)> {
        let mut history = history.to_vec();
        let vocab = logits.shape_at(2)?;
        for i in 0..=drafts.len() {
            let row = logits
                .slice(&[0, i as i64, 0], &[1, i as i64 + 1, vocab])?
                .squeeze(Some(&[0, 1]))?;
            let decision = apply_all_penalties(row, &history, p)?.argmax(0, None)?;
            decision.eval();
            let token = decision.item_at_int32(0)?;
            if drafts.get(i) != Some(&token) {
                return Ok((i, token as u32));
            }
            history.push(token as u32);
        }
        unreachable!()
    }

    #[test]
    fn grouped_penalized_accept_matches_sequential_at_every_rejection_frontier() {
        let history = [1, 2, 1, 3, 4, 1];
        for context in [1, 2, 3, 20] {
            let mut p = greedy_params();
            p.repetition_penalty = 1.4;
            p.presence_penalty = 0.3;
            p.frequency_penalty = 0.2;
            p.repetition_context_size = context;
            p.presence_context_size = context;
            p.frequency_context_size = context;
            for len in 0..=5 {
                let logits = MxArray::from_float32(
                    &(0..(len + 1) * 16)
                        .map(|i| ((i * 13) % 23) as f32 / 7.0 - 1.0)
                        .collect::<Vec<_>>(),
                    &[1, len as i64 + 1, 16],
                )
                .unwrap();
                let mut drafts = Vec::new();
                for _ in 0..len {
                    let (_, next) =
                        serial_penalized_accept(&logits, &drafts, &history, &p).unwrap();
                    drafts.push(next as i32);
                }
                for rejection in 0..=len {
                    let mut proposal = drafts.clone();
                    if rejection < len {
                        proposal[rejection] = (proposal[rejection] + 1) % 16;
                    }
                    let expected =
                        serial_penalized_accept(&logits, &proposal, &history, &p).unwrap();
                    assert_eq!(expected.0, rejection);
                    assert_eq!(
                        penalized_greedy_accept_for_test(&logits, &proposal, &history, &p).unwrap(),
                        expected,
                        "context={context}, len={len}, rejection={rejection}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "manual control-flow microbenchmark; run in release with --nocapture"]
    fn benchmark_penalized_accept_completion() {
        use std::time::Instant;
        const VOCAB: i64 = 32_000;
        let mut p = greedy_params();
        p.repetition_penalty = 1.2;
        p.repetition_context_size = 256;
        let history: Vec<u32> = (0..256).collect();
        for len in [1, 3, 7] {
            let logits = MxArray::from_float32(
                &(0..(len + 1) * VOCAB as usize)
                    .map(|i| ((i * 13) % 193) as f32 / 71.0)
                    .collect::<Vec<_>>(),
                &[1, len as i64 + 1, VOCAB],
            )
            .unwrap();
            logits.eval();
            let mut drafts = Vec::new();
            for _ in 0..len {
                drafts.push(
                    serial_penalized_accept(&logits, &drafts, &history, &p)
                        .unwrap()
                        .1 as i32,
                );
            }
            for reject_first in [false, true] {
                let mut proposal = drafts.clone();
                if reject_first {
                    proposal[0] = (proposal[0] + 1) % VOCAB as i32;
                }
                let mut times = [Vec::new(), Vec::new()];
                for round in 0..8 {
                    for mode in [round % 2, 1 - round % 2] {
                        let start = Instant::now();
                        for _ in 0..100 {
                            let out = if mode == 0 {
                                serial_penalized_accept(&logits, &proposal, &history, &p)
                            } else {
                                penalized_greedy_accept_for_test(&logits, &proposal, &history, &p)
                            };
                            std::hint::black_box(out.unwrap());
                        }
                        if round > 0 {
                            times[mode].push(start.elapsed().as_secs_f64() * 10_000.0);
                        }
                    }
                }
                for t in &mut times {
                    t.sort_by(f64::total_cmp);
                }
                println!(
                    "ACCEPT_BENCH drafts={len} reject_first={reject_first} serial_us={:.2} grouped_us={:.2} speedup={:.3}",
                    times[0][3],
                    times[1][3],
                    times[0][3] / times[1][3]
                );
            }
        }
    }

    #[test]
    fn dspark_turn_greedy_with_penalties_penalized_argmax_no_dists_no_rng() {
        // T=0 + repetition_penalty 2.0: valid params must run the
        // penalized-greedy arm — EMPTY draft_dists are accepted (the trait
        // ships no dists at greedy temperature), the accept decision follows
        // the PENALIZED argmax, and zero RNG draws are consumed.
        //
        // Row 0 (anchor 3, history [3]): raw argmax is 3 (10.0), but 3 is in
        // history → 10/2 = 5 < 9.0 at token 4 → penalized argmax 4 == draft
        // 4 → ACCEPT (a raw-argmax accept would reject here — this pins the
        // penalty actually driving the decision).
        // Row 1 (boundary, extended history [3, 4]): raw argmax 4 (10.0)
        // penalized to 5 < 8.0 at token 6 → boundary 6.
        let mut row0 = vec![0.0f32; 16];
        row0[3] = 10.0;
        row0[4] = 9.0;
        let mut row1 = vec![0.0f32; 16];
        row1[4] = 10.0;
        row1[6] = 8.0;
        let mut backend =
            MockDsparkBackend::greedy(16, vec![CycleScript::with_rows(vec![4], vec![row0, row1])]);
        let mut p = greedy_params();
        p.max_new_tokens = 3; // seed + 1 draft + boundary; l_cap = 1
        p.repetition_penalty = 2.0;
        p.repetition_context_size = 20;

        let draws = Rc::new(Cell::new(0usize));
        let mut rng = CountingRng {
            inner: <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0xD5_9A2B_C0DE),
            draws: Rc::clone(&draws),
        };
        let raw = drive_turn_raw(&mut backend, p, 3, 15, 2, &mut rng);
        let outcome = raw
            .result
            .unwrap_or_else(|e| panic!("penalized-greedy turn failed: {}", e.reason));

        assert_eq!(
            raw.generated,
            vec![3, 4, 6],
            "acceptance and boundary follow the PENALIZED argmax"
        );
        assert_eq!(raw.finish_reason, "length");
        assert!(!outcome.last_in_cache, "run ends on the boundary token");
        let ledger = backend.ledger_snapshot();
        assert_eq!(
            ledger.first(),
            Some(&Call::Propose {
                anchor: 3,
                max_len: 1
            }),
            "near-tail cap still applies on the penalized-greedy arm"
        );
        assert_eq!(commits(&ledger), vec![(2, 2)], "keep = 1 + k = 2");
        assert_eq!(
            raw.acceptance.map(|(mean, _, cycles)| (mean, cycles)),
            Some((1.0, 1)),
            "record_mtp_cycle(1, 1) for the penalized-greedy cycle"
        );
        assert_eq!(
            draws.get(),
            0,
            "greedy temperature must not consume RNG, even with active penalties"
        );
    }

    #[test]
    fn dspark_turn_repetition_clamp_mid_block() {
        // max_consecutive_tokens = 3: the third consecutive 9 trips the
        // cutoff mid-block. accepted = [9,9,9,9] (drafts [9,9,9] all
        // "accepted", bonus 9); the clamp cuts INCLUSIVE at the third 9 →
        // emit 3, reason "repetition". AR-parity: the tripping token is an
        // in-cycle stop token — its slot is excluded → keep = 1 + 2 = 3,
        // total 4, last_in_cache FALSE.
        let mut backend = MockDsparkBackend::greedy(
            16,
            vec![CycleScript::greedy(vec![9, 9, 9], vec![9, 9, 9, 9])],
        );
        let mut p = greedy_params();
        p.mtp_depth = 3;
        p.max_consecutive_tokens = 3;
        let out = drive_turn(&mut backend, p, 3, 15, 3);

        assert_eq!(out.generated, vec![3, 9, 9, 9]);
        assert_eq!(out.finish_reason, "repetition");
        assert!(
            !out.last_in_cache,
            "repetition tripped on an accepted draft — the tripping token's \
             slot is excluded (AR-parity) so the save drops it"
        );
        assert_eq!(commits(&out.ledger), vec![(3, 4)]);
    }

    // ---- 3. L_cap math -----------------------------------------------------

    #[test]
    fn dspark_turn_remaining_one_degenerate_ar_cycle() {
        // Budget 2: after the seed, remaining == 1 → l_cap == 0 → NO
        // propose; verify runs with the 1-token [anchor] slice, boundary =
        // argmax(row 0), commit(keep 1, total 1), and NO record_mtp_cycle.
        let mut backend = MockDsparkBackend::greedy(16, vec![CycleScript::greedy(vec![], vec![8])]);
        let mut p = greedy_params();
        p.max_new_tokens = 2;
        let out = drive_turn(&mut backend, p, 3, 15, 2);

        assert_eq!(
            out.generated,
            vec![3, 8],
            "seed + single AR-through-verify token"
        );
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            out.ledger,
            vec![
                Call::Verify { ids: vec![3] },
                Call::Commit { keep: 1, total: 1 },
                Call::EvalBoundary { token: 8 },
            ],
            "degenerate cycle: no propose, verify([anchor]) only"
        );
        assert!(
            out.acceptance.is_none(),
            "L == 0 cycles are plain AR steps — record_mtp_cycle must NOT run"
        );
        assert!(
            !out.last_in_cache,
            "the degenerate cycle's emitted token is its boundary — no K/V"
        );
    }

    #[test]
    fn dspark_turn_sampled_remaining_one_degenerate_ar_cycle() {
        // Sampled decoding uses the same zero-draft AR-through-verify cycle.
        // With no drafted token both proposal distribution vectors are empty;
        // that is valid and must sample row 0 rather than failing the
        // dense-vs-sparse exclusivity check.
        let mut backend =
            MockDsparkBackend::sampled(16, vec![CycleScript::greedy(Vec::new(), vec![8])]);
        let mut p = dense_params();
        p.max_new_tokens = 2;
        let out = drive_turn(&mut backend, p, 3, 15, 2);

        assert_eq!(out.generated, vec![3, 8]);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            out.ledger,
            vec![
                Call::Verify { ids: vec![3] },
                Call::Commit { keep: 1, total: 1 },
                Call::EvalBoundary { token: 8 },
            ]
        );
        assert!(out.acceptance.is_none());
        assert!(!out.last_in_cache);
    }

    #[test]
    fn dspark_turn_depth_and_block_size_cap_propose_max_len() {
        // mtp_depth 1 < block_size 4 → propose asked for max_len 1.
        let mut backend =
            MockDsparkBackend::greedy(16, vec![CycleScript::greedy(vec![4], vec![4, 5])]);
        let mut p = greedy_params();
        p.max_new_tokens = 3;
        p.mtp_depth = 1;
        let out = drive_turn(&mut backend, p, 3, 15, 4);
        assert_eq!(
            out.ledger.first(),
            Some(&Call::Propose {
                anchor: 3,
                max_len: 1
            }),
            "mtp_depth < block_size caps the proposal request"
        );

        // block_size 1 < mtp_depth 4 → also max_len 1.
        let mut backend =
            MockDsparkBackend::greedy(16, vec![CycleScript::greedy(vec![4], vec![4, 5])]);
        let mut p = greedy_params();
        p.max_new_tokens = 3;
        p.mtp_depth = 4;
        let out = drive_turn(&mut backend, p, 3, 15, 1);
        assert_eq!(
            out.ledger.first(),
            Some(&Call::Propose {
                anchor: 3,
                max_len: 1
            }),
            "block_size < mtp_depth caps the proposal request"
        );
    }

    // ---- 6. streaming -------------------------------------------------------

    /// Recording sink — collects every chunk the loop emits.
    struct RecSink {
        chunks: Mutex<Vec<ChatStreamChunk>>,
    }

    impl ChunkSink for RecSink {
        fn send(&self, chunk: Result<ChatStreamChunk>) {
            if let (Ok(c), Ok(mut v)) = (chunk, self.chunks.lock()) {
                v.push(c);
            }
        }
    }

    /// Word-level tokenizer over a tiny fixed vocab (ids 0..=6) so the
    /// DecodeStream produces deterministic per-token text — same fixture as
    /// the `run_decode_loop` streaming tests.
    fn tiny_tokenizer() -> mlx_tokenizer::Tokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "t0": 0,
                    "t1": 1,
                    "end": 2,
                    "c3": 3,
                    "c4": 4,
                    "eos": 5,
                    "<unk>": 6
                },
                "unk_token": "<unk>"
            }
        }"#;
        mlx_tokenizer::Tokenizer::from_bytes(json.as_bytes())
            .unwrap_or_else(|e| panic!("tiny tokenizer build failed: {e}"))
    }

    struct StreamOut {
        generated: Vec<u32>,
        finish_reason: String,
        last_in_cache: bool,
        chunks: Vec<String>,
        ledger: Vec<Call>,
        /// Bytes of `decode(generated)` covered by the step-streamed chunks —
        /// the whole-turn residual flush emits exactly
        /// `decode(generated)[streamed_text_len..]` after the loop returns.
        streamed_text_len: usize,
    }

    /// Drive the STREAMING turn over the scripted backend. `pre_cancelled`
    /// sets the cancel flag before the turn starts; the backend's
    /// `cancel_on_verify` can flip it mid-cycle instead.
    fn drive_streaming_turn_with_emitter(
        backend: &mut MockDsparkBackend,
        params: ChatParams,
        first_token: u32,
        eos_id: u32,
        block_size: usize,
        cancelled: Arc<AtomicBool>,
        emitter: &mut dyn mlx_core::engine::backend::StreamEmitter,
        turn_token_observer: Option<Box<dyn TurnTokenObserver>>,
    ) -> StreamOut {
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut profiler = DecodeProfiler::new("dspark_stream_test", "test");
        let mut generated: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<Instant> = None;
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0xD5_9A2B_C0DE);
        let y = MxArray::from_int32(&[first_token as i32], &[1])
            .unwrap_or_else(|e| panic!("y construction: {}", e.reason));
        let generation_stream = Stream::generation();
        let max_new_tokens = params.max_new_tokens;

        let tokenizer = tiny_tokenizer();
        let mut decode_stream =
            mlx_core::tokenizer::Qwen3DecodeStream::Hf(tokenizer.decode_stream(true));
        let sink = RecSink {
            chunks: Mutex::new(Vec::new()),
        };
        let mut streamed_text_len = 0usize;
        let mut last_is_reasoning = false;
        let outcome = run_dspark_turn(
            backend,
            &mut rng,
            DsparkTurnArgs {
                y,
                block_size,
                params: &params,
                reasoning_tracker: &mut tracker,
                thinking: None,
                profiler: &mut profiler,
                max_new_tokens,
                eos_id,
                generated_tokens: &mut generated,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                // The streaming drive exercises the StreamingCtx polls in
                // isolation — production (`run_paged_dspark_turn`, gemma4
                // `flat_draft_chat_turn`) also wires the same flag here.
                cancel_flag: None,
                turn_token_observer,
            },
            Some(StreamingCtx {
                callback: &sink,
                cancelled: &cancelled,
                decode_stream: &mut decode_stream,
                tokenizer: (&tokenizer).into(),
                streamed_text_len: &mut streamed_text_len,
                last_is_reasoning: &mut last_is_reasoning,
                emitter,
            }),
        )
        .unwrap_or_else(|e| panic!("run_dspark_turn (streaming) failed: {}", e.reason));

        let chunks = sink
            .chunks
            .lock()
            .unwrap_or_else(|e| panic!("sink poisoned: {e}"))
            .iter()
            .map(|c| c.text.clone())
            .collect();

        StreamOut {
            generated,
            finish_reason,
            last_in_cache: outcome.last_in_cache,
            chunks,
            ledger: backend.ledger_snapshot(),
            streamed_text_len,
        }
    }

    fn drive_streaming_turn(
        backend: &mut MockDsparkBackend,
        params: ChatParams,
        first_token: u32,
        eos_id: u32,
        block_size: usize,
        cancelled: Arc<AtomicBool>,
    ) -> StreamOut {
        let mut emitter = DefaultStreamEmitter;
        drive_streaming_turn_with_emitter(
            backend,
            params,
            first_token,
            eos_id,
            block_size,
            cancelled,
            &mut emitter,
            None,
        )
    }

    /// The residual the whole-turn core's post-loop flush would emit:
    /// `decode(generated)[streamed_text_len..]` — the platform-wide
    /// streaming contract (engine/decode.rs cancel-snapshot comment) is
    /// that step chunks + this residual reconstruct EXACTLY
    /// `decode(generated_tokens)`, on cancelled turns included.
    fn residual_of(out: &StreamOut) -> String {
        let full = tiny_tokenizer()
            .decode(&out.generated, true)
            .unwrap_or_else(|e| panic!("decode failed: {e}"));
        assert!(
            out.streamed_text_len <= full.len(),
            "streamed_text_len {} ran past decode(generated) ({} bytes)",
            out.streamed_text_len,
            full.len()
        );
        full[out.streamed_text_len..].to_string()
    }

    #[test]
    fn dspark_turn_streaming_chunks_match_sync_emission() {
        // Same script sync vs streaming: identical committed tokens, and the
        // chunk concatenation equals the full detokenization of the sync run.
        let script = vec![CycleScript::greedy(vec![1, 3], vec![1, 3, 4])];
        let params = || {
            let mut p = greedy_params();
            p.max_new_tokens = 4;
            p
        };

        let mut sync_backend = MockDsparkBackend::greedy(7, script.clone());
        let sync = drive_turn(&mut sync_backend, params(), 0, 5, 2);

        let mut stream_backend = MockDsparkBackend::greedy(7, script);
        let streamed = drive_streaming_turn(
            &mut stream_backend,
            params(),
            0,
            5,
            2,
            Arc::new(AtomicBool::new(false)),
        );

        assert_eq!(streamed.generated, sync.generated);
        assert_eq!(streamed.finish_reason, sync.finish_reason);
        assert_eq!(streamed.generated, vec![0, 1, 3, 4]);

        let concat: String = streamed.chunks.concat();
        let full_text = tiny_tokenizer()
            .decode(&sync.generated, true)
            .unwrap_or_else(|e| panic!("decode failed: {e}"));
        assert_eq!(
            concat, full_text,
            "streamed chunk concatenation must equal the sync emission's text"
        );
        assert_eq!(
            residual_of(&streamed),
            "",
            "an uncancelled turn leaves nothing for the residual flush"
        );
    }

    struct StoppingObserver {
        stop_id: u32,
    }

    impl TurnTokenObserver for StoppingObserver {
        fn observe_token_id(&mut self, token_id: u32) -> bool {
            token_id == self.stop_id
        }
    }

    #[test]
    fn dspark_streaming_observer_stop_clamps_before_commit() {
        let mut backend =
            MockDsparkBackend::greedy(7, vec![CycleScript::greedy(vec![1, 3], vec![1, 3, 4])]);
        let mut emitter = DefaultStreamEmitter;
        let out = drive_streaming_turn_with_emitter(
            &mut backend,
            greedy_params(),
            0,
            5,
            2,
            Arc::new(AtomicBool::new(false)),
            &mut emitter,
            Some(Box::new(StoppingObserver { stop_id: 3 })),
        );

        assert_eq!(out.generated, vec![0, 1, 3]);
        assert_eq!(out.finish_reason, "stop");
        assert!(!out.last_in_cache, "the stopping token is not persisted");
        assert_eq!(out.chunks, vec!["t0", " t1", " c3"]);
        assert_eq!(commits(&out.ledger), vec![(2, 3)]);
        assert_eq!(
            count(&out.ledger, |call| matches!(
                call,
                Call::EvalBoundary { .. }
            )),
            0,
            "no next speculative cycle is scheduled"
        );
    }

    #[test]
    fn dspark_sync_observer_stop_clamps_before_commit() {
        let mut backend =
            MockDsparkBackend::greedy(7, vec![CycleScript::greedy(vec![1, 3], vec![1, 3, 4])]);
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0xD5_9A2B_C0DE);
        let raw = drive_turn_raw_with_cancel(
            &mut backend,
            greedy_params(),
            0,
            5,
            2,
            &mut rng,
            None,
            Some(Box::new(StoppingObserver { stop_id: 3 })),
        );
        let outcome = raw
            .result
            .unwrap_or_else(|e| panic!("run_dspark_turn failed: {}", e.reason));

        assert_eq!(raw.generated, vec![0, 1, 3]);
        assert_eq!(raw.finish_reason, "stop");
        assert!(
            !outcome.last_in_cache,
            "the stopping token is not persisted"
        );
        assert_eq!(commits(&backend.ledger_snapshot()), vec![(2, 3)]);
    }

    #[test]
    fn dspark_turn_streaming_cancel_at_cycle_boundary() {
        // Cancel set BEFORE the turn: the initial seed is committed but not
        // streamed (mtp_turn parity: skip, no break), then the loop-top
        // cancel check exits "cancelled" before any propose/verify.
        let mut backend =
            MockDsparkBackend::greedy(7, vec![CycleScript::greedy(vec![1, 3], vec![1, 3, 4])]);
        let out = drive_streaming_turn(
            &mut backend,
            greedy_params(),
            0,
            5,
            2,
            Arc::new(AtomicBool::new(true)),
        );

        assert_eq!(
            out.generated,
            vec![0],
            "only the pre-sampled seed is committed"
        );
        assert_eq!(out.finish_reason, "cancelled");
        assert!(!out.last_in_cache, "the unverified seed has no K/V");
        assert!(
            out.chunks.is_empty(),
            "cancelled before any chunk was streamed"
        );
        assert_eq!(
            residual_of(&out),
            "t0",
            "the whole-turn residual flush delivers the committed-but-unstreamed \
             seed's text (mtp initial-arm parity: total streamed == decode(generated))"
        );
        assert!(
            out.ledger.is_empty(),
            "cancel at the cycle boundary: no propose/verify/commit ran"
        );
    }

    #[test]
    fn dspark_turn_streaming_cancel_in_clamp_commits_exactly_once() {
        // Cancel flips DURING the first verify (after the loop-top check).
        // The clamp observes it after the first accepted token: emit 1,
        // reason "cancelled". AR-parity: the cancel-observed token is an
        // in-cycle stop token — its slot is excluded → commit(keep = 1,
        // total 3) — commit still happens EXACTLY once and the cancel token
        // is emitted (in `generated`) but NOT streamed and NOT persisted
        // (mtp emit-arm parity + AR drop-last).
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut backend =
            MockDsparkBackend::greedy(7, vec![CycleScript::greedy(vec![1, 3], vec![1, 3, 4])]);
        backend.cancel_on_verify = Some((0, Arc::clone(&cancelled)));
        let out = drive_streaming_turn(&mut backend, greedy_params(), 0, 5, 2, cancelled);

        assert_eq!(
            out.generated,
            vec![0, 1],
            "seed + the one token emitted before the clamp saw the cancel"
        );
        assert_eq!(out.finish_reason, "cancelled");
        assert!(
            !out.last_in_cache,
            "the cancel token's slot is excluded from keep (AR-parity)"
        );
        assert_eq!(
            out.chunks,
            vec![String::from("t0")],
            "the cancel-observed token is committed but not streamed"
        );
        // Residual contract (AR/MTP parity): the whole-turn flush emits
        // decode(generated)[streamed_text_len..]; on a cancel cut that
        // suffix is EXACTLY the single cancel-observed token's text —
        // never more (no other suppressed tokens can hide behind it), so
        // step chunks + residual reconstruct decode(generated), the same
        // total the AR loop's documented origin/main cancel semantics
        // produce (engine/decode.rs cancel-snapshot comment).
        assert_eq!(
            residual_of(&out),
            " t1",
            "the unstreamed suffix must be exactly the cancel-observed token's text"
        );
        assert_eq!(
            commits(&out.ledger),
            vec![(1, 3)],
            "commit-exactly-once with the clamped, stop-excluded keep"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::EvalBoundary { .. })),
            0,
            "cancel stop breaks before scheduling a next anchor"
        );
    }

    #[test]
    fn dspark_turn_sync_preset_cancel_stops_before_any_cycle() {
        // H2: a NON-streaming turn (streaming ctx None) whose cancel flag is
        // already set at loop entry — the ungated pre-cycle poll must exit
        // "cancelled" after the seed, before ANY propose/verify/commit.
        // Catches the mutation that re-gates the pre-cycle poll on
        // `streaming.is_some()` (the pre-fix behavior): under it this turn
        // runs speculative cycles to the length budget.
        let cancel = Arc::new(AtomicBool::new(true));
        let mut backend =
            MockDsparkBackend::greedy(7, vec![CycleScript::greedy(vec![1, 3], vec![1, 3, 4])]);
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0xD5_9A2B_C0DE);
        let raw = drive_turn_raw_with_cancel(
            &mut backend,
            greedy_params(),
            0,
            5,
            2,
            &mut rng,
            Some(cancel.as_ref()),
            None,
        );
        let outcome = raw
            .result
            .unwrap_or_else(|e| panic!("run_dspark_turn failed: {}", e.reason));

        assert_eq!(raw.finish_reason, "cancelled");
        assert_eq!(raw.generated, vec![0], "only the prefill seed commits");
        assert!(!outcome.last_in_cache, "the unverified seed has no K/V");
        assert!(
            backend.ledger_snapshot().is_empty(),
            "cancel at the cycle boundary: no propose/verify/commit ran"
        );
    }

    #[test]
    fn dspark_turn_sync_cancel_in_clamp_commits_exactly_once() {
        // H2 sync twin of `dspark_turn_streaming_cancel_in_clamp_commits_
        // exactly_once`: the flag flips DURING the first verify (after the
        // pre-cycle check), the streaming ctx is None, and the flag rides
        // ONLY `DsparkTurnArgs.cancel_flag`. The ungated stop-clamp poll —
        // the SAME snapshot point the streaming twin polls — must observe it
        // after the first accepted token: emit 1, reason "cancelled",
        // AR-parity slot exclusion → commit(keep = 1, total 3), exactly
        // once. Catches the mutation that re-gates the clamp poll on the
        // streaming ctx: under it the whole cycle emits and the turn ends
        // "length" with a (3, 3) commit.
        let cancel = Arc::new(AtomicBool::new(false));
        let mut backend =
            MockDsparkBackend::greedy(7, vec![CycleScript::greedy(vec![1, 3], vec![1, 3, 4])]);
        backend.cancel_on_verify = Some((0, Arc::clone(&cancel)));
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0xD5_9A2B_C0DE);
        let raw = drive_turn_raw_with_cancel(
            &mut backend,
            greedy_params(),
            0,
            5,
            2,
            &mut rng,
            Some(cancel.as_ref()),
            None,
        );
        let outcome = raw
            .result
            .unwrap_or_else(|e| panic!("run_dspark_turn failed: {}", e.reason));
        let ledger = backend.ledger_snapshot();

        assert_eq!(raw.finish_reason, "cancelled");
        assert_eq!(
            raw.generated,
            vec![0, 1],
            "seed + the one token emitted before the clamp saw the cancel"
        );
        assert!(
            !outcome.last_in_cache,
            "the cancel token's slot is excluded from keep (AR-parity)"
        );
        assert_eq!(
            commits(&ledger),
            vec![(1, 3)],
            "commit-exactly-once with the clamped, stop-excluded keep"
        );
        assert_eq!(
            count(&ledger, |c| matches!(c, Call::EvalBoundary { .. })),
            0,
            "cancel stop breaks before scheduling a next anchor"
        );
    }

    // ---- 7. sampled path ----------------------------------------------------

    #[test]
    fn dspark_turn_sampled_all_accept_and_bonus() {
        // T=1.0 with exact one-hot rows: drafts [4,5] with proposal dists
        // one-hot at 4/5 and verify rows one-hot at [4,5,6] → both accept
        // with ratio exactly 1.0, bonus sample from row 2 is 6
        // (deterministic by construction). keep = 1 + min(3, 2) = 3.
        let mut backend = MockDsparkBackend::sampled(
            16,
            vec![CycleScript {
                draft_ids: vec![4, 5],
                draft_dists: vec![one_hot(16, 4), one_hot(16, 5)],
                verify_argmax: vec![4, 5, 6],
                verify_rows: None,
            }],
        );
        let mut p = dense_params();
        p.max_new_tokens = 4;
        let out = drive_turn(&mut backend, p, 3, 15, 2);

        assert_eq!(
            out.generated,
            vec![3, 4, 5, 6],
            "all-accept emits both drafts + the bonus boundary"
        );
        assert_eq!(out.finish_reason, "length");
        assert_eq!(commits(&out.ledger), vec![(3, 3)]);
        let (mean, _, cycles) = out.acceptance.expect("one sampled cycle recorded");
        assert!((mean - 2.0).abs() < 1e-9, "k == 2 accepted drafts");
        assert_eq!(cycles, 1);
    }

    #[test]
    fn dspark_turn_sampled_first_position_reject_residual_boundary() {
        // T=1.0: draft 4 proposed from a one-hot-at-4 dist, but the verify
        // row 0 puts ALL target mass on 9 → p_t[4] == 0 → deterministic
        // reject; the residual (p - q)+ is one-hot at 9, so the boundary is
        // 9. k = 0, keep = 1 + min(1, 0) = 1, total = 1 + L = 3. The
        // residual doubles as the EOS so the turn ends on this cycle.
        let mut backend = MockDsparkBackend::sampled(
            16,
            vec![CycleScript {
                draft_ids: vec![4, 5],
                draft_dists: vec![one_hot(16, 4), one_hot(16, 5)],
                verify_argmax: vec![9, 0, 0],
                verify_rows: None,
            }],
        );
        let p = dense_params();
        let out = drive_turn(&mut backend, p, 3, 9, 2);

        assert_eq!(
            out.generated,
            vec![3, 9],
            "first-position reject emits only the residual boundary"
        );
        assert_eq!(out.finish_reason, "stop");
        assert!(!out.last_in_cache, "the residual boundary has no K/V");
        assert_eq!(commits(&out.ledger), vec![(1, 3)]);
        let (mean, _, cycles) = out.acceptance.expect("cycle recorded with k = 0");
        assert!(mean.abs() < 1e-9, "zero accepted drafts");
        assert_eq!(cycles, 1);
    }

    #[test]
    fn submit_greedy_lane_matches_accept_dspark_proposal_with_penalties_and_cuts() {
        use rand::SeedableRng;
        let vocab = 16i64;
        let logits_vals: Vec<f32> = (0..(4 * vocab as usize))
            .map(|idx| {
                let row = idx / vocab as usize;
                let col = idx % vocab as usize;
                let peak = (row * 3 + 2) % vocab as usize;
                if col == peak {
                    6.0
                } else if col == (peak + 1) % vocab as usize {
                    5.5
                } else {
                    0.1 * col as f32
                }
            })
            .collect();
        let logits = MxArray::from_float32(&logits_vals, &[1, 4, vocab]).unwrap();
        let drafts = vec![2i32, 5, 9];
        let hist = vec![2u32, 5, 5];

        let unpenalized = greedy_params();
        let mut penalized = greedy_params();
        penalized.repetition_penalty = 1.6;
        penalized.repetition_context_size = 64;
        penalized.presence_penalty = 0.5;
        penalized.presence_context_size = 64;
        penalized.frequency_penalty = 0.3;
        penalized.frequency_context_size = 64;

        let tracker_cut = ReasoningTracker::new(true, Some(1), &[13, 14]);
        let cut = tracker_cut.thinking_cut();

        // Batch 4 greedy lanes (unpenalized/penalized x no-cut/cut) in ONE eval.
        let cases = [
            (&unpenalized, None),
            (&penalized, None),
            (&unpenalized, cut.as_ref()),
            (&penalized, cut.as_ref()),
        ];
        let mut proposals: Vec<DsparkProposal> = cases
            .iter()
            .map(|_| DsparkProposal {
                draft_ids: drafts.clone(),
                device_draft_ids: None,
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            })
            .collect();
        let lanes: Vec<_> = cases
            .iter()
            .zip(&proposals)
            .map(|((params, _), prop)| submit_greedy_lane(&logits, prop, &hist, params).unwrap())
            .collect();
        let mut roots = Vec::new();
        for lane in &lanes {
            lane.push_eval_arrays(&mut roots);
        }
        MxArray::eval_arrays_with_context(&roots, "test_batch_greedy_lanes").unwrap();

        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for ((lane, prop), (params, cut_opt)) in lanes
            .into_iter()
            .zip(proposals.iter_mut())
            .zip(cases.iter())
        {
            let got = lane.accept(prop, *cut_opt).unwrap();
            let mut ref_prop = DsparkProposal {
                draft_ids: drafts.clone(),
                device_draft_ids: None,
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            };
            let expected =
                accept_dspark_proposal(&logits, &mut ref_prop, &hist, params, &mut rng, *cut_opt)
                    .unwrap();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn submit_dense_sampled_lane_handles_dense_sparse_penalized_zero_draft_and_cuts() {
        use rand::SeedableRng;
        let vocab = 80usize; // > 64 to exercise sparse draft support wider than SAMPLED_ROWS_MAX_CANDIDATES
        let draft_len = 3usize;
        let mut logit_vals = vec![0.0f32; (draft_len + 1) * vocab];
        for row in 0..=draft_len {
            for col in 0..vocab {
                let favored = match col {
                    0..=3 => 2.5 - 0.3 * col as f32 + 0.1 * row as f32,
                    4..=7 => 1.2,
                    _ => -2.0,
                };
                logit_vals[row * vocab + col] = favored;
            }
        }
        let logits =
            MxArray::from_float32(&logit_vals, &[1, (draft_len + 1) as i64, vocab as i64]).unwrap();

        let mut dense_p = dense_params();
        dense_p.sampling_config = Some(SamplingConfig {
            temperature: Some(0.8),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        });
        let mut pen_p = dense_p.clone();
        pen_p.repetition_penalty = 1.25;
        pen_p.repetition_context_size = 64;
        pen_p.presence_penalty = 0.2;
        pen_p.presence_context_size = 64;
        pen_p.frequency_penalty = 0.15;
        pen_p.frequency_context_size = 64;

        // Build dense proposal dists (uniform over 0..8) and ragged sparse dists (68, 3, 70 candidates).
        let mut dense_q = vec![0.0f32; vocab];
        for slot in dense_q.iter_mut().take(8) {
            *slot = 1.0 / 8.0;
        }
        let q_arr = MxArray::from_float32(&dense_q, &[vocab as i64]).unwrap();
        let make_sparse = |width: usize| {
            let ids: Vec<i32> = (0..width as i32).collect();
            let probs = vec![1.0 / width as f64; width];
            mlx_core::sampling::SparseDistribution::from_parts(ids, probs, vocab).unwrap()
        };
        let sparse_dists = vec![make_sparse(68), make_sparse(3), make_sparse(70)];
        let hist = vec![0u32, 1, 1];

        let mut prop_dense = DsparkProposal {
            draft_ids: vec![0, 1, 2],
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: vec![q_arr.clone(), q_arr.clone(), q_arr.clone()],
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };
        let mut prop_sparse_pen = DsparkProposal {
            draft_ids: vec![0, 2, 5],
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: Vec::new(),
            draft_sparse_dists: sparse_dists.clone(),
            keep_probabilities: None,
        };
        let mut prop_zero = DsparkProposal {
            draft_ids: Vec::new(),
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: Vec::new(),
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };
        let logits_zero = logits.slice(&[0, 0, 0], &[1, 1, vocab as i64]).unwrap();

        // Mid-block cut (forces rows 1..=2) and all-forced cut (forces rows 0..=3).
        let mid_cut = ReasoningTracker::new(true, Some(1), &[40, 41]).thinking_cut();
        let all_cut = ReasoningTracker::new(true, Some(0), &[40, 41, 42, 43]).thinking_cut();
        let mut prop_mid_cut = DsparkProposal {
            draft_ids: vec![0, 40, 41],
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: vec![q_arr.clone(), q_arr.clone(), q_arr.clone()],
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };
        let mut prop_all_cut = DsparkProposal {
            draft_ids: vec![40, 41, 42],
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: vec![q_arr.clone(), q_arr.clone(), q_arr.clone()],
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };

        // Queue ALL 5 heterogeneous lanes lazily and execute ONE eval.
        let mut rng_a = rand::rngs::StdRng::seed_from_u64(12345);
        let mut rng_b = rand::rngs::StdRng::seed_from_u64(12345);
        let l0 = submit_dense_sampled_lane(&logits, &prop_dense, &[], &dense_p, &mut rng_a, None)
            .unwrap();
        let l1 =
            submit_dense_sampled_lane(&logits, &prop_sparse_pen, &hist, &pen_p, &mut rng_a, None)
                .unwrap();
        let l2 =
            submit_dense_sampled_lane(&logits_zero, &prop_zero, &hist, &pen_p, &mut rng_a, None)
                .unwrap();
        let l3 = submit_dense_sampled_lane(
            &logits,
            &prop_mid_cut,
            &hist,
            &pen_p,
            &mut rng_a,
            mid_cut.as_ref(),
        )
        .unwrap();
        let l4 = submit_dense_sampled_lane(
            &logits,
            &prop_all_cut,
            &hist,
            &pen_p,
            &mut rng_a,
            all_cut.as_ref(),
        )
        .unwrap();
        assert!(
            l4.force_logits.is_some(),
            "all-forced cut must retain verify logits dependency in the shared eval"
        );

        let mut roots = Vec::new();
        for lane in [&l0, &l1, &l2, &l3, &l4] {
            lane.push_eval_arrays(&mut roots);
        }
        MxArray::eval_arrays_with_context(&roots, "test_batch_dense_sampled_lanes").unwrap();

        let (k0, b0) = l0.accept(&mut prop_dense).unwrap();
        let (k1, b1) = l1.accept(&mut prop_sparse_pen).unwrap();
        let (k2, b2) = l2.accept(&mut prop_zero).unwrap();
        let (k3, b3) = l3.accept(&mut prop_mid_cut).unwrap();
        let (k4, b4) = l4.accept(&mut prop_all_cut).unwrap();
        assert!(k0 <= draft_len && (b0 as usize) < vocab);
        assert!(k1 <= draft_len && (b1 as usize) < vocab);
        assert_eq!(k2, 0);
        assert!((b2 as usize) < vocab);
        assert!(k3 <= draft_len && (b3 as usize) < vocab);
        // All 3 drafts matched forced [40, 41, 42] and bonus row is forced to 43.
        assert_eq!((k4, b4), (3, 43));

        // Deterministic replay with identical seed gives identical outcomes.
        let r0 = submit_dense_sampled_lane(&logits, &prop_dense, &[], &dense_p, &mut rng_b, None)
            .unwrap();
        let mut r_roots = Vec::new();
        r0.push_eval_arrays(&mut r_roots);
        MxArray::eval_arrays_with_context(&r_roots, "test_replay_dense_sampled").unwrap();
        assert_eq!(r0.accept(&mut prop_dense).unwrap(), (k0, b0));

        // Statistical distribution parity against accept_dspark_proposal on a 1-draft
        // problem where analytical target distribution is exact (Leviathan-Chen law).
        let v_small = 4usize;
        let small_logits =
            MxArray::from_float32(&[2.0, 1.0, 0.2, -0.5, 0.0, 0.0, 0.0, 0.0], &[1, 2, 4]).unwrap();
        let target_row0 = mlx_core::sampling::sampling_distribution(
            &small_logits
                .slice(&[0, 0, 0], &[1, 1, 4])
                .unwrap()
                .squeeze(Some(&[0, 1]))
                .unwrap(),
            dense_p.sampling_config,
        )
        .unwrap()
        .astype(mlx_core::array::DType::Float32)
        .unwrap();
        target_row0.eval();
        let expected_p: Vec<f64> = target_row0
            .to_float32()
            .unwrap()
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let q_small_vec = vec![0.1f32, 0.5, 0.3, 0.1];
        let q_small = MxArray::from_float32(&q_small_vec, &[4]).unwrap();

        let trials = 2_000usize;
        let mut counts_lazy = [0usize; 4];
        let mut counts_ref = [0usize; 4];
        let mut rng_lazy = rand::rngs::StdRng::seed_from_u64(0xCAFE);
        let mut rng_ref = rand::rngs::StdRng::seed_from_u64(0xBEEF);

        // Batch 100 trials per eval to keep the test fast.
        for _batch in 0..(trials / 100) {
            let mut batch_lanes = Vec::with_capacity(100);
            let mut batch_props = Vec::with_capacity(100);
            for _ in 0..100 {
                // Draw draft token from q_small.
                let u: f32 = rand::RngExt::random(&mut rng_lazy);
                let mut acc = 0.0f32;
                let mut draft = 3i32;
                for (tok, &prob) in q_small_vec.iter().enumerate() {
                    acc += prob;
                    if u < acc {
                        draft = tok as i32;
                        break;
                    }
                }
                let prop = DsparkProposal {
                    draft_ids: vec![draft],
                    device_draft_ids: None,
                    device_draft_sparse: None,
                    draft_dists: vec![q_small.clone()],
                    draft_sparse_dists: Vec::new(),
                    keep_probabilities: None,
                };
                let lane = submit_dense_sampled_lane(
                    &small_logits,
                    &prop,
                    &[],
                    &dense_p,
                    &mut rng_lazy,
                    None,
                )
                .unwrap();
                batch_lanes.push(lane);
                batch_props.push(prop);
            }
            let mut roots = Vec::new();
            for lane in &batch_lanes {
                lane.push_eval_arrays(&mut roots);
            }
            MxArray::eval_arrays_with_context(&roots, "test_distribution_parity").unwrap();
            for (lane, prop) in batch_lanes.into_iter().zip(batch_props.iter_mut()) {
                let (k, b) = lane.accept(prop).unwrap();
                let emitted_row0 = if k > 0 {
                    prop.draft_ids[0] as usize
                } else {
                    b as usize
                };
                counts_lazy[emitted_row0] += 1;
            }
        }
        for _ in 0..trials {
            let u: f32 = rand::RngExt::random(&mut rng_ref);
            let mut acc = 0.0f32;
            let mut draft = 3i32;
            for (tok, &prob) in q_small_vec.iter().enumerate() {
                acc += prob;
                if u < acc {
                    draft = tok as i32;
                    break;
                }
            }
            let mut prop = DsparkProposal {
                draft_ids: vec![draft],
                device_draft_ids: None,
                device_draft_sparse: None,
                draft_dists: vec![q_small.clone()],
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            };
            let (k, b) =
                accept_dspark_proposal(&small_logits, &mut prop, &[], &dense_p, &mut rng_ref, None)
                    .unwrap();
            let emitted_row0 = if k > 0 {
                prop.draft_ids[0] as usize
            } else {
                b as usize
            };
            counts_ref[emitted_row0] += 1;
        }
        for tok in 0..v_small {
            let p_lazy = counts_lazy[tok] as f64 / trials as f64;
            let p_ref = counts_ref[tok] as f64 / trials as f64;
            assert!(
                (p_lazy - expected_p[tok]).abs() < 0.04,
                "token {tok}: lazy={p_lazy:.4} vs exact={:.4} (ref={p_ref:.4})",
                expected_p[tok]
            );
            assert!(
                (p_lazy - p_ref).abs() < 0.05,
                "token {tok}: lazy={p_lazy:.4} vs ref={p_ref:.4}"
            );
        }
    }
}

mod device_budget_tests {
    use mlx_core::array::MxArray;
    use mlx_core::engine::backend::DsparkProposal;
    use mlx_core::engine::dspark_turn::accept_device_budgeted_greedy;
    use napi::bindgen_prelude::*;

    #[test]
    fn budget_caps_retention_but_labels_last_valid_row() -> Result<()> {
        // Every proposed id matches, including masked rows whose values must
        // never affect the retention frontier or training labels.
        let mut data = vec![-10.0f32; 8 * 16];
        for row in 0..8 {
            data[row * 16 + row + 1] = 10.0;
        }
        let logits = MxArray::from_float32(&data, &[1, 8, 16])?;
        for rows in 1..=8 {
            let mut proposal = DsparkProposal {
                draft_ids: Vec::new(),
                device_draft_ids: Some(MxArray::from_int32(&[1, 2, 3, 4, 5, 6, 7], &[7])?),
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            };
            let budget = MxArray::from_int32(&[rows], &[1])?;
            let (accepted, boundary, observed_rows, raw) =
                accept_device_budgeted_greedy(&logits, &mut proposal, &budget)?;
            assert_eq!(accepted, rows as usize - 1);
            assert_eq!(boundary, rows as u32);
            assert_eq!(observed_rows, rows as usize);
            assert_eq!(raw, (rows as usize).min(7));
            assert_eq!(
                proposal.draft_len()?,
                7,
                "physical rollback width must remain eight"
            );
        }
        Ok(())
    }

    #[test]
    fn budgeted_rejection_and_invalid_budgets_fail_before_commit() -> Result<()> {
        let mut data = vec![-10.0f32; 8 * 16];
        for row in 0..8 {
            data[row * 16 + if row == 2 { 11 } else { row + 1 }] = 10.0;
        }
        let logits = MxArray::from_float32(&data, &[1, 8, 16])?;
        let mut proposal = DsparkProposal {
            draft_ids: vec![1, 2, 3, 4, 5, 6, 7],
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: Vec::new(),
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };
        let budget = MxArray::from_int32(&[4], &[1])?;
        assert_eq!(
            accept_device_budgeted_greedy(&logits, &mut proposal, &budget)?,
            (2, 11, 4, 2)
        );
        for invalid in [-1, 0, 9] {
            assert!(
                accept_device_budgeted_greedy(
                    &logits,
                    &mut proposal,
                    &MxArray::from_int32(&[invalid], &[1])?
                )
                .is_err()
            );
        }
        Ok(())
    }
}

mod tree_verify_tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use napi::bindgen_prelude::*;

    use mlx_core::array::{DType, MxArray};
    use mlx_core::decode_profiler::DecodeProfiler;
    use mlx_core::engine::backend::{
        ChatBackend, DecodeStep, DsparkBackend, DsparkProposal, DsparkStepper,
        DsparkTreeGreedyResult, DsparkVerifyOutput, FinalizeArgs, ResetScope, SaveStateArgs,
        ThinkEndResolution, ThinkingSetup, TurnSetup,
    };
    use mlx_core::engine::dspark_turn::{
        DsparkTurnArgs, TEST_DENSE_SAMPLED_BATCHED_DISPATCHES,
        TEST_SAMPLED_ROWS_BATCHED_DISPATCHES, accept_dspark_proposal, active_tree_verify_context,
        record_active_tree_trailing_empty_row_error, run_dspark_turn, submit_dense_sampled_lane,
        submit_dense_sampled_lanes_batched, submit_sampled_rows, submit_sampled_rows_batched,
    };
    use mlx_core::engine::params::ChatParams;
    use mlx_core::engine::penalties::{ReasoningClose, ReasoningTracker, ThinkingCut};
    use mlx_core::engine::types::ChatResult;
    use mlx_core::sampling::SamplingConfig;
    use mlx_core::stream::Stream;
    use mlx_core::tokenizer::Qwen3Tokenizer;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum TreeCall {
        Observe(Vec<u32>),
        VerifyTree {
            anchor: u32,
            max_nodes: usize,
            max_depth: usize,
        },
        CommitTree {
            nodes: Vec<usize>,
            contiguous: bool,
        },
        LinearPropose {
            anchor: u32,
            max_len: usize,
        },
        LinearVerify(Vec<u32>),
        LinearCommit {
            keep: usize,
            total: usize,
        },
    }

    struct TreeScriptStep {
        emitted_tokens: Vec<u32>,
        accepted_nodes: Vec<usize>,
        draft_count: usize,
        tree_nodes: usize,
    }

    struct TreeMockBackend {
        tree_steps: VecDeque<TreeScriptStep>,
        linear_next_token: u32,
        calls: Rc<RefCell<Vec<TreeCall>>>,
    }

    struct TreeMockStepper<'a> {
        backend: &'a mut TreeMockBackend,
    }

    impl DsparkStepper for TreeMockStepper<'_> {
        fn supports_tree_verify(&self) -> bool {
            true
        }

        fn observe_emitted_tokens(&mut self, tokens: &[u32]) {
            self.backend
                .calls
                .borrow_mut()
                .push(TreeCall::Observe(tokens.to_vec()));
        }

        fn verify_tree_greedy(
            &mut self,
            anchor: u32,
            max_nodes: usize,
            max_depth: usize,
        ) -> Result<DsparkTreeGreedyResult> {
            self.backend.calls.borrow_mut().push(TreeCall::VerifyTree {
                anchor,
                max_nodes,
                max_depth,
            });
            let step = self
                .backend
                .tree_steps
                .pop_front()
                .ok_or_else(|| Error::from_reason("unexpected verify_tree_greedy call"))?;
            let is_contiguous_prefix = step.accepted_nodes.iter().enumerate().all(|(i, &n)| n == i);
            let accepted_draft_count = step.accepted_nodes.len().saturating_sub(1);
            Ok(DsparkTreeGreedyResult {
                emitted_tokens: step.emitted_tokens,
                accepted_nodes: step.accepted_nodes,
                is_contiguous_prefix,
                draft_count: step.draft_count,
                tree_nodes: step.tree_nodes,
                accepted_draft_count,
            })
        }

        fn commit_tree(
            &mut self,
            accepted_nodes: &[usize],
            is_contiguous_prefix: bool,
        ) -> Result<()> {
            self.backend.calls.borrow_mut().push(TreeCall::CommitTree {
                nodes: accepted_nodes.to_vec(),
                contiguous: is_contiguous_prefix,
            });
            Ok(())
        }

        fn propose(
            &mut self,
            anchor_id: u32,
            max_len: usize,
            _params: &ChatParams,
            _rng: &mut dyn rand::Rng,
        ) -> Result<DsparkProposal> {
            self.backend
                .calls
                .borrow_mut()
                .push(TreeCall::LinearPropose {
                    anchor: anchor_id,
                    max_len,
                });
            Ok(DsparkProposal {
                draft_ids: Vec::new(),
                device_draft_ids: None,
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            })
        }

        fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
            self.backend
                .calls
                .borrow_mut()
                .push(TreeCall::LinearVerify(verify_ids.to_vec()));
            let mut row = vec![-10.0f32; 32];
            row[self.backend.linear_next_token as usize] = 10.0;
            let logits = MxArray::from_float32(&row, &[1, 1, 32])?;
            Ok(DsparkVerifyOutput { logits })
        }

        fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
            self.backend
                .calls
                .borrow_mut()
                .push(TreeCall::LinearCommit {
                    keep,
                    total: total_written,
                });
            Ok(())
        }

        fn eval_boundary(&self, _token: &MxArray) {}
    }

    struct DummyDecode;
    impl DecodeStep for DummyDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            unreachable!()
        }
    }

    impl ChatBackend for TreeMockBackend {
        type Decode<'a>
            = DummyDecode
        where
            Self: 'a;

        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            unreachable!()
        }
        fn family_name(&self) -> &'static str {
            "tree_mock"
        }
        fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
            Ok(31)
        }
        fn cached_token_history(&self) -> &[u32] {
            &[]
        }
        fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            unreachable!()
        }
        fn begin_decode(&mut self, _setup: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
            Ok(DummyDecode)
        }
        fn finalize_turn(&self, _args: FinalizeArgs<'_>) -> Result<ChatResult> {
            unreachable!()
        }
    }

    impl DsparkBackend for TreeMockBackend {
        type DsparkDecode<'a>
            = TreeMockStepper<'a>
        where
            Self: 'a;

        fn begin_dspark_decode(&mut self, _block_size: usize) -> Result<Self::DsparkDecode<'_>> {
            Ok(TreeMockStepper { backend: self })
        }
    }

    fn greedy_tree_params(max_new_tokens: i32) -> ChatParams {
        ChatParams {
            max_new_tokens,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                top_k: None,
                top_p: None,
                min_p: None,
            }),
            repetition_penalty: 1.0,
            repetition_context_size: 20,
            presence_penalty: 0.0,
            presence_context_size: 20,
            frequency_penalty: 0.0,
            frequency_context_size: 20,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            include_reasoning: true,
            report_performance: false,
            perf_metrics: false,
            reuse_cache: false,
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
            extra_eos_ids: Vec::new(),
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
        }
    }

    #[test]
    fn tree_verify_non_contiguous_branch_and_linear_tail() {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let mut backend = TreeMockBackend {
            tree_steps: VecDeque::from([TreeScriptStep {
                emitted_tokens: vec![5, 6, 7],
                accepted_nodes: vec![0, 3, 5],
                draft_count: 7,
                tree_nodes: 16,
            }]),
            linear_next_token: 8,
            calls: Rc::clone(&calls),
        };
        let params = greedy_tree_params(5);
        let y = MxArray::from_int32(&[4], &[1]).unwrap();
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut profiler = DecodeProfiler::new("test", "tree_mock");
        let mut generated = Vec::new();
        let mut history = vec![1, 2, 3];
        let mut finish_reason = String::new();
        let mut first_tok = None;
        let mut rng = rand::rng();

        let outcome = run_dspark_turn(
            &mut backend,
            &mut rng,
            DsparkTurnArgs {
                y,
                block_size: 7,
                params: &params,
                reasoning_tracker: &mut tracker,
                thinking: None,
                profiler: &mut profiler,
                max_new_tokens: 5,
                eos_id: 31,
                generated_tokens: &mut generated,
                token_history: &mut history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_tok,
                report_perf: false,
                generation_stream: Stream::generation(),
                cancel_flag: None,
                turn_token_observer: None,
            },
            None,
        )
        .unwrap();

        assert_eq!(generated, vec![4, 5, 6, 7, 8]);
        assert_eq!(history, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(finish_reason, "length");
        assert!(!outcome.last_in_cache);
        assert_eq!(
            *calls.borrow(),
            vec![
                TreeCall::Observe(vec![1, 2, 3]),
                TreeCall::Observe(vec![4]),
                TreeCall::VerifyTree {
                    anchor: 4,
                    max_nodes: 16,
                    max_depth: 3,
                },
                TreeCall::CommitTree {
                    nodes: vec![0, 3, 5],
                    contiguous: false,
                },
                TreeCall::Observe(vec![5, 6, 7]),
                // remaining == 1 falls back to single-token linear verify.
                TreeCall::LinearVerify(vec![7]),
                TreeCall::LinearCommit { keep: 1, total: 1 },
                TreeCall::Observe(vec![8]),
            ]
        );
        let (mean, _, cycles) = profiler
            .mtp_acceptance_summary()
            .expect("tree cycle must record MTP stats");
        assert_eq!(cycles, 1);
        assert!((mean - 2.0).abs() < 1e-9);
    }

    #[test]
    fn tree_verify_clamps_eos_and_recomputes_contiguity() {
        // Case A: EOS at index 1 of non-contiguous [0, 2, 4] -> keep = 2 -> [0, 2] (non-contiguous).
        let calls_a = Rc::new(RefCell::new(Vec::new()));
        let mut backend_a = TreeMockBackend {
            tree_steps: VecDeque::from([TreeScriptStep {
                emitted_tokens: vec![10, 31, 12],
                accepted_nodes: vec![0, 2, 4],
                draft_count: 7,
                tree_nodes: 12,
            }]),
            linear_next_token: 0,
            calls: Rc::clone(&calls_a),
        };
        let params = greedy_tree_params(10);
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut profiler = DecodeProfiler::new("test", "tree_mock");
        let mut generated = Vec::new();
        let mut history = vec![1, 2];
        let mut finish_reason = String::new();
        let mut first_tok = None;
        let mut rng = rand::rng();

        let out_a = run_dspark_turn(
            &mut backend_a,
            &mut rng,
            DsparkTurnArgs {
                y: MxArray::from_int32(&[4], &[1]).unwrap(),
                block_size: 7,
                params: &params,
                reasoning_tracker: &mut tracker,
                thinking: None,
                profiler: &mut profiler,
                max_new_tokens: 10,
                eos_id: 31,
                generated_tokens: &mut generated,
                token_history: &mut history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_tok,
                report_perf: false,
                generation_stream: Stream::generation(),
                cancel_flag: None,
                turn_token_observer: None,
            },
            None,
        )
        .unwrap();

        assert_eq!(generated, vec![4, 10, 31]);
        assert_eq!(finish_reason, "stop");
        assert!(!out_a.last_in_cache);
        assert!(calls_a.borrow().contains(&TreeCall::CommitTree {
            nodes: vec![0, 2],
            contiguous: false,
        }));

        // Case B: EOS at index 1 of [0, 1, 5] -> keep = 2 -> [0, 1] (becomes contiguous!).
        let calls_b = Rc::new(RefCell::new(Vec::new()));
        let mut backend_b = TreeMockBackend {
            tree_steps: VecDeque::from([TreeScriptStep {
                emitted_tokens: vec![10, 31, 12],
                accepted_nodes: vec![0, 1, 5],
                draft_count: 7,
                tree_nodes: 12,
            }]),
            linear_next_token: 0,
            calls: Rc::clone(&calls_b),
        };
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut profiler = DecodeProfiler::new("test", "tree_mock");
        let mut generated = Vec::new();
        let mut history = vec![1, 2];
        let mut finish_reason = String::new();
        let mut first_tok = None;

        let out_b = run_dspark_turn(
            &mut backend_b,
            &mut rng,
            DsparkTurnArgs {
                y: MxArray::from_int32(&[4], &[1]).unwrap(),
                block_size: 7,
                params: &params,
                reasoning_tracker: &mut tracker,
                thinking: None,
                profiler: &mut profiler,
                max_new_tokens: 10,
                eos_id: 31,
                generated_tokens: &mut generated,
                token_history: &mut history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_tok,
                report_perf: false,
                generation_stream: Stream::generation(),
                cancel_flag: None,
                turn_token_observer: None,
            },
            None,
        )
        .unwrap();

        assert_eq!(generated, vec![4, 10, 31]);
        assert_eq!(finish_reason, "stop");
        assert!(!out_b.last_in_cache);
        assert!(calls_b.borrow().contains(&TreeCall::CommitTree {
            nodes: vec![0, 1],
            contiguous: true,
        }));
    }

    #[test]
    fn tree_verify_falls_back_to_linear_when_penalties_active() {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let mut backend = TreeMockBackend {
            tree_steps: VecDeque::new(),
            linear_next_token: 31,
            calls: Rc::clone(&calls),
        };
        let mut params = greedy_tree_params(5);
        params.repetition_penalty = 1.1;
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut profiler = DecodeProfiler::new("test", "tree_mock");
        let mut generated = Vec::new();
        let mut history = vec![1, 2, 3];
        let mut finish_reason = String::new();
        let mut first_tok = None;
        let mut rng = rand::rng();

        let _ = run_dspark_turn(
            &mut backend,
            &mut rng,
            DsparkTurnArgs {
                y: MxArray::from_int32(&[4], &[1]).unwrap(),
                block_size: 7,
                params: &params,
                reasoning_tracker: &mut tracker,
                thinking: None,
                profiler: &mut profiler,
                max_new_tokens: 5,
                eos_id: 31,
                generated_tokens: &mut generated,
                token_history: &mut history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_tok,
                report_perf: false,
                generation_stream: Stream::generation(),
                cancel_flag: None,
                turn_token_observer: None,
            },
            None,
        )
        .unwrap();

        assert_eq!(generated, vec![4, 31]);
        assert_eq!(finish_reason, "stop");
        assert!(
            calls
                .borrow()
                .iter()
                .all(|c| !matches!(c, TreeCall::VerifyTree { .. })),
            "penalized turns must not invoke verify_tree_greedy"
        );
        assert!(
            calls
                .borrow()
                .iter()
                .any(|c| matches!(c, TreeCall::LinearPropose { .. })),
            "penalized turns must route through linear propose"
        );
    }

    #[test]
    fn exclusive_sampled_inkling2_tree_verify_respects_pinned_short_mtp_depth() {
        use mlx_core::models::inkling2::sampled_tree::{
            TEST_SAMPLED_TREE_OVERRIDE, sampled_tree_kernel_supported,
        };
        use mlx_core::sampling::SparseDistribution;

        struct SampledOverrideGuard(Option<bool>);
        impl SampledOverrideGuard {
            fn set(v: Option<bool>) -> Self {
                Self(TEST_SAMPLED_TREE_OVERRIDE.with(|c| c.replace(v)))
            }
        }
        impl Drop for SampledOverrideGuard {
            fn drop(&mut self) {
                TEST_SAMPLED_TREE_OVERRIDE.with(|c| c.set(self.0));
            }
        }

        struct Inkling2SampledTreeMockBackend {
            tree_steps: VecDeque<TreeScriptStep>,
            linear_next_token: u32,
            calls: Rc<RefCell<Vec<TreeCall>>>,
            saw_sampled_tree_ctx: Rc<RefCell<Vec<bool>>>,
        }

        struct Inkling2SampledTreeMockStepper<'a> {
            backend: &'a mut Inkling2SampledTreeMockBackend,
        }

        impl DsparkStepper for Inkling2SampledTreeMockStepper<'_> {
            fn supports_tree_verify(&self) -> bool {
                true
            }

            fn supports_sampled_tree_verify(&self) -> bool {
                true
            }

            fn device_sampled_rows(&self) -> bool {
                true
            }

            fn observe_emitted_tokens(&mut self, tokens: &[u32]) {
                self.backend
                    .calls
                    .borrow_mut()
                    .push(TreeCall::Observe(tokens.to_vec()));
            }

            fn verify_tree_greedy(
                &mut self,
                anchor: u32,
                max_nodes: usize,
                max_depth: usize,
            ) -> Result<DsparkTreeGreedyResult> {
                self.backend
                    .saw_sampled_tree_ctx
                    .borrow_mut()
                    .push(active_tree_verify_context().is_some_and(|ctx| ctx.is_sampled));
                self.backend.calls.borrow_mut().push(TreeCall::VerifyTree {
                    anchor,
                    max_nodes,
                    max_depth,
                });
                let step = self
                    .backend
                    .tree_steps
                    .pop_front()
                    .ok_or_else(|| Error::from_reason("unexpected verify_tree_greedy call"))?;
                let is_contiguous_prefix =
                    step.accepted_nodes.iter().enumerate().all(|(i, &n)| n == i);
                let accepted_draft_count = step.accepted_nodes.len().saturating_sub(1);
                Ok(DsparkTreeGreedyResult {
                    emitted_tokens: step.emitted_tokens,
                    accepted_nodes: step.accepted_nodes,
                    is_contiguous_prefix,
                    draft_count: step.draft_count,
                    tree_nodes: step.tree_nodes,
                    accepted_draft_count,
                })
            }

            fn commit_tree(
                &mut self,
                accepted_nodes: &[usize],
                is_contiguous_prefix: bool,
            ) -> Result<()> {
                self.backend.calls.borrow_mut().push(TreeCall::CommitTree {
                    nodes: accepted_nodes.to_vec(),
                    contiguous: is_contiguous_prefix,
                });
                Ok(())
            }

            fn propose(
                &mut self,
                anchor_id: u32,
                max_len: usize,
                _params: &ChatParams,
                _rng: &mut dyn rand::Rng,
            ) -> Result<DsparkProposal> {
                self.backend
                    .calls
                    .borrow_mut()
                    .push(TreeCall::LinearPropose {
                        anchor: anchor_id,
                        max_len,
                    });
                let tok = self.backend.linear_next_token;
                let draft_ids = vec![tok as i32; max_len];
                let draft_sparse_dists = (0..max_len)
                    .map(|_| SparseDistribution::from_parts(vec![tok as i32], vec![1.0], 32))
                    .collect::<Result<Vec<_>>>()?;
                Ok(DsparkProposal {
                    draft_ids,
                    device_draft_ids: None,
                    device_draft_sparse: None,
                    draft_dists: Vec::new(),
                    draft_sparse_dists,
                    keep_probabilities: None,
                })
            }

            fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
                self.backend
                    .calls
                    .borrow_mut()
                    .push(TreeCall::LinearVerify(verify_ids.to_vec()));
                let rows = verify_ids.len();
                let mut data = vec![-30.0f32; rows * 32];
                for r in 0..rows {
                    data[r * 32 + self.backend.linear_next_token as usize] = 30.0;
                }
                let logits = MxArray::from_float32(&data, &[1, rows as i64, 32])?;
                Ok(DsparkVerifyOutput { logits })
            }

            fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
                self.backend
                    .calls
                    .borrow_mut()
                    .push(TreeCall::LinearCommit {
                        keep,
                        total: total_written,
                    });
                Ok(())
            }

            fn eval_boundary(&self, _token: &MxArray) {}
        }

        impl ChatBackend for Inkling2SampledTreeMockBackend {
            type Decode<'a>
                = DummyDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                unreachable!()
            }
            fn family_name(&self) -> &'static str {
                "inkling2"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(31)
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
                unreachable!()
            }
            fn begin_decode(&mut self, _setup: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(DummyDecode)
            }
            fn finalize_turn(&self, _args: FinalizeArgs<'_>) -> Result<ChatResult> {
                unreachable!()
            }
        }

        impl DsparkBackend for Inkling2SampledTreeMockBackend {
            type DsparkDecode<'a>
                = Inkling2SampledTreeMockStepper<'a>
            where
                Self: 'a;

            fn begin_dspark_decode(
                &mut self,
                _block_size: usize,
            ) -> Result<Self::DsparkDecode<'_>> {
                Ok(Inkling2SampledTreeMockStepper { backend: self })
            }
        }

        let _override = SampledOverrideGuard::set(Some(true));

        // 1. Sampled exclusive Inkling2 turn with pinned short `mtp_depth = 1 < block_size = 7`:
        //    must NOT invoke `verify_tree_greedy` and must draft at most 1 token per cycle.
        {
            let calls = Rc::new(RefCell::new(Vec::new()));
            let saw_sampled = Rc::new(RefCell::new(Vec::new()));
            let mut backend = Inkling2SampledTreeMockBackend {
                tree_steps: VecDeque::new(),
                linear_next_token: 31,
                calls: Rc::clone(&calls),
                saw_sampled_tree_ctx: Rc::clone(&saw_sampled),
            };
            let mut params = greedy_tree_params(5);
            params.mtp_depth = 1;
            params.sampling_config = Some(SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.05),
            });
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut profiler = DecodeProfiler::new("test", "inkling2");
            let mut generated = Vec::new();
            let mut history = vec![1, 2, 3];
            let mut finish_reason = String::new();
            let mut first_tok = None;
            let mut rng = rand::rng();

            let _ = run_dspark_turn(
                &mut backend,
                &mut rng,
                DsparkTurnArgs {
                    y: MxArray::from_int32(&[4], &[1]).unwrap(),
                    block_size: 7,
                    params: &params,
                    reasoning_tracker: &mut tracker,
                    thinking: None,
                    profiler: &mut profiler,
                    max_new_tokens: 5,
                    eos_id: 31,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_tok,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: None,
                    turn_token_observer: None,
                },
                None,
            )
            .unwrap();

            assert_eq!(finish_reason, "stop");
            assert!(
                calls
                    .borrow()
                    .iter()
                    .all(|c| !matches!(c, TreeCall::VerifyTree { .. })),
                "pinned short mtp_depth=1 (< block_size=7) sampled turn must not invoke verify_tree_greedy: {:?}",
                calls.borrow()
            );
            let propose_caps: Vec<usize> = calls
                .borrow()
                .iter()
                .filter_map(|c| match c {
                    TreeCall::LinearPropose { max_len, .. } => Some(*max_len),
                    _ => None,
                })
                .collect();
            assert!(
                !propose_caps.is_empty() && propose_caps.iter().all(|&len| len == 1),
                "pinned short mtp_depth=1 sampled turn must cap linear propose to 1 draft: {propose_caps:?}"
            );
            assert!(
                calls.borrow().iter().all(|c| match c {
                    TreeCall::LinearVerify(ids) => ids.len() <= 2,
                    _ => true,
                }),
                "pinned short mtp_depth=1 sampled turn must verify at most anchor + 1 draft: {:?}",
                calls.borrow()
            );
        }

        // 2. Greedy exclusive turn with pinned short `mtp_depth = 1 < block_size = 7`:
        //    also respects the caller's cap instead of invoking `verify_tree_greedy`.
        {
            let calls = Rc::new(RefCell::new(Vec::new()));
            let saw_sampled = Rc::new(RefCell::new(Vec::new()));
            let mut backend = Inkling2SampledTreeMockBackend {
                tree_steps: VecDeque::new(),
                linear_next_token: 31,
                calls: Rc::clone(&calls),
                saw_sampled_tree_ctx: Rc::clone(&saw_sampled),
            };
            let mut params = greedy_tree_params(5);
            params.mtp_depth = 1;
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut profiler = DecodeProfiler::new("test", "inkling2");
            let mut generated = Vec::new();
            let mut history = vec![1, 2, 3];
            let mut finish_reason = String::new();
            let mut first_tok = None;
            let mut rng = rand::rng();

            let _ = run_dspark_turn(
                &mut backend,
                &mut rng,
                DsparkTurnArgs {
                    y: MxArray::from_int32(&[4], &[1]).unwrap(),
                    block_size: 7,
                    params: &params,
                    reasoning_tracker: &mut tracker,
                    thinking: None,
                    profiler: &mut profiler,
                    max_new_tokens: 5,
                    eos_id: 31,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_tok,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: None,
                    turn_token_observer: None,
                },
                None,
            )
            .unwrap();

            assert_eq!(finish_reason, "stop");
            assert!(
                calls
                    .borrow()
                    .iter()
                    .all(|c| !matches!(c, TreeCall::VerifyTree { .. })),
                "pinned short mtp_depth=1 greedy turn must not invoke verify_tree_greedy"
            );
            assert!(
                calls
                    .borrow()
                    .iter()
                    .any(|c| matches!(c, TreeCall::LinearPropose { max_len: 1, .. })),
                "pinned short mtp_depth=1 greedy turn must route through linear propose(max_len=1)"
            );
        }

        // 3. Control: full-depth `mtp_depth = 7 == block_size` sampled exclusive Inkling2 turn
        //    DOES invoke `verify_tree_greedy` (with `is_sampled = true`) when Metal tree kernels
        //    are available.
        if sampled_tree_kernel_supported() {
            let calls = Rc::new(RefCell::new(Vec::new()));
            let saw_sampled = Rc::new(RefCell::new(Vec::new()));
            let mut backend = Inkling2SampledTreeMockBackend {
                tree_steps: VecDeque::from([TreeScriptStep {
                    emitted_tokens: vec![5, 31],
                    accepted_nodes: vec![0, 2],
                    draft_count: 7,
                    tree_nodes: 12,
                }]),
                linear_next_token: 31,
                calls: Rc::clone(&calls),
                saw_sampled_tree_ctx: Rc::clone(&saw_sampled),
            };
            let mut params = greedy_tree_params(5);
            params.mtp_depth = 7;
            params.sampling_config = Some(SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.05),
            });
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut profiler = DecodeProfiler::new("test", "inkling2");
            let mut generated = Vec::new();
            let mut history = vec![1, 2, 3];
            let mut finish_reason = String::new();
            let mut first_tok = None;
            let mut rng = rand::rng();

            let _ = run_dspark_turn(
                &mut backend,
                &mut rng,
                DsparkTurnArgs {
                    y: MxArray::from_int32(&[4], &[1]).unwrap(),
                    block_size: 7,
                    params: &params,
                    reasoning_tracker: &mut tracker,
                    thinking: None,
                    profiler: &mut profiler,
                    max_new_tokens: 5,
                    eos_id: 31,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_tok,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: None,
                    turn_token_observer: None,
                },
                None,
            )
            .unwrap();

            assert_eq!(generated, vec![4, 5, 31]);
            assert_eq!(finish_reason, "stop");
            assert!(
                calls
                    .borrow()
                    .iter()
                    .any(|c| matches!(c, TreeCall::VerifyTree { .. })),
                "full-depth mtp_depth=7 sampled Inkling2 turn must invoke verify_tree_greedy: {:?}",
                calls.borrow()
            );
            assert_eq!(
                *saw_sampled.borrow(),
                vec![true],
                "control sampled tree call must enter ActiveTreeVerifyContext with is_sampled=true"
            );
        }
    }

    /// Finding 1 regression (exclusive verify-tree route): a dynamic open-token
    /// verify-tree wave starting outside thinking (`cut == None`) that accepts
    /// `[..., open_id, thought_1, ...]` must truncate BEFORE `commit_tree`,
    /// rolling back unkept tree nodes and never emitting or observing thought
    /// tokens past the configured budget (both `budget == 0` and tight `budget == 2`).
    #[test]
    fn exclusive_tree_verify_dynamic_open_enforces_zero_and_tight_budget() {
        const OPEN: u32 = 10;
        const CLOSE_0: u32 = 13;
        const CLOSE_1: u32 = 14;
        const ANSWER: u32 = 25;
        let close =
            ThinkEndResolution::with_open_token(OPEN, std::sync::Arc::from([CLOSE_0, CLOSE_1]));

        // Case 1: thinkingBudget == 0 -> tree emits [OPEN, 20, 21, 22] on nodes [0, 2, 4, 6].
        // Must truncate to [OPEN], commit ONLY node [0] (contiguous=true), observe ONLY [OPEN],
        // and force [CLOSE_0, CLOSE_1] on the next cycles with ZERO thought tokens!
        {
            let calls = Rc::new(RefCell::new(Vec::new()));
            let mut backend = TreeMockBackend {
                tree_steps: VecDeque::from([TreeScriptStep {
                    emitted_tokens: vec![OPEN, 20, 21, 22],
                    accepted_nodes: vec![0, 2, 4, 6],
                    draft_count: 7,
                    tree_nodes: 16,
                }]),
                linear_next_token: ANSWER,
                calls: Rc::clone(&calls),
            };
            let setup = ThinkingSetup {
                enabled: true,
                budget: Some(0),
                cycle_guard: false,
            };
            let params = greedy_tree_params(5);
            let mut tracker = ReasoningTracker::from_setup(&setup, &close);
            let mut profiler = DecodeProfiler::new("test", "tree_mock");
            let mut generated = Vec::new();
            let mut history = vec![1, 2];
            let mut finish_reason = String::new();
            let mut first_tok = None;
            let mut rng = rand::rng();

            let outcome = run_dspark_turn(
                &mut backend,
                &mut rng,
                DsparkTurnArgs {
                    y: MxArray::from_int32(&[4], &[1]).unwrap(),
                    block_size: 7,
                    params: &params,
                    reasoning_tracker: &mut tracker,
                    thinking: Some((setup, &close)),
                    profiler: &mut profiler,
                    max_new_tokens: 5,
                    eos_id: 31,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_tok,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: None,
                    turn_token_observer: None,
                },
                None,
            )
            .unwrap();

            assert_eq!(
                generated,
                vec![4, OPEN, CLOSE_0, CLOSE_1, ANSWER],
                "budget=0 tree wave must emit zero thought tokens past open_id"
            );
            assert!(!outcome.last_in_cache);
            assert_eq!(tracker.outcome().close, Some(ReasoningClose::Budget));
            assert_eq!(tracker.outcome().cut_at, Some(0));
            assert!(
                calls.borrow().contains(&TreeCall::CommitTree {
                    nodes: vec![0],
                    contiguous: true,
                }),
                "budget=0 truncation must commit ONLY anchor node [0]: {:?}",
                calls.borrow()
            );
            assert!(
                calls.borrow().contains(&TreeCall::Observe(vec![OPEN])),
                "SAM observer must receive only truncated [OPEN]: {:?}",
                calls.borrow()
            );
            assert!(
                !calls
                    .borrow()
                    .iter()
                    .any(|c| matches!(c, TreeCall::Observe(toks) if toks.contains(&20))),
                "dropped post-budget thought tokens must never reach observe_emitted_tokens"
            );
        }

        // Case 2: tight budget == 2 -> tree emits [5, OPEN, 20, 21, 22, 23] on nodes [0, 1, 3, 5, 7, 9].
        // Must truncate to [5, OPEN, 20, 21], commit ONLY nodes [0, 1, 3, 5] (contiguous=false),
        // observe ONLY [5, OPEN, 20, 21], and force [CLOSE_0, CLOSE_1] immediately after!
        {
            let calls = Rc::new(RefCell::new(Vec::new()));
            let mut backend = TreeMockBackend {
                tree_steps: VecDeque::from([TreeScriptStep {
                    emitted_tokens: vec![5, OPEN, 20, 21, 22, 23],
                    accepted_nodes: vec![0, 1, 3, 5, 7, 9],
                    draft_count: 7,
                    tree_nodes: 16,
                }]),
                linear_next_token: ANSWER,
                calls: Rc::clone(&calls),
            };
            let setup = ThinkingSetup {
                enabled: true,
                budget: Some(2),
                cycle_guard: false,
            };
            let params = greedy_tree_params(7);
            let mut tracker = ReasoningTracker::from_setup(&setup, &close);
            let mut profiler = DecodeProfiler::new("test", "tree_mock");
            let mut generated = Vec::new();
            let mut history = vec![1, 2];
            let mut finish_reason = String::new();
            let mut first_tok = None;
            let mut rng = rand::rng();

            let outcome = run_dspark_turn(
                &mut backend,
                &mut rng,
                DsparkTurnArgs {
                    y: MxArray::from_int32(&[4], &[1]).unwrap(),
                    block_size: 7,
                    params: &params,
                    reasoning_tracker: &mut tracker,
                    thinking: Some((setup, &close)),
                    profiler: &mut profiler,
                    max_new_tokens: 7,
                    eos_id: 31,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_tok,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: None,
                    turn_token_observer: None,
                },
                None,
            )
            .unwrap();

            assert_eq!(
                generated,
                vec![4, 5, OPEN, 20, 21, CLOSE_0, CLOSE_1],
                "budget=2 tree wave must stop at 2 thought tokens and force close immediately"
            );
            assert!(!outcome.last_in_cache);
            assert_eq!(tracker.outcome().close, Some(ReasoningClose::Budget));
            assert_eq!(tracker.outcome().cut_at, Some(2));
            assert!(
                calls.borrow().contains(&TreeCall::CommitTree {
                    nodes: vec![0, 1, 3, 5],
                    contiguous: false,
                }),
                "budget=2 truncation must commit ONLY kept tree prefix [0, 1, 3, 5]: {:?}",
                calls.borrow()
            );
            assert!(
                calls
                    .borrow()
                    .contains(&TreeCall::Observe(vec![5, OPEN, 20, 21])),
                "SAM observer must receive only [5, OPEN, 20, 21]: {:?}",
                calls.borrow()
            );
        }
    }

    #[test]
    fn exclusive_tree_deferred_empty_row_commits_on_stop_and_aborts_otherwise() {
        const EMPTY_ERR: &str = "speculative target distribution has no positive probability mass";

        struct DeferredEmptyRowMockBackend {
            emitted: Vec<u32>,
            accepted_nodes: Vec<usize>,
            calls: Rc<RefCell<Vec<TreeCall>>>,
        }
        struct DeferredEmptyRowMockStepper<'a> {
            backend: &'a mut DeferredEmptyRowMockBackend,
        }
        impl DsparkStepper for DeferredEmptyRowMockStepper<'_> {
            fn supports_tree_verify(&self) -> bool {
                true
            }
            fn observe_emitted_tokens(&mut self, tokens: &[u32]) {
                self.backend
                    .calls
                    .borrow_mut()
                    .push(TreeCall::Observe(tokens.to_vec()));
            }
            fn verify_tree_greedy(
                &mut self,
                anchor: u32,
                max_nodes: usize,
                max_depth: usize,
            ) -> Result<DsparkTreeGreedyResult> {
                self.backend.calls.borrow_mut().push(TreeCall::VerifyTree {
                    anchor,
                    max_nodes,
                    max_depth,
                });
                assert!(
                    record_active_tree_trailing_empty_row_error(EMPTY_ERR.to_string()),
                    "ActiveTreeVerifyGuard must be active during verify_tree_greedy"
                );
                let is_contiguous_prefix = self
                    .backend
                    .accepted_nodes
                    .iter()
                    .enumerate()
                    .all(|(i, &n)| n == i);
                let accepted_draft_count = self.backend.accepted_nodes.len().saturating_sub(1);
                Ok(DsparkTreeGreedyResult {
                    emitted_tokens: self.backend.emitted.clone(),
                    accepted_nodes: self.backend.accepted_nodes.clone(),
                    is_contiguous_prefix,
                    draft_count: 3,
                    tree_nodes: 8,
                    accepted_draft_count,
                })
            }
            fn commit_tree(
                &mut self,
                accepted_nodes: &[usize],
                is_contiguous_prefix: bool,
            ) -> Result<()> {
                self.backend.calls.borrow_mut().push(TreeCall::CommitTree {
                    nodes: accepted_nodes.to_vec(),
                    contiguous: is_contiguous_prefix,
                });
                Ok(())
            }
            fn propose(
                &mut self,
                _anchor_id: u32,
                _max_len: usize,
                _params: &ChatParams,
                _rng: &mut dyn rand::Rng,
            ) -> Result<DsparkProposal> {
                unreachable!()
            }
            fn verify(&mut self, _verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
                unreachable!()
            }
            fn commit(&mut self, _keep: usize, _total_written: usize) -> Result<()> {
                unreachable!()
            }
            fn eval_boundary(&self, _token: &MxArray) {}
        }
        impl ChatBackend for DeferredEmptyRowMockBackend {
            type Decode<'a>
                = DummyDecode
            where
                Self: 'a;
            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                unreachable!()
            }
            fn family_name(&self) -> &'static str {
                "tree_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(31)
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
                unreachable!()
            }
            fn begin_decode(&mut self, _setup: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(DummyDecode)
            }
            fn finalize_turn(&self, _args: FinalizeArgs<'_>) -> Result<ChatResult> {
                unreachable!()
            }
        }
        impl DsparkBackend for DeferredEmptyRowMockBackend {
            type DsparkDecode<'a>
                = DeferredEmptyRowMockStepper<'a>
            where
                Self: 'a;
            fn begin_dspark_decode(
                &mut self,
                _block_size: usize,
            ) -> Result<Self::DsparkDecode<'_>> {
                Ok(DeferredEmptyRowMockStepper { backend: self })
            }
        }

        // Case 1: max_tokens reached within accepted prefix before -1 child row -> commits cleanly.
        {
            let calls = Rc::new(RefCell::new(Vec::new()));
            let mut backend = DeferredEmptyRowMockBackend {
                emitted: vec![5, 6],
                accepted_nodes: vec![0, 2],
                calls: Rc::clone(&calls),
            };
            let params = greedy_tree_params(3);
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut profiler = DecodeProfiler::new("test", "tree_mock");
            let mut generated = Vec::new();
            let mut history = vec![1, 2];
            let mut finish_reason = String::new();
            let mut first_tok = None;
            let mut rng = rand::rng();

            let _ = run_dspark_turn(
                &mut backend,
                &mut rng,
                DsparkTurnArgs {
                    y: MxArray::from_int32(&[4], &[1]).unwrap(),
                    block_size: 7,
                    params: &params,
                    reasoning_tracker: &mut tracker,
                    thinking: None,
                    profiler: &mut profiler,
                    max_new_tokens: 3,
                    eos_id: 31,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_tok,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: None,
                    turn_token_observer: None,
                },
                None,
            )
            .expect("stopped prefix before -1 child row must succeed in exclusive tree loop");

            assert_eq!(generated, vec![4, 5, 6]);
            assert_eq!(finish_reason, "length");
            assert!(calls.borrow().contains(&TreeCall::CommitTree {
                nodes: vec![0, 2],
                contiguous: false,
            }));
        }

        // Case 2: non-stopping prefix before -1 child row -> retracts via commit_tree(&[], false)
        // and surfaces the deferred empty-row error.
        {
            let calls = Rc::new(RefCell::new(Vec::new()));
            let mut backend = DeferredEmptyRowMockBackend {
                emitted: vec![5],
                accepted_nodes: vec![0],
                calls: Rc::clone(&calls),
            };
            let params = greedy_tree_params(10);
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut profiler = DecodeProfiler::new("test", "tree_mock");
            let mut generated = Vec::new();
            let mut history = vec![1, 2];
            let mut finish_reason = String::new();
            let mut first_tok = None;
            let mut rng = rand::rng();

            let res = run_dspark_turn(
                &mut backend,
                &mut rng,
                DsparkTurnArgs {
                    y: MxArray::from_int32(&[4], &[1]).unwrap(),
                    block_size: 7,
                    params: &params,
                    reasoning_tracker: &mut tracker,
                    thinking: None,
                    profiler: &mut profiler,
                    max_new_tokens: 10,
                    eos_id: 31,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_tok,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: None,
                    turn_token_observer: None,
                },
                None,
            );
            let err = match res {
                Err(err) => err,
                Ok(_) => panic!(
                    "non-stopping prefix before -1 child row must fail in exclusive tree loop"
                ),
            };

            assert!(
                err.reason.contains("no positive probability mass"),
                "unexpected error: {}",
                err.reason
            );
            assert_eq!(generated, vec![4], "aborted cycle must not emit tokens");
            assert!(
                calls.borrow().contains(&TreeCall::CommitTree {
                    nodes: Vec::new(),
                    contiguous: false,
                }),
                "aborted exclusive tree cycle must retract open ticket via empty commit_tree: {:?}",
                calls.borrow()
            );
        }
    }

    /// Finding 1 regression (exclusive linear DSpark/DFlash2 route): a dynamic
    /// open-token linear speculative wave starting outside thinking (`cut == None`)
    /// that accepts `[..., open_id, thought_1, ...]` must truncate BEFORE `commit`,
    /// rolling back unkept KV/draft slots (`keep = 1 + kept_drafts`), passing the
    /// truncated boundary token as the next cycle's anchor, and forcing `thinking_end`
    /// at row 0 under both `budget == 0` and tight `budget == 2`.
    #[test]
    fn exclusive_linear_dspark_dynamic_open_enforces_zero_and_tight_budget() {
        const OPEN: u32 = 10;
        const CLOSE_0: u32 = 13;
        const CLOSE_1: u32 = 14;
        const ANSWER: u32 = 25;
        let close =
            ThinkEndResolution::with_open_token(OPEN, std::sync::Arc::from([CLOSE_0, CLOSE_1]));

        #[derive(Debug, PartialEq, Eq)]
        enum LinearCall {
            Verify(Vec<u32>),
            Commit { keep: usize, total: usize },
            EvalBoundary(i32),
        }

        struct LinearDynamicBackend {
            wave1_drafts: Option<Vec<i32>>,
            wave1_targets: Option<Vec<u32>>,
            fallback_token: u32,
            calls: Rc<RefCell<Vec<LinearCall>>>,
        }

        struct LinearDynamicStepper<'a> {
            backend: &'a mut LinearDynamicBackend,
        }

        impl DsparkStepper for LinearDynamicStepper<'_> {
            fn propose(
                &mut self,
                _anchor_id: u32,
                max_len: usize,
                _params: &ChatParams,
                _rng: &mut dyn rand::Rng,
            ) -> Result<DsparkProposal> {
                let draft_ids = self
                    .backend
                    .wave1_drafts
                    .take()
                    .map(|d| d[..d.len().min(max_len)].to_vec())
                    .unwrap_or_default();
                Ok(DsparkProposal {
                    draft_ids,
                    device_draft_ids: None,
                    device_draft_sparse: None,
                    draft_dists: Vec::new(),
                    draft_sparse_dists: Vec::new(),
                    keep_probabilities: None,
                })
            }

            fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
                self.backend
                    .calls
                    .borrow_mut()
                    .push(LinearCall::Verify(verify_ids.to_vec()));
                let rows = verify_ids.len();
                let targets = self
                    .backend
                    .wave1_targets
                    .take()
                    .unwrap_or_else(|| vec![self.backend.fallback_token; rows]);
                let mut data = vec![-10.0f32; rows * 32];
                for (r, &tok) in targets.iter().take(rows).enumerate() {
                    data[r * 32 + tok as usize] = 10.0;
                }
                let logits = MxArray::from_float32(&data, &[1, rows as i64, 32])?;
                Ok(DsparkVerifyOutput { logits })
            }

            fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
                self.backend.calls.borrow_mut().push(LinearCall::Commit {
                    keep,
                    total: total_written,
                });
                Ok(())
            }

            fn eval_boundary(&self, token: &MxArray) {
                if let Ok(tok) = token.item_at_int32(0) {
                    self.backend
                        .calls
                        .borrow_mut()
                        .push(LinearCall::EvalBoundary(tok));
                }
            }
        }

        impl ChatBackend for LinearDynamicBackend {
            type Decode<'a>
                = DummyDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                unreachable!()
            }
            fn family_name(&self) -> &'static str {
                "linear_dynamic_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(31)
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
                unreachable!()
            }
            fn begin_decode(&mut self, _setup: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(DummyDecode)
            }
            fn finalize_turn(&self, _args: FinalizeArgs<'_>) -> Result<ChatResult> {
                unreachable!()
            }
        }

        impl DsparkBackend for LinearDynamicBackend {
            type DsparkDecode<'a>
                = LinearDynamicStepper<'a>
            where
                Self: 'a;

            fn begin_dspark_decode(
                &mut self,
                _block_size: usize,
            ) -> Result<Self::DsparkDecode<'_>> {
                Ok(LinearDynamicStepper { backend: self })
            }
        }

        // Case 1: budget == 0 -> Wave 1 proposes [OPEN, 20, 21] and target puts highest logit on OPEN.
        // Masking `OPEN` to -INFINITY in target logits rejects draft OPEN at row 0, rolls back all 3
        // draft slots (keep=1 of total=4), never enters thinking, and continues directly to ANSWER.
        {
            let calls = Rc::new(RefCell::new(Vec::new()));
            let mut backend = LinearDynamicBackend {
                wave1_drafts: Some(vec![OPEN as i32, 20, 21]),
                wave1_targets: Some(vec![OPEN, 20, 21, 22]),
                fallback_token: ANSWER,
                calls: Rc::clone(&calls),
            };
            let setup = ThinkingSetup {
                enabled: true,
                budget: Some(0),
                cycle_guard: false,
            };
            let params = greedy_tree_params(5);
            let mut tracker = ReasoningTracker::from_setup(&setup, &close);
            let mut profiler = DecodeProfiler::new("test", "linear_dynamic_mock");
            let mut generated = Vec::new();
            let mut history = vec![1, 2];
            let mut finish_reason = String::new();
            let mut first_tok = None;
            let mut rng = rand::rng();

            let outcome = run_dspark_turn(
                &mut backend,
                &mut rng,
                DsparkTurnArgs {
                    y: MxArray::from_int32(&[4], &[1]).unwrap(),
                    block_size: 7,
                    params: &params,
                    reasoning_tracker: &mut tracker,
                    thinking: Some((setup, &close)),
                    profiler: &mut profiler,
                    max_new_tokens: 5,
                    eos_id: 31,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_tok,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: None,
                    turn_token_observer: None,
                },
                None,
            )
            .unwrap();

            assert_eq!(
                generated,
                vec![4, 0, ANSWER, ANSWER, ANSWER],
                "budget=0 logit masking must suppress OPEN and continue without opening thinking"
            );
            assert!(!generated.contains(&OPEN));
            assert!(!outcome.last_in_cache);
            assert_eq!(tracker.outcome().tokens, 0);
            assert_eq!(tracker.outcome().close, None);
            assert_eq!(tracker.outcome().cut_at, None);
            let ledger = calls.borrow();
            assert_eq!(
                ledger[0],
                LinearCall::Verify(vec![4, OPEN, 20, 21]),
                "Wave 1 verified anchor + 3 drafts"
            );
            assert_eq!(
                ledger[1],
                LinearCall::Commit { keep: 1, total: 4 },
                "Wave 1 must roll back all 3 draft slots and keep only anchor (keep=1)"
            );
            assert_eq!(
                ledger[2],
                LinearCall::EvalBoundary(0),
                "next cycle anchor must be the masked fallback token (0), not suppressed OPEN"
            );
            assert_eq!(
                ledger[3],
                LinearCall::Verify(vec![0]),
                "Cycle 2 must start from anchor 0"
            );
        }

        // Case 2: tight budget == 2 -> Wave 1 proposes [5, OPEN, 20, 21, 22] and target accepts all + bonus 23.
        // Must truncate to [5, OPEN, 20, 21], commit keep=4 of total=6, set next anchor = 21, and force [CLOSE_0, CLOSE_1].
        {
            let calls = Rc::new(RefCell::new(Vec::new()));
            let mut backend = LinearDynamicBackend {
                wave1_drafts: Some(vec![5, OPEN as i32, 20, 21, 22]),
                wave1_targets: Some(vec![5, OPEN, 20, 21, 22, 23]),
                fallback_token: ANSWER,
                calls: Rc::clone(&calls),
            };
            let setup = ThinkingSetup {
                enabled: true,
                budget: Some(2),
                cycle_guard: false,
            };
            let params = greedy_tree_params(7);
            let mut tracker = ReasoningTracker::from_setup(&setup, &close);
            let mut profiler = DecodeProfiler::new("test", "linear_dynamic_mock");
            let mut generated = Vec::new();
            let mut history = vec![1, 2];
            let mut finish_reason = String::new();
            let mut first_tok = None;
            let mut rng = rand::rng();

            let outcome = run_dspark_turn(
                &mut backend,
                &mut rng,
                DsparkTurnArgs {
                    y: MxArray::from_int32(&[4], &[1]).unwrap(),
                    block_size: 7,
                    params: &params,
                    reasoning_tracker: &mut tracker,
                    thinking: Some((setup, &close)),
                    profiler: &mut profiler,
                    max_new_tokens: 7,
                    eos_id: 31,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_tok,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: None,
                    turn_token_observer: None,
                },
                None,
            )
            .unwrap();

            assert_eq!(
                generated,
                vec![4, 5, OPEN, 20, 21, CLOSE_0, CLOSE_1],
                "budget=2 linear wave must stop at 2 thought tokens and force close immediately"
            );
            assert!(!outcome.last_in_cache);
            assert_eq!(tracker.outcome().close, Some(ReasoningClose::Budget));
            assert_eq!(tracker.outcome().cut_at, Some(2));
            let ledger = calls.borrow();
            assert_eq!(ledger[0], LinearCall::Verify(vec![4, 5, OPEN, 20, 21, 22]));
            assert_eq!(
                ledger[1],
                LinearCall::Commit { keep: 4, total: 6 },
                "Wave 1 must keep anchor + [5, OPEN, 20] (keep=4) and roll back [21, 22]"
            );
            assert_eq!(
                ledger[2],
                LinearCall::EvalBoundary(21),
                "next cycle anchor must be truncated boundary 21, not dropped bonus 23"
            );
            assert_eq!(
                ledger[3],
                LinearCall::Verify(vec![21]),
                "Cycle 2 must start from anchor 21 and force CLOSE_0"
            );
        }
    }

    #[test]
    fn run_flat_dspark_turn_open_token_honoring_reports_public_thinking_enabled_while_cutting_thoughts()
     {
        use mlx_core::engine::backend::{
            ChunkSink, DefaultStreamEmitter, StreamEmitter, ThinkEndResolution, ThinkingSetup,
            TurnOutput, WholeTurnArgs,
        };
        use mlx_core::engine::params::ThinkingPolicy;
        use mlx_core::engine::plan::{
            DecoderPlan, MediaCapabilities, MediaInputs, SpeculativeKind, TurnPlan,
        };
        use mlx_core::engine::types::{ChatConfig, ChatStreamChunk};
        use std::sync::Mutex;
        use std::sync::atomic::AtomicUsize;

        const VOCAB: usize = 16;
        const OPEN: u32 = 8;
        const CLOSE: u32 = 9;
        const ANSWER: u32 = 10;
        const EOS: u32 = 15;

        fn tiny_tokenizer() -> Arc<Qwen3Tokenizer> {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let json = r#"{
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": null,
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": {
                        "t0": 0, "t1": 1, "t2": 2, "t3": 3,
                        "t4": 4, "t5": 5, "t6": 6, "t7": 7,
                        "<open>": 8, "<close>": 9, "ok": 10, "t11": 11,
                        "t12": 12, "t13": 13, "t14": 14, "<eos>": 15
                    },
                    "unk_token": "t0"
                }
            }"#;
            let dir = std::env::temp_dir().join(format!(
                "mlx-node-flat-dspark-think-tok-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed),
            ));
            std::fs::create_dir_all(&dir).expect("fixture dir");
            let path = dir.join("tokenizer.json");
            std::fs::write(&path, json).expect("fixture write");
            let tok = Qwen3Tokenizer::from_file(&path).expect("fixture tokenizer");
            let _ = std::fs::remove_dir_all(&dir);
            Arc::new(tok)
        }

        fn one_hot_1d(tok: u32) -> MxArray {
            let mut v = vec![-100.0f32; VOCAB];
            v[tok as usize] = 100.0;
            MxArray::from_float32(&v, &[VOCAB as i64]).unwrap()
        }

        fn one_hot_3d(tokens: &[u32]) -> MxArray {
            let mut data = vec![-100.0f32; tokens.len() * VOCAB];
            for (row, &tok) in tokens.iter().enumerate() {
                data[row * VOCAB + tok as usize] = 100.0;
            }
            MxArray::from_float32(&data, &[1, tokens.len() as i64, VOCAB as i64]).unwrap()
        }

        struct RecordingSink {
            chunks: Mutex<Vec<ChatStreamChunk>>,
        }
        impl ChunkSink for RecordingSink {
            fn send(&self, item: Result<ChatStreamChunk>) {
                if let Ok(chunk) = item {
                    self.chunks.lock().unwrap().push(chunk);
                }
            }
        }

        struct DummyDecode;
        impl mlx_core::engine::backend::DecodeStep for DummyDecode {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                unreachable!()
            }
        }

        struct FlatScriptStepper {
            step: usize,
            emit_open_on_cycle0: bool,
        }

        impl DsparkStepper for FlatScriptStepper {
            fn propose(
                &mut self,
                _anchor_id: u32,
                max_len: usize,
                _params: &ChatParams,
                _rng: &mut dyn rand::Rng,
            ) -> Result<DsparkProposal> {
                let mut draft_ids = if self.step == 0 && self.emit_open_on_cycle0 {
                    // Model disobeys soft hint and drafts thought tokens after OPEN.
                    vec![OPEN as i32, 4, 5]
                } else {
                    vec![ANSWER as i32]
                };
                draft_ids.truncate(max_len);
                Ok(DsparkProposal {
                    draft_ids,
                    device_draft_ids: None,
                    device_draft_sparse: None,
                    draft_dists: Vec::new(),
                    draft_sparse_dists: Vec::new(),
                    keep_probabilities: None,
                })
            }

            fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
                let cycle = self.step;
                self.step += 1;
                let rows = verify_ids.len();
                if cycle == 0 && self.emit_open_on_cycle0 && rows == 4 {
                    // Target accepts OPEN + 4 + 5 + bonus 6; budget=0 tracker must truncate right after OPEN.
                    Ok(DsparkVerifyOutput {
                        logits: one_hot_3d(&[OPEN, 4, 5, 6]),
                    })
                } else if verify_ids.first().copied() == Some(CLOSE) {
                    let targets: Vec<u32> = [ANSWER, EOS]
                        .into_iter()
                        .chain(std::iter::repeat(EOS))
                        .take(rows)
                        .collect();
                    Ok(DsparkVerifyOutput {
                        logits: one_hot_3d(&targets),
                    })
                } else {
                    let targets = vec![ANSWER; rows];
                    Ok(DsparkVerifyOutput {
                        logits: one_hot_3d(&targets),
                    })
                }
            }

            fn commit(&mut self, _keep: usize, _total: usize) -> Result<()> {
                Ok(())
            }

            fn eval_boundary(&self, _next_token: &MxArray) {}

            fn finish(self) -> Result<()> {
                Ok(())
            }
        }

        struct MockOpenTokenFlatBackend {
            tok: Arc<Qwen3Tokenizer>,
            emit_open_on_cycle0: bool,
        }

        impl ChatBackend for MockOpenTokenFlatBackend {
            type Decode<'a>
                = DummyDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                Ok(self.tok.clone())
            }
            fn family_name(&self) -> &'static str {
                "inkling2_flat_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(EOS)
            }
            fn policy(&self) -> ThinkingPolicy {
                ThinkingPolicy::OpenTokenHonoring
            }
            fn think_end_for_turn(
                &self,
                _config: &ChatConfig,
                _tok: &Qwen3Tokenizer,
            ) -> ThinkEndResolution {
                ThinkEndResolution::with_open_token(OPEN, Arc::from([CLOSE]))
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
                unreachable!()
            }
            fn begin_decode(&mut self, _setup: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(DummyDecode)
            }
            fn stream_emitter(&self) -> Box<dyn StreamEmitter> {
                Box::new(DefaultStreamEmitter)
            }
            fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
                Ok(ChatResult {
                    text: "ok".to_string(),
                    tool_calls: Vec::new(),
                    thinking: None,
                    thinking_enabled: args.thinking_enabled,
                    num_tokens: args.generated_tokens.len() as u32,
                    prompt_tokens: args.prompt_tokens,
                    reasoning_tokens: args.reasoning.tokens,
                    reasoning_close: args.reasoning.close_name(),
                    reasoning_cut_at: args.reasoning.cut_at,
                    reasoning_cycle_period: args.reasoning.cycle_period,
                    reasoning_stray_closes: args.reasoning.reported_stray_closes(),
                    finish_reason: args.finish_reason,
                    raw_text: String::new(),
                    public_raw_text: None,
                    cached_tokens: 0,
                    performance: None,
                    prompt_parts: None,
                })
            }
        }

        impl DsparkBackend for MockOpenTokenFlatBackend {
            type DsparkDecode<'a>
                = FlatScriptStepper
            where
                Self: 'a;

            fn begin_dspark_decode(
                &mut self,
                _block_size: usize,
            ) -> Result<Self::DsparkDecode<'_>> {
                Ok(FlatScriptStepper {
                    step: 0,
                    emit_open_on_cycle0: self.emit_open_on_cycle0,
                })
            }
        }

        impl mlx_core::engine::dspark_turn::FlatDsparkBackend for MockOpenTokenFlatBackend {
            fn prepare_flat_dspark_turn(
                &mut self,
                tokens: &[u32],
                _params: &ChatParams,
                _is_delta: bool,
            ) -> Result<mlx_core::engine::dspark_turn::FlatDsparkPrefix> {
                Ok(mlx_core::engine::dspark_turn::FlatDsparkPrefix {
                    prefill_tokens: tokens.to_vec(),
                    cached_prefix_len: 0,
                    prior_cached_len: 0,
                    block_size: 4,
                })
            }

            fn flat_prefill_with_draft_state(
                &mut self,
                _prefix: &mlx_core::engine::dspark_turn::FlatDsparkPrefix,
                _stream: Stream,
            ) -> Result<MxArray> {
                Ok(one_hot_1d(ANSWER))
            }

            fn fail_closed_flat_dspark(&mut self, error: Error) -> Error {
                error
            }

            fn finish_flat_dspark_turn(
                &mut self,
                _tokens: &[u32],
                _generated_tokens: &[u32],
                _finish_reason: &str,
                _last_in_cache: bool,
                _is_delta: bool,
                _reuse_cache: bool,
                _stream: Stream,
            ) -> Result<()> {
                Ok(())
            }
        }

        // Mirrors Muse-Glimmer: AlwaysOnBudgetFromEffort with OVERWRITE_THINKING_ENABLED = false.
        struct MockAlwaysOnFlatBackend {
            tok: Arc<Qwen3Tokenizer>,
        }

        impl ChatBackend for MockAlwaysOnFlatBackend {
            type Decode<'a>
                = DummyDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                Ok(self.tok.clone())
            }
            fn family_name(&self) -> &'static str {
                "always_on_flat_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(EOS)
            }
            fn policy(&self) -> ThinkingPolicy {
                ThinkingPolicy::AlwaysOnBudgetFromEffort
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
                unreachable!()
            }
            fn begin_decode(&mut self, _setup: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(DummyDecode)
            }
            fn stream_emitter(&self) -> Box<dyn StreamEmitter> {
                Box::new(DefaultStreamEmitter)
            }
            fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
                Ok(ChatResult {
                    text: "ok".to_string(),
                    tool_calls: Vec::new(),
                    thinking: None,
                    thinking_enabled: args.thinking_enabled,
                    num_tokens: args.generated_tokens.len() as u32,
                    prompt_tokens: args.prompt_tokens,
                    reasoning_tokens: args.reasoning.tokens,
                    reasoning_close: args.reasoning.close_name(),
                    reasoning_cut_at: args.reasoning.cut_at,
                    reasoning_cycle_period: args.reasoning.cycle_period,
                    reasoning_stray_closes: args.reasoning.reported_stray_closes(),
                    finish_reason: args.finish_reason,
                    raw_text: String::new(),
                    public_raw_text: None,
                    cached_tokens: 0,
                    performance: None,
                    prompt_parts: None,
                })
            }
        }

        impl DsparkBackend for MockAlwaysOnFlatBackend {
            type DsparkDecode<'a>
                = FlatScriptStepper
            where
                Self: 'a;

            fn begin_dspark_decode(
                &mut self,
                _block_size: usize,
            ) -> Result<Self::DsparkDecode<'_>> {
                Ok(FlatScriptStepper {
                    step: 0,
                    emit_open_on_cycle0: false,
                })
            }
        }

        impl mlx_core::engine::dspark_turn::FlatDsparkBackend for MockAlwaysOnFlatBackend {
            const OVERWRITE_THINKING_ENABLED: bool = false;

            fn prepare_flat_dspark_turn(
                &mut self,
                tokens: &[u32],
                _params: &ChatParams,
                _is_delta: bool,
            ) -> Result<mlx_core::engine::dspark_turn::FlatDsparkPrefix> {
                Ok(mlx_core::engine::dspark_turn::FlatDsparkPrefix {
                    prefill_tokens: tokens.to_vec(),
                    cached_prefix_len: 0,
                    prior_cached_len: 0,
                    block_size: 4,
                })
            }

            fn flat_prefill_with_draft_state(
                &mut self,
                _prefix: &mlx_core::engine::dspark_turn::FlatDsparkPrefix,
                _stream: Stream,
            ) -> Result<MxArray> {
                Ok(one_hot_1d(ANSWER))
            }

            fn fail_closed_flat_dspark(&mut self, error: Error) -> Error {
                error
            }

            fn finish_flat_dspark_turn(
                &mut self,
                _tokens: &[u32],
                _generated_tokens: &[u32],
                _finish_reason: &str,
                _last_in_cache: bool,
                _is_delta: bool,
                _reuse_cache: bool,
                _stream: Stream,
            ) -> Result<()> {
                Ok(())
            }
        }

        let tok = tiny_tokenizer();
        let prompt = [1u32, 2];
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: false,
            decoder: DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        };
        let media = MediaInputs {
            images: &[],
            audio: &[],
        };

        for (effort, expected_public, expect_budget_cut) in [
            (Some("none"), false, true),
            (Some("0"), false, true),
            (Some("0.0"), false, true),
            (Some("-0.0"), false, true),
            (Some("low"), true, false),
            (None, true, false),
        ] {
            let cfg = ChatConfig {
                max_new_tokens: Some(6),
                temperature: Some(0.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
                mtp_depth: Some(3),
                reasoning_effort: effort.map(str::to_string),
                ..ChatConfig::default()
            };
            let params = mlx_core::engine::params::extract_chat_params(&cfg);
            let mut backend = MockOpenTokenFlatBackend {
                tok: tok.clone(),
                emit_open_on_cycle0: expect_budget_cut,
            };
            let thinking: ThinkingSetup = backend.thinking_setup(&cfg);
            assert!(
                thinking.enabled,
                "OpenTokenHonoring must keep tracker armed for effort={effort:?}"
            );
            if expect_budget_cut {
                assert_eq!(thinking.budget, Some(0));
            }

            // Sync turn
            let mut sync_args = WholeTurnArgs {
                tokens: &prompt,
                tokenizer: &tok,
                eos_id: EOS,
                config: &cfg,
                params: &params,
                thinking,
                plan,
                sink: None,
                cancelled: None,
                media,
            };
            let out =
                mlx_core::engine::dspark_turn::run_flat_dspark_turn(&mut backend, &mut sync_args)
                    .expect("sync turn");
            let TurnOutput::Complete(result) = out else {
                panic!("sync turn must return TurnOutput::Complete");
            };
            assert_eq!(
                result.thinking_enabled, expected_public,
                "sync flat DSpark thinking_enabled mismatch for effort={effort:?}"
            );
            if expect_budget_cut {
                assert_eq!(
                    result.reasoning_tokens, 0,
                    "budget=0 open_id masking must prevent any reasoning tokens for effort={effort:?}"
                );
                assert_eq!(
                    result.reasoning_close.as_deref(),
                    None,
                    "masked open_id must prevent entering thinking when effort={effort:?}"
                );
                assert_eq!(result.reasoning_cut_at, None);
            }

            // Streaming turn
            let sink = RecordingSink {
                chunks: Mutex::new(Vec::new()),
            };
            let cancel = AtomicBool::new(false);
            let mut stream_args = WholeTurnArgs {
                tokens: &prompt,
                tokenizer: &tok,
                eos_id: EOS,
                config: &cfg,
                params: &params,
                thinking,
                plan,
                sink: Some(&sink),
                cancelled: Some(&cancel),
                media,
            };
            let out =
                mlx_core::engine::dspark_turn::run_flat_dspark_turn(&mut backend, &mut stream_args)
                    .expect("stream turn");
            assert!(matches!(out, TurnOutput::Streamed));
            let chunks = sink.chunks.lock().unwrap();
            let done = chunks.iter().find(|c| c.done).expect("terminal chunk");
            assert_eq!(
                done.thinking_enabled,
                Some(expected_public),
                "streaming flat DSpark terminal thinking_enabled mismatch for effort={effort:?}"
            );
            if expect_budget_cut {
                assert_eq!(done.reasoning_close.as_deref(), None);
                assert_eq!(done.reasoning_cut_at, None);
            }
        }

        // Guard AlwaysOnBudgetFromEffort (Muse-Glimmer) OVERWRITE_THINKING_ENABLED = false:
        // reasoning_effort = "none" must still report thinking_enabled = true on sync & stream.
        let none_cfg = ChatConfig {
            max_new_tokens: Some(2),
            temperature: Some(0.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
            reasoning_effort: Some("none".to_string()),
            ..ChatConfig::default()
        };
        let params = mlx_core::engine::params::extract_chat_params(&none_cfg);
        let mut always_on = MockAlwaysOnFlatBackend { tok: tok.clone() };
        let thinking = always_on.thinking_setup(&none_cfg);
        assert!(thinking.enabled);
        let mut sync_args = WholeTurnArgs {
            tokens: &prompt,
            tokenizer: &tok,
            eos_id: EOS,
            config: &none_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media,
        };
        let TurnOutput::Complete(res) =
            mlx_core::engine::dspark_turn::run_flat_dspark_turn(&mut always_on, &mut sync_args)
                .expect("always-on sync")
        else {
            panic!("expected Complete");
        };
        assert!(
            res.thinking_enabled,
            "AlwaysOnBudgetFromEffort with OVERWRITE_THINKING_ENABLED=false must keep thinking_enabled=true"
        );

        let sink = RecordingSink {
            chunks: Mutex::new(Vec::new()),
        };
        let cancel = AtomicBool::new(false);
        let mut stream_args = WholeTurnArgs {
            tokens: &prompt,
            tokenizer: &tok,
            eos_id: EOS,
            config: &none_cfg,
            params: &params,
            thinking,
            plan,
            sink: Some(&sink),
            cancelled: Some(&cancel),
            media,
        };
        let out =
            mlx_core::engine::dspark_turn::run_flat_dspark_turn(&mut always_on, &mut stream_args)
                .expect("always-on stream");
        assert!(matches!(out, TurnOutput::Streamed));
        let chunks = sink.chunks.lock().unwrap();
        let done = chunks.iter().find(|c| c.done).expect("terminal chunk");
        assert_eq!(done.thinking_enabled, Some(true));
    }

    #[test]
    fn host_ids_with_device_draft_sparse_works_across_all_accept_paths() {
        use mlx_core::engine::backend::DeviceSparseRows;
        use rand::SeedableRng;

        let vocab = 64usize;
        let draft_len = 3usize;
        let k_width = 8usize;

        let mut logit_vals = vec![0.0f32; (draft_len + 1) * vocab];
        for row in 0..=draft_len {
            for col in 0..vocab {
                logit_vals[row * vocab + col] = match col {
                    0..=3 => 2.4 - 0.25 * col as f32 + 0.1 * row as f32,
                    4..=7 => 1.1 - 0.05 * (col - 4) as f32,
                    _ => -2.5,
                };
            }
        }
        let logits =
            MxArray::from_float32(&logit_vals, &[1, (draft_len + 1) as i64, vocab as i64]).unwrap();

        let draft_ids = vec![0i32, 2, 5];
        let mut flat_ids = Vec::with_capacity(draft_len * k_width);
        let mut flat_probs = Vec::with_capacity(draft_len * k_width);
        let mut host_sparse_rows = Vec::with_capacity(draft_len);
        for row in 0..draft_len {
            let ids_row: Vec<i32> = (0..k_width as i32).collect();
            let raw_w: Vec<f32> = (0..k_width)
                .map(|c| 1.0 + ((c + row) % 4) as f32 * 0.5)
                .collect();
            let sum: f32 = raw_w.iter().sum();
            let probs_f32: Vec<f32> = raw_w.iter().map(|&w| w / sum).collect();
            let probs_f64: Vec<f64> = probs_f32.iter().map(|&p| f64::from(p)).collect();
            flat_ids.extend_from_slice(&ids_row);
            flat_probs.extend_from_slice(&probs_f32);
            host_sparse_rows.push(
                mlx_core::sampling::SparseDistribution::from_parts(ids_row, probs_f64, vocab)
                    .unwrap(),
            );
        }

        let make_dev_sparse = || DeviceSparseRows {
            ids: MxArray::from_int32(&flat_ids, &[draft_len as i64, k_width as i64]).unwrap(),
            probs: MxArray::from_float32(&flat_probs, &[draft_len as i64, k_width as i64]).unwrap(),
            vocab_size: vocab,
        };
        let make_dfly2_style_prop = |ids: Vec<i32>| DsparkProposal {
            draft_ids: ids,
            device_draft_ids: None,
            device_draft_sparse: Some(make_dev_sparse()),
            draft_dists: Vec::new(),
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };
        let make_host_sparse_prop = |ids: Vec<i32>| DsparkProposal {
            draft_ids: ids,
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: Vec::new(),
            draft_sparse_dists: host_sparse_rows.clone(),
            keep_probabilities: None,
        };

        let base_p =
            mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
                temperature: Some(0.8),
                top_k: Some(16),
                top_p: Some(0.95),
                min_p: Some(0.0),
                ..mlx_core::engine::types::ChatConfig::default()
            });
        let mut pen_p = base_p.clone();
        pen_p.repetition_penalty = 1.25;
        pen_p.repetition_context_size = 64;
        pen_p.presence_penalty = 0.2;
        pen_p.presence_context_size = 64;
        pen_p.frequency_penalty = 0.15;
        pen_p.frequency_context_size = 64;
        let hist = vec![0u32, 1, 1];

        // 1. submit_sampled_rows: host draft_ids + GPU device_draft_sparse matches host sparse exactly.
        if mlx_core::engine::dspark_turn::sampled_rows_take(&base_p) {
            let mut p_dev = make_dfly2_style_prop(draft_ids.clone());
            let mut p_host = make_host_sparse_prop(draft_ids.clone());
            let mut rng_dev = rand::rngs::StdRng::seed_from_u64(0x1001);
            let mut rng_host = rand::rngs::StdRng::seed_from_u64(0x1001);
            let r_dev = mlx_core::engine::dspark_turn::submit_sampled_rows(
                &logits,
                &p_dev,
                &base_p,
                &mut rng_dev,
            )
            .unwrap()
            .expect("submit_sampled_rows must accept host draft_ids + device_draft_sparse");
            let r_host = mlx_core::engine::dspark_turn::submit_sampled_rows(
                &logits,
                &p_host,
                &base_p,
                &mut rng_host,
            )
            .unwrap()
            .expect("submit_sampled_rows must accept host sparse");
            MxArray::eval_arrays_with_context(
                &[r_dev.records(), r_host.records()],
                "test_host_ids_device_sparse_sampled_rows",
            )
            .unwrap();
            assert_eq!(
                r_dev.accept(&mut p_dev, None).unwrap(),
                r_host.accept(&mut p_host, None).unwrap(),
                "submit_sampled_rows parity for host draft_ids + device_draft_sparse"
            );
            assert!(p_dev.device_draft_sparse.is_none());
        }

        // 2. submit_dense_sampled_lane:
        //    (a) unpenalized uncut, (b) active repetition/presence/frequency penalty,
        //    (c) active mid-block thinking cut (any_forced_draft = true -> no panic!),
        //    (d) all-forced thinking cut.
        let mid_cut = ReasoningTracker::new(true, Some(1), &[40, 41]).thinking_cut();
        let all_cut = ReasoningTracker::new(true, Some(0), &[40, 41, 42, 43]).thinking_cut();
        let cases: Vec<(&str, Vec<i32>, &[u32], &ChatParams, Option<&ThinkingCut>)> = vec![
            ("uncut", draft_ids.clone(), &[], &base_p, None),
            ("penalized", draft_ids.clone(), &hist, &pen_p, None),
            (
                "mid_block_cut_penalized",
                vec![0, 40, 41],
                &hist,
                &pen_p,
                mid_cut.as_ref(),
            ),
            (
                "all_forced_cut",
                vec![40, 41, 42],
                &hist,
                &pen_p,
                all_cut.as_ref(),
            ),
        ];
        for (name, ids, h, params, cut) in cases {
            let mut p_dev = make_dfly2_style_prop(ids.clone());
            let mut p_host = make_host_sparse_prop(ids);
            let mut rng_dev = rand::rngs::StdRng::seed_from_u64(0x2002);
            let mut rng_host = rand::rngs::StdRng::seed_from_u64(0x2002);
            let l_dev =
                submit_dense_sampled_lane(&logits, &p_dev, h, params, &mut rng_dev, cut).unwrap();
            let l_host =
                submit_dense_sampled_lane(&logits, &p_host, h, params, &mut rng_host, cut).unwrap();
            let mut roots = Vec::new();
            l_dev.push_eval_arrays(&mut roots);
            l_host.push_eval_arrays(&mut roots);
            MxArray::eval_arrays_with_context(&roots, "test_host_ids_device_sparse_dense_lane")
                .unwrap();
            let out_dev = l_dev.accept(&mut p_dev).unwrap();
            let out_host = l_host.accept(&mut p_host).unwrap();
            assert_eq!(
                out_dev, out_host,
                "submit_dense_sampled_lane parity failed for case '{name}'"
            );
            assert!(p_dev.device_draft_sparse.is_none());
        }

        // 3. accept_device_sampled: host draft_ids + device_draft_sparse matches full device ids + sparse.
        {
            let mut p_host_ids = make_dfly2_style_prop(draft_ids.clone());
            let mut p_dev_ids = DsparkProposal {
                draft_ids: Vec::new(),
                device_draft_ids: Some(
                    MxArray::from_int32(&draft_ids, &[draft_len as i64]).unwrap(),
                ),
                device_draft_sparse: Some(make_dev_sparse()),
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            };
            let mut rng_a = rand::rngs::StdRng::seed_from_u64(0x3003);
            let mut rng_b = rand::rngs::StdRng::seed_from_u64(0x3003);
            let out_a = mlx_core::engine::dspark_turn::accept_device_sampled(
                &logits,
                &mut p_host_ids,
                &base_p,
                &mut rng_a,
            )
            .unwrap();
            let out_b = mlx_core::engine::dspark_turn::accept_device_sampled(
                &logits,
                &mut p_dev_ids,
                &base_p,
                &mut rng_b,
            )
            .unwrap();
            assert_eq!(
                out_a, out_b,
                "accept_device_sampled parity for host draft_ids + device_draft_sparse"
            );
            assert!(p_host_ids.device_draft_sparse.is_none());
            assert_eq!(p_host_ids.draft_ids, draft_ids);
        }

        // 4. accept_dspark_proposal host fallback materializes device_draft_sparse seamlessly
        //    under unpenalized, penalized, and thinking-cut regimes.
        for (name, ids, h, params, cut) in [
            ("unpenalized", draft_ids.clone(), &[][..], &base_p, None),
            ("penalized", draft_ids.clone(), &hist[..], &pen_p, None),
            (
                "mid_block_cut",
                vec![0, 40, 41],
                &hist[..],
                &pen_p,
                mid_cut.as_ref(),
            ),
        ] {
            let mut p_dev = make_dfly2_style_prop(ids.clone());
            let mut p_host = make_host_sparse_prop(ids);
            let mut rng_dev = rand::rngs::StdRng::seed_from_u64(0x4004);
            let mut rng_host = rand::rngs::StdRng::seed_from_u64(0x4004);
            let out_dev =
                accept_dspark_proposal(&logits, &mut p_dev, h, params, &mut rng_dev, cut).unwrap();
            let out_host =
                accept_dspark_proposal(&logits, &mut p_host, h, params, &mut rng_host, cut)
                    .unwrap();
            assert_eq!(
                out_dev, out_host,
                "accept_dspark_proposal fallback parity failed for case '{name}'"
            );
            assert!(p_dev.device_draft_sparse.is_none());
            assert_eq!(p_dev.draft_sparse_dists.len(), draft_len);
        }
    }

    #[test]
    fn materialize_draft_ids_only_keeps_lazy_device_sparse_for_dense_sampled_lane() {
        use mlx_core::engine::backend::DeviceSparseRows;
        use rand::SeedableRng;

        let vocab = 48usize;
        let draft_len = 4usize;
        let k_width = 8usize;
        let logits_vals: Vec<f32> = (0..(draft_len + 1) * vocab)
            .map(|i| ((i * 19 + 5) % 23) as f32 * 0.14 - 1.5)
            .collect();
        let logits =
            MxArray::from_float32(&logits_vals, &[1, (draft_len + 1) as i64, vocab as i64])
                .unwrap();

        let draft_ids = vec![2i32, 11, 20, 29];
        let mut flat_ids = Vec::with_capacity(draft_len * k_width);
        let mut flat_probs = Vec::with_capacity(draft_len * k_width);
        let mut host_sparse_rows = Vec::with_capacity(draft_len);
        for row in 0..draft_len {
            let base = (row * 9) as i32;
            let ids_row: Vec<i32> = (0..k_width)
                .map(|j| (base + j as i32) % vocab as i32)
                .collect();
            let raw_w: Vec<f32> = (0..k_width)
                .map(|j| 1.0 / ((j + 1) as f32 + 0.25 * row as f32))
                .collect();
            let sum: f32 = raw_w.iter().sum();
            let probs_f32: Vec<f32> = raw_w.iter().map(|&w| w / sum).collect();
            let probs_f64: Vec<f64> = probs_f32.iter().map(|&p| f64::from(p)).collect();
            flat_ids.extend_from_slice(&ids_row);
            flat_probs.extend_from_slice(&probs_f32);
            host_sparse_rows.push(
                mlx_core::sampling::SparseDistribution::from_parts(ids_row, probs_f64, vocab)
                    .unwrap(),
            );
        }

        // Inkling-2-Mini default (`top_k = 0`) and penalized sampled configs both
        // route through `submit_dense_sampled_lane`.
        let topk0_p =
            mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
                temperature: Some(0.8),
                top_k: Some(0),
                top_p: Some(0.95),
                min_p: Some(0.0),
                ..mlx_core::engine::types::ChatConfig::default()
            });
        let mut pen_topk0_p = topk0_p.clone();
        pen_topk0_p.repetition_penalty = 1.2;
        pen_topk0_p.presence_penalty = 0.15;
        let hist = [2u32, 11, 11, 5];

        for (label, params, h) in [
            ("top_k_0_unpenalized", &topk0_p, &[][..]),
            ("top_k_0_penalized", &pen_topk0_p, &hist[..]),
        ] {
            let lazy_dev_ids = MxArray::from_int32(&draft_ids, &[draft_len as i64])
                .unwrap()
                .add(&MxArray::scalar_int(0).unwrap())
                .unwrap();
            let lazy_sparse_ids =
                MxArray::from_int32(&flat_ids, &[draft_len as i64, k_width as i64])
                    .unwrap()
                    .add(&MxArray::scalar_int(0).unwrap())
                    .unwrap();
            let lazy_sparse_probs =
                MxArray::from_float32(&flat_probs, &[draft_len as i64, k_width as i64])
                    .unwrap()
                    .add(&MxArray::scalar_float(0.0).unwrap())
                    .unwrap();
            assert!(!lazy_sparse_ids.is_available() && !lazy_sparse_probs.is_available());

            let mut p_dev = DsparkProposal {
                draft_ids: Vec::new(),
                device_draft_ids: Some(lazy_dev_ids),
                device_draft_sparse: Some(DeviceSparseRows {
                    ids: lazy_sparse_ids,
                    probs: lazy_sparse_probs,
                    vocab_size: vocab,
                }),
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            };
            p_dev.materialize_draft_ids_only().unwrap();
            assert_eq!(p_dev.draft_ids, draft_ids);
            assert!(p_dev.draft_sparse_dists.is_empty());
            let sparse_ref = p_dev
                .device_draft_sparse
                .as_ref()
                .expect("device_draft_sparse must stay on device after materialize_draft_ids_only");
            assert!(
                !sparse_ref.ids.is_available() && !sparse_ref.probs.is_available(),
                "{label}: materialize_draft_ids_only must not force-eval device_draft_sparse"
            );

            let mut p_host = DsparkProposal {
                draft_ids: draft_ids.clone(),
                device_draft_ids: None,
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists: host_sparse_rows.clone(),
                keep_probabilities: None,
            };

            let mut rng_dev = rand::rngs::StdRng::seed_from_u64(0x5005);
            let mut rng_host = rand::rngs::StdRng::seed_from_u64(0x5005);
            let lane_dev =
                submit_dense_sampled_lane(&logits, &p_dev, h, params, &mut rng_dev, None).unwrap();
            // Even building the lazy accept graph must not sync device_draft_sparse to CPU!
            let sparse_after_submit = p_dev.device_draft_sparse.as_ref().unwrap();
            assert!(
                !sparse_after_submit.ids.is_available()
                    && !sparse_after_submit.probs.is_available(),
                "{label}: submit_dense_sampled_lane must keep device_draft_sparse lazy on GPU"
            );
            let lane_host =
                submit_dense_sampled_lane(&logits, &p_host, h, params, &mut rng_host, None)
                    .unwrap();
            let mut roots = Vec::new();
            lane_dev.push_eval_arrays(&mut roots);
            lane_host.push_eval_arrays(&mut roots);
            MxArray::eval_arrays_with_context(&roots, "test_zero_bounce_dense_sampled_lane")
                .unwrap();
            assert_eq!(
                lane_dev.accept(&mut p_dev).unwrap(),
                lane_host.accept(&mut p_host).unwrap(),
                "{label}: GPU vectorized DeviceSparseRows must match host sparse scatter bit-for-bit"
            );
            assert!(p_dev.device_draft_sparse.is_none());
        }
    }

    #[test]
    fn submit_dense_sampled_lane_device_draft_ids_with_dense_dists_zero_sync_parity() {
        use rand::SeedableRng;

        let vocab = 16usize;
        let draft_len = 4usize;
        let mut raw_logits = Vec::with_capacity((draft_len + 1) * vocab);
        for row in 0..=draft_len {
            for col in 0..vocab {
                raw_logits.push(((row * 7 + col * 3) % 13) as f32 * 0.25 - 1.2);
            }
        }
        let logits =
            MxArray::from_float32(&raw_logits, &[1, (draft_len + 1) as i64, vocab as i64]).unwrap();
        let draft_ids = vec![3i32, 7, 1, 12];

        let mut host_dists = Vec::with_capacity(draft_len);
        let mut lazy_dists = Vec::with_capacity(draft_len);
        for row in 0..draft_len {
            let mut vals = vec![0.0f32; vocab];
            let mut sum = 0.0f32;
            for (col, slot) in vals.iter_mut().enumerate() {
                let w = (((row * 5 + col * 11) % 17) as f32 + 1.0) * 0.1;
                *slot = w;
                sum += w;
            }
            for slot in &mut vals {
                *slot /= sum;
            }
            let host_arr = MxArray::from_float32(&vals, &[vocab as i64]).unwrap();
            let lazy_arr = host_arr.add(&MxArray::scalar_float(0.0).unwrap()).unwrap();
            assert!(!lazy_arr.is_available());
            host_dists.push(host_arr);
            lazy_dists.push(lazy_arr);
        }

        let lazy_dev_ids = MxArray::from_int32(&draft_ids, &[draft_len as i64])
            .unwrap()
            .add(&MxArray::scalar_int(0).unwrap())
            .unwrap();
        assert!(!lazy_dev_ids.is_available());

        let params =
            mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
                temperature: Some(0.8),
                top_k: Some(0),
                top_p: Some(0.95),
                min_p: Some(0.0),
                ..mlx_core::engine::types::ChatConfig::default()
            });

        let mut p_dev = DsparkProposal {
            draft_ids: Vec::new(),
            device_draft_ids: Some(lazy_dev_ids),
            device_draft_sparse: None,
            draft_dists: lazy_dists,
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };
        let mut p_host = DsparkProposal {
            draft_ids: draft_ids.clone(),
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: host_dists,
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };

        let syncs_before =
            mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
        let mut rng_dev = rand::rngs::StdRng::seed_from_u64(0xD3A5_2B01);
        let mut rng_host = rand::rngs::StdRng::seed_from_u64(0xD3A5_2B01);
        let lane_dev =
            submit_dense_sampled_lane(&logits, &p_dev, &[], &params, &mut rng_dev, None).unwrap();
        let syncs_after =
            mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
        assert_eq!(
            syncs_before, syncs_after,
            "submit_dense_sampled_lane must not synchronize when given device_draft_ids + draft_dists"
        );
        assert!(
            !p_dev.device_draft_ids.as_ref().unwrap().is_available(),
            "device_draft_ids must remain lazy until unified wave eval"
        );
        assert!(
            p_dev.draft_dists.iter().all(|d| !d.is_available()),
            "dense draft_dists must remain lazy until unified wave eval"
        );
        let lane_host =
            submit_dense_sampled_lane(&logits, &p_host, &[], &params, &mut rng_host, None).unwrap();

        let mut roots = Vec::new();
        lane_dev.push_eval_arrays(&mut roots);
        roots.push(p_dev.device_draft_ids.as_ref().unwrap());
        lane_host.push_eval_arrays(&mut roots);
        MxArray::eval_arrays_with_context(&roots, "test_device_dense_sampled_lane").unwrap();

        let dev_res = lane_dev.accept(&mut p_dev).unwrap();
        let host_res = lane_host.accept(&mut p_host).unwrap();
        assert_eq!(
            dev_res, host_res,
            "device_draft_ids + dense draft_dists must match host draft_ids bit-for-bit"
        );
        assert_eq!(p_dev.draft_ids, draft_ids);

        // Penalized turns with unmaterialized device_draft_ids must still be rejected.
        let mut pen_params = params.clone();
        pen_params.repetition_penalty = 1.2;
        let lazy_pen_ids = MxArray::from_int32(&draft_ids, &[draft_len as i64]).unwrap();
        let p_pen = DsparkProposal {
            draft_ids: Vec::new(),
            device_draft_ids: Some(lazy_pen_ids),
            device_draft_sparse: None,
            draft_dists: p_host.draft_dists.clone(),
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };
        let mut rng_pen = rand::rngs::StdRng::seed_from_u64(0x99);
        assert!(
            submit_dense_sampled_lane(&logits, &p_pen, &[1, 2], &pen_params, &mut rng_pen, None)
                .is_err(),
            "penalized dense turn with unmaterialized device_draft_ids must be rejected"
        );
    }

    #[test]
    fn bf16_sampled_rows_matches_float32_bit_for_bit() {
        use rand::{RngExt, SeedableRng};
        if !mlx_core::accelerator::metal_ops_available()
            || !unsafe { mlx_sys::mlx_dflash2_sampled_rows_supported() }
        {
            return;
        }
        let vocab = 2048usize;
        let draft_len = 4usize;
        let rows = draft_len + 1;
        let mut raw = vec![0.0f32; rows * vocab];
        let mut s = 0xB16F_2026u64;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 8.0 - 4.0
        };
        for r in 0..rows {
            for v in 0..vocab {
                raw[r * vocab + v] = next();
            }
            // Plant sharp peaks + exact ties + -inf to exercise every search/finalize branch.
            raw[r * vocab + (r * 37 + 5)] = 9.5;
            raw[r * vocab + (r * 37 + 6)] = 9.5;
            raw[r * vocab + (r * 37 + 19)] = 8.25;
            raw[r * vocab + (r * 37 + 23)] = f32::NEG_INFINITY;
        }
        let logits_bf16 = MxArray::from_float32(&raw, &[rows as i64, vocab as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let logits_f32 = logits_bf16.astype(DType::Float32).unwrap();
        MxArray::eval_arrays(&[&logits_bf16, &logits_f32]).unwrap();

        let draft_ids: Vec<i32> = (0..draft_len).map(|r| (r * 37 + 5) as i32).collect();
        let cand_width = 8usize;
        let mut cand_ids = vec![-1i32; draft_len * cand_width];
        let mut cand_probs = vec![0.0f32; draft_len * cand_width];
        for r in 0..draft_len {
            for c in 0..cand_width {
                cand_ids[r * cand_width + c] = (r * 37 + 5 + c) as i32;
                cand_probs[r * cand_width + c] = 0.08 + 0.01 * c as f32;
            }
        }
        let proposal = DsparkProposal {
            draft_ids: Vec::new(),
            device_draft_ids: Some(MxArray::from_int32(&draft_ids, &[draft_len as i64]).unwrap()),
            device_draft_sparse: Some(mlx_core::engine::backend::DeviceSparseRows {
                ids: MxArray::from_int32(&cand_ids, &[draft_len as i64, cand_width as i64])
                    .unwrap(),
                probs: MxArray::from_float32(&cand_probs, &[draft_len as i64, cand_width as i64])
                    .unwrap(),
                vocab_size: vocab,
            }),
            draft_dists: Vec::new(),
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        };

        let configs = [
            ("top_k_only", 0.8, 32, 1.0, 0.0),
            ("top_k_top_p_min_p", 0.9, 64, 0.92, 0.05),
            ("full_vocab_unfiltered", 1.1, 0, 1.0, 0.0),
            ("full_vocab_top_p", 0.7, 0, 0.9, 0.0),
            ("full_vocab_min_p", 0.85, 0, 1.0, 0.08),
            ("full_vocab_top_p_min_p", 0.65, 0, 0.88, 0.04),
        ];

        for (label, temp, top_k, top_p, min_p) in configs {
            let params = mlx_core::engine::params::extract_chat_params(
                &mlx_core::engine::types::ChatConfig {
                    temperature: Some(temp),
                    top_k: Some(top_k),
                    top_p: Some(top_p),
                    min_p: Some(min_p),
                    ..mlx_core::engine::types::ChatConfig::default()
                },
            );
            let mut rng_bf16 = rand::rngs::StdRng::seed_from_u64(0xCAFE_0001 ^ top_k as u64);
            let mut rng_f32 = rand::rngs::StdRng::seed_from_u64(0xCAFE_0001 ^ top_k as u64);

            let res_bf16 = submit_sampled_rows(&logits_bf16, &proposal, &params, &mut rng_bf16)
                .unwrap()
                .expect("bf16 submit_sampled_rows must take Metal path");
            let res_f32 = submit_sampled_rows(&logits_f32, &proposal, &params, &mut rng_f32)
                .unwrap()
                .expect("f32 submit_sampled_rows must take Metal path");

            let rec_bf16: Vec<u32> = res_bf16
                .records()
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let rec_f32: Vec<u32> = res_f32
                .records()
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                rec_bf16, rec_f32,
                "BF16 vs F32 mlx_dflash2_sampled_rows record bits diverged for {label}"
            );
            assert_eq!(
                rng_bf16.random::<u64>(),
                rng_f32.random::<u64>(),
                "RNG progression must match for {label}"
            );
        }
    }

    #[test]
    fn batched_multi_lane_sampled_rows_matches_per_lane_bit_for_bit() {
        use rand::{RngExt, SeedableRng};
        if !(mlx_core::accelerator::metal_ops_available()
            || mlx_core::accelerator::cuda_ops_available())
            || !unsafe { mlx_sys::mlx_dflash2_sampled_rows_supported() }
        {
            return;
        }
        let vocab = 1536usize;
        // 4 heterogeneous-length lanes: draft_len = 3 (width 16), 0 (bonus-only!), 5 (width 8), 2 (host sparse, width 4).
        let lane_specs: [(usize, usize, bool); 4] =
            [(3, 16, true), (0, 0, true), (5, 8, true), (2, 4, false)];
        let expected_rows: Vec<usize> = lane_specs.iter().map(|&(d, _, _)| d + 1).collect();
        let total_rows: usize = expected_rows.iter().sum();

        let mut raw = vec![0.0f32; total_rows * vocab];
        let mut s = 0x5A11_7B0Du64;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 6.0 - 3.0
        };
        for r in 0..total_rows {
            for v in 0..vocab {
                raw[r * vocab + v] = next();
            }
            raw[r * vocab + (r * 29 + 3) % vocab] = 8.5;
            raw[r * vocab + (r * 29 + 7) % vocab] = 7.75;
        }
        let logits_bf16 = MxArray::from_float32(&raw, &[total_rows as i64, 1, vocab as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        MxArray::eval_arrays(&[&logits_bf16]).unwrap();

        let make_proposals = || -> Vec<DsparkProposal> {
            let mut offset = 0usize;
            lane_specs
                .iter()
                .map(|&(draft_len, width, on_device)| {
                    let base_row = offset;
                    offset += draft_len + 1;
                    if draft_len == 0 {
                        return DsparkProposal {
                            draft_ids: Vec::new(),
                            device_draft_ids: None,
                            device_draft_sparse: None,
                            draft_dists: Vec::new(),
                            draft_sparse_dists: Vec::new(),
                            keep_probabilities: None,
                        };
                    }
                    let draft_ids: Vec<i32> = (0..draft_len)
                        .map(|i| (((base_row + i) * 29 + 3) % vocab) as i32)
                        .collect();
                    if on_device {
                        let mut cids = vec![-1i32; draft_len * width];
                        let mut cprobs = vec![0.0f32; draft_len * width];
                        for i in 0..draft_len {
                            for c in 0..width {
                                cids[i * width + c] =
                                    (((base_row + i) * 29 + 3 + c * 2) % vocab) as i32;
                                cprobs[i * width + c] = 0.04 + 0.01 * (c % 5) as f32;
                            }
                        }
                        DsparkProposal {
                            draft_ids: Vec::new(),
                            device_draft_ids: Some(
                                MxArray::from_int32(&draft_ids, &[draft_len as i64]).unwrap(),
                            ),
                            device_draft_sparse: Some(
                                mlx_core::engine::backend::DeviceSparseRows {
                                    ids: MxArray::from_int32(
                                        &cids,
                                        &[draft_len as i64, width as i64],
                                    )
                                    .unwrap(),
                                    probs: MxArray::from_float32(
                                        &cprobs,
                                        &[draft_len as i64, width as i64],
                                    )
                                    .unwrap(),
                                    vocab_size: vocab,
                                },
                            ),
                            draft_dists: Vec::new(),
                            draft_sparse_dists: Vec::new(),
                            keep_probabilities: None,
                        }
                    } else {
                        let sparse_dists = (0..draft_len)
                            .map(|i| {
                                let ids: Vec<i32> = (0..width)
                                    .map(|c| (((base_row + i) * 29 + 3 + c * 2) % vocab) as i32)
                                    .collect();
                                let probs: Vec<f64> =
                                    (0..width).map(|c| 0.1 + 0.05 * c as f64).collect();
                                mlx_core::sampling::SparseDistribution::from_parts(
                                    ids, probs, vocab,
                                )
                                .unwrap()
                            })
                            .collect();
                        DsparkProposal {
                            draft_ids,
                            device_draft_ids: None,
                            device_draft_sparse: None,
                            draft_dists: Vec::new(),
                            draft_sparse_dists: sparse_dists,
                            keep_probabilities: None,
                        }
                    }
                })
                .collect()
        };

        for (label, temp, top_k, top_p, min_p) in [
            ("top_k_filtered", 0.85, 48, 0.92, 0.05),
            ("full_vocab_unfiltered", 1.0, 0, 1.0, 0.0),
            ("full_vocab_top_p_min_p", 0.75, 0, 0.9, 0.04),
            ("full_vocab_min_p_only", 0.9, 0, 1.0, 0.06),
        ] {
            let params = mlx_core::engine::params::extract_chat_params(
                &mlx_core::engine::types::ChatConfig {
                    temperature: Some(temp),
                    top_k: Some(top_k),
                    top_p: Some(top_p),
                    min_p: Some(min_p),
                    ..mlx_core::engine::types::ChatConfig::default()
                },
            );
            let mut props_batched = make_proposals();
            let mut props_single = make_proposals();
            let mut rngs_batched: Vec<rand::rngs::StdRng> = (0..lane_specs.len())
                .map(|i| rand::rngs::StdRng::seed_from_u64(0x1234_0000 + i as u64))
                .collect();
            let mut rngs_single: Vec<rand::rngs::StdRng> = (0..lane_specs.len())
                .map(|i| rand::rngs::StdRng::seed_from_u64(0x1234_0000 + i as u64))
                .collect();

            let prop_refs: Vec<&DsparkProposal> = props_batched.iter().collect();
            let dispatches_before = TEST_SAMPLED_ROWS_BATCHED_DISPATCHES.with(std::cell::Cell::get);
            let batched_rows = submit_sampled_rows_batched(
                &logits_bf16,
                &prop_refs,
                &expected_rows,
                &params,
                |idx, rows, draft_len| {
                    let rng = &mut rngs_batched[idx];
                    let draws: Vec<f32> = (0..rows).map(|_| rng.random::<f32>()).collect();
                    let coins: Vec<f64> = (0..draft_len).map(|_| rng.random::<f64>()).collect();
                    Ok((draws, coins))
                },
            )
            .unwrap()
            .expect("submit_sampled_rows_batched must take homogeneous Metal/CUDA wave");
            let dispatches_after = TEST_SAMPLED_ROWS_BATCHED_DISPATCHES.with(std::cell::Cell::get);
            assert_eq!(
                dispatches_after,
                dispatches_before + 1,
                "{label}: expected exactly ONE batched kernel dispatch"
            );

            let mut offset = 0i64;
            let mut single_rows = Vec::with_capacity(lane_specs.len());
            for (i, &rows) in expected_rows.iter().enumerate() {
                let slice = logits_bf16
                    .slice_axis(0, offset, offset + rows as i64)
                    .unwrap();
                offset += rows as i64;
                single_rows.push(
                    submit_sampled_rows(&slice, &props_single[i], &params, &mut rngs_single[i])
                        .unwrap()
                        .expect("per-lane submit_sampled_rows must succeed"),
                );
            }

            for (i, ((b_lane, s_lane), (b_prop, s_prop))) in batched_rows
                .into_iter()
                .zip(single_rows)
                .zip(props_batched.iter_mut().zip(props_single.iter_mut()))
                .enumerate()
            {
                let b_bits: Vec<u32> = b_lane
                    .records()
                    .to_float32()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let s_bits: Vec<u32> = s_lane
                    .records()
                    .to_float32()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    b_bits, s_bits,
                    "{label} lane {i}: batched vs per-lane record bits diverged"
                );
                let b_acc = b_lane.accept(b_prop, None).unwrap();
                let s_acc = s_lane.accept(s_prop, None).unwrap();
                assert_eq!(
                    b_acc, s_acc,
                    "{label} lane {i}: batched vs per-lane accept() diverged"
                );
                assert_eq!(
                    rngs_batched[i].random::<u64>(),
                    rngs_single[i].random::<u64>(),
                    "{label} lane {i}: RNG state diverged"
                );
            }
        }
    }

    #[test]
    fn batched_dense_sampled_lanes_matches_per_lane_bit_for_bit() {
        use rand::{RngExt, SeedableRng};

        let make_logits = |total_rows: usize, vocab: usize, seed_init: u64| -> MxArray {
            let mut raw = vec![0.0f32; total_rows * vocab];
            let mut s = seed_init;
            let mut next = || -> f32 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u32 << 24) as f32) * 6.0 - 3.0
            };
            for r in 0..total_rows {
                for v in 0..vocab {
                    raw[r * vocab + v] = next();
                }
                raw[r * vocab + (r * 19 + 3) % vocab] = 5.5;
                raw[r * vocab + (r * 19 + 7) % vocab] = 4.75;
            }
            MxArray::from_float32(&raw, &[total_rows as i64, 1, vocab as i64]).unwrap()
        };

        let make_dense_proposal =
            |base_row: usize, draft_len: usize, vocab: usize, device_ids: bool| -> DsparkProposal {
                if draft_len == 0 {
                    return DsparkProposal {
                        draft_ids: Vec::new(),
                        device_draft_ids: None,
                        device_draft_sparse: None,
                        draft_dists: Vec::new(),
                        draft_sparse_dists: Vec::new(),
                        keep_probabilities: None,
                    };
                }
                let draft_ids: Vec<i32> = (0..draft_len)
                    .map(|i| (((base_row + i) * 19 + 3) % vocab) as i32)
                    .collect();
                let draft_dists: Vec<MxArray> = (0..draft_len)
                    .map(|i| {
                        let mut probs = vec![0.0f32; vocab];
                        let mut sum = 0.0f32;
                        for (v, slot) in probs.iter_mut().enumerate() {
                            let w = if v == draft_ids[i] as usize {
                                4.0
                            } else {
                                (((base_row + i) * 7 + v * 11) % 13) as f32 * 0.05 + 0.01
                            };
                            *slot = w;
                            sum += w;
                        }
                        for slot in &mut probs {
                            *slot /= sum;
                        }
                        MxArray::from_float32(&probs, &[vocab as i64]).unwrap()
                    })
                    .collect();
                if device_ids {
                    DsparkProposal {
                        draft_ids: Vec::new(),
                        device_draft_ids: Some(
                            MxArray::from_int32(&draft_ids, &[draft_len as i64]).unwrap(),
                        ),
                        device_draft_sparse: None,
                        draft_dists,
                        draft_sparse_dists: Vec::new(),
                        keep_probabilities: None,
                    }
                } else {
                    DsparkProposal {
                        draft_ids,
                        device_draft_ids: None,
                        device_draft_sparse: None,
                        draft_dists,
                        draft_sparse_dists: Vec::new(),
                        keep_probabilities: None,
                    }
                }
            };

        let make_device_sparse_proposal =
            |base_row: usize, draft_len: usize, width: usize, vocab: usize| -> DsparkProposal {
                if draft_len == 0 {
                    return DsparkProposal {
                        draft_ids: Vec::new(),
                        device_draft_ids: None,
                        device_draft_sparse: None,
                        draft_dists: Vec::new(),
                        draft_sparse_dists: Vec::new(),
                        keep_probabilities: None,
                    };
                }
                let draft_ids: Vec<i32> = (0..draft_len)
                    .map(|i| (((base_row + i) * 19 + 3) % vocab) as i32)
                    .collect();
                let mut cids = vec![0i32; draft_len * width];
                let mut cprobs = vec![0.0f32; draft_len * width];
                for i in 0..draft_len {
                    let mut sum = 0.0f32;
                    for c in 0..width {
                        cids[i * width + c] = (((base_row + i) * 19 + 3 + c * 3) % vocab) as i32;
                        let w = if c == 0 { 0.45 } else { 0.05 + 0.01 * c as f32 };
                        cprobs[i * width + c] = w;
                        sum += w;
                    }
                    for c in 0..width {
                        cprobs[i * width + c] /= sum;
                    }
                }
                DsparkProposal {
                    draft_ids: Vec::new(),
                    device_draft_ids: Some(
                        MxArray::from_int32(&draft_ids, &[draft_len as i64]).unwrap(),
                    ),
                    device_draft_sparse: Some(mlx_core::engine::backend::DeviceSparseRows {
                        ids: MxArray::from_int32(&cids, &[draft_len as i64, width as i64]).unwrap(),
                        probs: MxArray::from_float32(&cprobs, &[draft_len as i64, width as i64])
                            .unwrap(),
                        vocab_size: vocab,
                    }),
                    draft_dists: Vec::new(),
                    draft_sparse_dists: Vec::new(),
                    keep_probabilities: None,
                }
            };

        let check_wave_parity = |label: &str,
                                 logits: &MxArray,
                                 mut props_batched: Vec<DsparkProposal>,
                                 mut props_single: Vec<DsparkProposal>,
                                 expected_rows: &[usize],
                                 params: &ChatParams,
                                 seed_base: u64| {
            let lanes = props_batched.len();
            let mut rngs_batched: Vec<rand::rngs::StdRng> = (0..lanes)
                .map(|i| rand::rngs::StdRng::seed_from_u64(seed_base + i as u64 * 97))
                .collect();
            let mut rngs_single: Vec<rand::rngs::StdRng> = (0..lanes)
                .map(|i| rand::rngs::StdRng::seed_from_u64(seed_base + i as u64 * 97))
                .collect();

            let prop_refs: Vec<&DsparkProposal> = props_batched.iter().collect();
            let dispatches_before =
                TEST_DENSE_SAMPLED_BATCHED_DISPATCHES.with(std::cell::Cell::get);
            let batched = submit_dense_sampled_lanes_batched(
                logits,
                &prop_refs,
                expected_rows,
                params,
                |idx, draft_len| {
                    let rng = &mut rngs_batched[idx];
                    let coins: Vec<f32> = (0..draft_len).map(|_| rng.random::<f32>()).collect();
                    let seeds: Vec<u64> = (0..=draft_len).map(|_| rng.random::<u64>()).collect();
                    Ok((coins, seeds))
                },
            )
            .unwrap()
            .unwrap_or_else(|| {
                panic!("{label}: expected submit_dense_sampled_lanes_batched to accept")
            });
            let dispatches_after = TEST_DENSE_SAMPLED_BATCHED_DISPATCHES.with(std::cell::Cell::get);
            assert_eq!(
                dispatches_after,
                dispatches_before + 1,
                "{label}: TEST_DENSE_SAMPLED_BATCHED_DISPATCHES must increment by 1"
            );

            let mut offset = 0i64;
            let mut single_lanes = Vec::with_capacity(lanes);
            for (i, &rows) in expected_rows.iter().enumerate() {
                let slice_1bv = logits
                    .slice_axis(0, offset, offset + rows as i64)
                    .unwrap()
                    .transpose(Some(&[1, 0, 2]))
                    .unwrap();
                offset += rows as i64;
                single_lanes.push(
                    submit_dense_sampled_lane(
                        &slice_1bv,
                        &props_single[i],
                        &[],
                        params,
                        &mut rngs_single[i],
                        None,
                    )
                    .unwrap(),
                );
            }

            let mut eval_roots: Vec<&MxArray> = vec![batched.results()];
            for lane in &single_lanes {
                lane.push_eval_arrays(&mut eval_roots);
            }
            MxArray::eval_arrays_with_context(&eval_roots, "test_batched_dense_sampled").unwrap();
            let host = batched.read_host().unwrap();

            for (i, ((b_prop, s_prop), s_lane)) in props_batched
                .iter_mut()
                .zip(props_single.iter_mut())
                .zip(single_lanes)
                .enumerate()
            {
                let got = host.accept_lane(i, b_prop).unwrap();
                let want = s_lane.accept(s_prop).unwrap();
                assert_eq!(
                    got, want,
                    "{label} lane {i}: batched vs per-lane (k, boundary) diverged"
                );
                assert_eq!(
                    b_prop.draft_ids, s_prop.draft_ids,
                    "{label} lane {i}: materialized draft_ids diverged"
                );
                assert!(b_prop.device_draft_sparse.is_none());
                assert_eq!(
                    rngs_batched[i].random::<u64>(),
                    rngs_single[i].random::<u64>(),
                    "{label} lane {i}: RNG state diverged"
                );
            }
        };

        // 1. B=4, L=3 dense proposals (top_k=0 unfiltered AND filtered top_k/top_p/min_p).
        let vocab = 128usize;
        for (label, temp, top_k, top_p, min_p) in [
            ("dense_b4_l3_unfiltered", 0.85, 0, 1.0, 0.0),
            ("dense_b4_l3_filtered", 0.75, 16, 0.92, 0.04),
        ] {
            let params = mlx_core::engine::params::extract_chat_params(
                &mlx_core::engine::types::ChatConfig {
                    temperature: Some(temp),
                    top_k: Some(top_k),
                    top_p: Some(top_p),
                    min_p: Some(min_p),
                    ..mlx_core::engine::types::ChatConfig::default()
                },
            );
            let expected_rows = [4usize, 4, 4, 4];
            let logits = make_logits(16, vocab, 0xD3A5_0001 ^ top_k as u64);
            let mk = || {
                (0..4)
                    .map(|l| make_dense_proposal(l * 4, 3, vocab, l % 2 == 0))
                    .collect()
            };
            check_wave_parity(label, &logits, mk(), mk(), &expected_rows, &params, 0x1000);
        }

        // 2. Mixed lengths (L = 3, 0, 2, 1) including bonus-only lane, and all-bonus (total_drafts == 0).
        let params_default =
            mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
                temperature: Some(0.9),
                top_k: Some(24),
                top_p: Some(0.95),
                min_p: Some(0.02),
                ..mlx_core::engine::types::ChatConfig::default()
            });
        {
            let draft_lens = [3usize, 0, 2, 1];
            let expected_rows: Vec<usize> = draft_lens.iter().map(|&d| d + 1).collect();
            let total_rows: usize = expected_rows.iter().sum();
            let logits = make_logits(total_rows, vocab, 0xABCD_1234);
            let mk = || {
                let mut base = 0usize;
                draft_lens
                    .iter()
                    .enumerate()
                    .map(|(i, &d)| {
                        let p = make_dense_proposal(base, d, vocab, i == 0);
                        base += d + 1;
                        p
                    })
                    .collect()
            };
            check_wave_parity(
                "mixed_lengths_3_0_2_1",
                &logits,
                mk(),
                mk(),
                &expected_rows,
                &params_default,
                0x2000,
            );
        }
        {
            let expected_rows = [1usize, 1, 1];
            let logits = make_logits(3, vocab, 0xB0A0_5000);
            let mk = || {
                (0..3)
                    .map(|i| make_dense_proposal(i, 0, vocab, false))
                    .collect()
            };
            check_wave_parity(
                "all_bonus_total_drafts_zero",
                &logits,
                mk(),
                mk(),
                &expected_rows,
                &params_default,
                0x3000,
            );
        }

        // 3. device_draft_sparse: uniform candidate width AND mixed widths + dense.
        {
            let draft_lens = [3usize, 2, 0, 4];
            let expected_rows: Vec<usize> = draft_lens.iter().map(|&d| d + 1).collect();
            let total_rows: usize = expected_rows.iter().sum();
            let logits = make_logits(total_rows, vocab, 0x5A5A_7777);
            let mk_same_w = || {
                let mut base = 0usize;
                draft_lens
                    .iter()
                    .map(|&d| {
                        let p = make_device_sparse_proposal(base, d, 8, vocab);
                        base += d + 1;
                        p
                    })
                    .collect()
            };
            check_wave_parity(
                "device_sparse_uniform_width",
                &logits,
                mk_same_w(),
                mk_same_w(),
                &expected_rows,
                &params_default,
                0x4000,
            );

            let mk_mixed = || {
                let p0 = make_device_sparse_proposal(0, 3, 6, vocab);
                let p1 = make_dense_proposal(4, 2, vocab, true);
                let p2 = make_dense_proposal(7, 0, vocab, false);
                let p3 = make_device_sparse_proposal(8, 4, 10, vocab);
                vec![p0, p1, p2, p3]
            };
            check_wave_parity(
                "mixed_device_sparse_and_dense",
                &logits,
                mk_mixed(),
                mk_mixed(),
                &expected_rows,
                &params_default,
                0x4500,
            );
        }

        // 4. Degenerate residual (p == q -> residual == 0 -> argmax fallback on refusal).
        {
            let small_v = 16usize;
            let params_t1 = mlx_core::engine::params::extract_chat_params(
                &mlx_core::engine::types::ChatConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                    ..mlx_core::engine::types::ChatConfig::default()
                },
            );
            // 2 lanes, each with draft_len = 2 (total_rows = 6).
            let logits = make_logits(6, small_v, 0x7777_8888);
            let target_probs = mlx_core::sampling::sampling_distribution(
                &logits.reshape(&[6, small_v as i64]).unwrap(),
                params_t1.sampling_config,
            )
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
            target_probs.eval();

            // Set q == p exactly so residual = clip(p - q, 0) == 0 everywhere,
            // and pick a draft token with tiny prob so a coin ~0.99 forces refusal!
            let mk_zero_res = || {
                let mut out = Vec::new();
                for lane in 0..2usize {
                    let base = (lane * 3) as i64;
                    let d0 = target_probs
                        .slice_axis(0, base, base + 1)
                        .unwrap()
                        .reshape(&[small_v as i64])
                        .unwrap();
                    let d1 = target_probs
                        .slice_axis(0, base + 1, base + 2)
                        .unwrap()
                        .reshape(&[small_v as i64])
                        .unwrap();
                    // Note: with q == p, p(d)/q(d) == 1.0, so coin < 1.0 accepts;
                    // scale q by 2.0 (unnormalized, still positive) so q > p everywhere:
                    // residual clip(p - q, 0) == 0 AND p/q == 0.5 so coin > 0.5 refuses
                    // and MUST hit the argmax(target) fallback!
                    let q0 = d0.mul_scalar(2.0).unwrap();
                    let q1 = d1.mul_scalar(2.0).unwrap();
                    out.push(DsparkProposal {
                        draft_ids: vec![0, 1],
                        device_draft_ids: None,
                        device_draft_sparse: None,
                        draft_dists: vec![q0, q1],
                        draft_sparse_dists: Vec::new(),
                        keep_probabilities: None,
                    });
                }
                out
            };
            check_wave_parity(
                "degenerate_zero_residual_argmax_fallback",
                &logits,
                mk_zero_res(),
                mk_zero_res(),
                &[3, 3],
                &params_t1,
                0x5555,
            );
        }

        // 5. Invalid bonus mass (all -inf logits on lane 1 bonus row -> -1 -> Err in accept_lane),
        // tested for both `total_drafts == 0` and `total_drafts > 0` (verifying bonus rows never
        // inherit the residual argmax fallback).
        {
            let small_v = 8usize;
            let params_t1 = mlx_core::engine::params::extract_chat_params(
                &mlx_core::engine::types::ChatConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                    ..mlx_core::engine::types::ChatConfig::default()
                },
            );
            // 5a: total_drafts == 0 (L=0, L=0).
            let mut raw0 = vec![0.0f32; 2 * small_v];
            raw0[3] = 5.0;
            for v in 0..small_v {
                raw0[small_v + v] = f32::NEG_INFINITY;
            }
            let logits0 = MxArray::from_float32(&raw0, &[2, 1, small_v as i64]).unwrap();
            let mut props0 = vec![
                make_dense_proposal(0, 0, small_v, false),
                make_dense_proposal(1, 0, small_v, false),
            ];
            let prop_refs0: Vec<&DsparkProposal> = props0.iter().collect();
            let mut rng = rand::rngs::StdRng::seed_from_u64(0x6666);
            let batched0 = submit_dense_sampled_lanes_batched(
                &logits0,
                &prop_refs0,
                &[1, 1],
                &params_t1,
                |_idx, draft_len| {
                    assert_eq!(draft_len, 0);
                    Ok((Vec::new(), vec![rng.random::<u64>()]))
                },
            )
            .unwrap()
            .expect("batched dense sampled must accept bonus-only invalid-mass test");
            let host0 = batched0.read_host().unwrap();
            assert!(host0.accept_lane(0, &mut props0[0]).is_ok());
            let err0 = host0
                .accept_lane(1, &mut props0[1])
                .expect_err("all -inf bonus row (total_drafts=0) must error");
            assert!(
                err0.reason.contains("no positive probability mass"),
                "unexpected error: {}",
                err0.reason
            );

            // 5b: total_drafts > 0 (lane 0: L=1 valid, lane 1: L=0 all -inf bonus).
            let mut raw1 = vec![0.0f32; 3 * small_v];
            raw1[2] = 5.0;
            raw1[small_v + 4] = 5.0;
            for v in 0..small_v {
                raw1[2 * small_v + v] = f32::NEG_INFINITY;
            }
            let logits1 = MxArray::from_float32(&raw1, &[3, 1, small_v as i64]).unwrap();
            let mut props1 = vec![
                make_dense_proposal(0, 1, small_v, false),
                make_dense_proposal(2, 0, small_v, false),
            ];
            let prop_refs1: Vec<&DsparkProposal> = props1.iter().collect();
            let batched1 = submit_dense_sampled_lanes_batched(
                &logits1,
                &prop_refs1,
                &[2, 1],
                &params_t1,
                |_idx, draft_len| {
                    let coins: Vec<f32> = (0..draft_len).map(|_| rng.random::<f32>()).collect();
                    let seeds: Vec<u64> = (0..=draft_len).map(|_| rng.random::<u64>()).collect();
                    Ok((coins, seeds))
                },
            )
            .unwrap()
            .expect("batched dense sampled must accept mixed invalid-mass test");
            let host1 = batched1.read_host().unwrap();
            assert!(host1.accept_lane(0, &mut props1[0]).is_ok());
            let err1 = host1
                .accept_lane(1, &mut props1[1])
                .expect_err("all -inf bonus row (total_drafts>0) must error without fallback");
            assert!(
                err1.reason.contains("no positive probability mass"),
                "unexpected error: {}",
                err1.reason
            );
        }

        // 6. Untouched RNG on Ok(None) across rejected preconditions.
        {
            let logits = make_logits(4, vocab, 0x9999);
            let p0 = make_dense_proposal(0, 1, vocab, false);
            let p1 = make_dense_proposal(2, 1, vocab, false);
            let mut greedy = params_default.clone();
            greedy.sampling_config = Some(SamplingConfig {
                temperature: Some(0.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
            });
            let mut penalized = params_default.clone();
            penalized.repetition_penalty = 1.15;

            let cases: Vec<(&str, Vec<&DsparkProposal>, Vec<usize>, &ChatParams)> = vec![
                ("single_lane", vec![&p0], vec![2], &params_default),
                ("greedy", vec![&p0, &p1], vec![2, 2], &greedy),
                ("penalized", vec![&p0, &p1], vec![2, 2], &penalized),
                (
                    "mismatched_rows",
                    vec![&p0, &p1],
                    vec![3, 2],
                    &params_default,
                ),
            ];
            for (case_label, prop_refs, exp_rows, params) in cases {
                let mut rng = rand::rngs::StdRng::seed_from_u64(0xCAFE_BEEF);
                let mut expected_rng = rand::rngs::StdRng::seed_from_u64(0xCAFE_BEEF);
                let mut called = false;
                let res = submit_dense_sampled_lanes_batched(
                    &logits,
                    &prop_refs,
                    &exp_rows,
                    params,
                    |_idx, _draft_len| {
                        called = true;
                        let _ = rng.random::<u64>();
                        Ok((Vec::new(), Vec::new()))
                    },
                )
                .unwrap();
                assert!(
                    res.is_none(),
                    "{case_label}: expected Ok(None) for ineligible wave"
                );
                assert!(
                    !called,
                    "{case_label}: draw_lane_rng must not be called when returning Ok(None)"
                );
                assert_eq!(
                    rng.random::<u64>(),
                    expected_rng.random::<u64>(),
                    "{case_label}: RNG must remain completely untouched"
                );
            }
        }
    }
}
