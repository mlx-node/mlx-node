mod tests {
    //! `MtpStepper`-contract tests over a scripted mock — NO model, NO
    //! Metal. The UNIQUE value here is proving the trait's GAT lifetimes
    //! and the strictly-sequential `&mut self` borrow model: the harness
    //! drives a short scripted propose/verify/commit/rollback sequence and
    //! asserts the recorded call ledger, exactly as the
    //! `run_paged_turn` mock asserts the paged lifecycle sequence.

    use std::cell::RefCell;

    use napi::bindgen_prelude::*;

    use mlx_core::array::MxArray;
    use mlx_core::engine::adaptive_depth::ExpectedValueDepthPolicy;
    use mlx_core::engine::backend::{MtpStepper, SpecFrontier};
    use mlx_core::engine::mtp_decode::{
        ForceSparseAcceptGuard, MtpCommitAnchor, MtpCycleOutcome, MtpVerifyOutput,
    };
    use mlx_core::engine::params::ChatParams;
    use mlx_core::nn::Embedding;
    use mlx_core::sampling::SamplingConfig;

    use mlx_core::engine::mtp_turn::{MtpTurnArgs, run_mtp_cycle, run_mtp_turn};

    /// One recorded `MtpStepper` call, tagged so a test can assert the
    /// exact propose/verify/commit/rollback ORDER (the analog of the paged
    /// harness's `Vec<&'static str>` ledger, enum-typed so per-call payload
    /// — depths, accept counts — rides along).
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Call {
        EmbeddingWeight,
        CommittedHistoryActive,
        ProfilerRelabel,
        ForwardWithHidden,
        DraftStep,
        VerifyStep { depth: usize },
        SnapshotMainLinear,
        Rollback { accepted: usize, depth: usize },
        RestoreAndReplayMain { accepted: usize },
        CommitMtp { anchor: MtpCommitAnchor, k: usize },
        BeginCycle { chained: bool },
        ReserveCycleLookahead { rows: usize },
        EvalStep { budget_forced: bool },
        EvalStepWithChainedHidden,
        RollbackUnemitted { unemitted: usize },
        TakeReplayError,
        IntoDesynced,
        RecordTurnMtpAcceptance,
    }

    /// Tiny lazy `[1, 1]` array — fabricated WITHOUT Metal (mlx arrays are
    /// lazy, so construction never touches the GPU). The mock hands these
    /// back wherever the contract returns an [`MxArray`]; the engine never
    /// evals them in S0 (no loop yet), and the borrow-model proof needs
    /// only that the handles thread cleanly between calls.
    fn lazy_scalar(v: f32) -> MxArray {
        MxArray::from_float32(&[v], &[1, 1]).expect("lazy [1,1] array construction is infallible")
    }

    /// Scripted [`MtpStepper`] double. Records every call into an ordered
    /// ledger (interior-mutable so the `&self` `eval_step*` /
    /// `profiler_relabel` / `embedding_weight` methods can record too) and
    /// returns canned lazy arrays / values.
    ///
    /// `committed_history` toggles [`MtpStepper::committed_history_active`]
    /// (dense=true / MoE=false); `relabel` is the canned
    /// [`MtpStepper::profiler_relabel`]; `desynced` is the canned
    /// [`MtpStepper::into_desynced`] terminal value (paged MUST be false);
    /// `replay_error` lets a test script a stashed rollback error the
    /// engine would surface via [`MtpStepper::take_replay_error`].
    struct MockMtpStepper {
        ledger: RefCell<Vec<Call>>,
        embedding: Embedding,
        committed_history: bool,
        relabel: Option<&'static str>,
        desynced: bool,
        rollback_error: RefCell<Option<Error>>,
        replay_error: RefCell<Option<Error>>,
        // ---- canned-array driving (the `run_mtp_cycle` integration path) ----
        // When `Some`, `draft_step` / `verify_step` return REAL shaped MLX
        // arrays so `run_mtp_cycle` executes its T=0 sparse-accept branch with
        // the real argmax/eval/slice math (no Metal model). `None` keeps the
        // tiny scalar returns the call-ledger unit tests use.
        cycle: Option<CycleScript>,
        // ---- whole-turn driving (the `run_mtp_turn` integration path) ----
        // When `Some`, `forward_with_hidden` (Step A) returns `[1, vocab]`
        // logits with a scripted argmax AND each cycle's `draft_step` /
        // `verify_step` read per-cycle argmaxes, so `run_mtp_turn` walks a
        // fully deterministic multi-cycle propose/verify sequence with no
        // Metal model. Mutually exclusive with `cycle` (turn wins if both).
        turn: Option<TurnScript>,
        // Optional ledger shared with the owning `MockMtpBackend` so the test
        // can read the call sequence AFTER `run_mtp_turn` consumes the stepper
        // via `into_desynced(self)`. `record` mirrors every call here too.
        shared_ledger: Option<std::rc::Rc<RefCell<Vec<Call>>>>,
        // `(committed_ids, k_accepted)` the cycle handed to the most recent
        // `commit_mtp` — the only place it surfaces the exact committed-token
        // sequence (anchor policy + accepted prefix + boundary). `None` until
        // the first commit.
        commit_payload: RefCell<Option<(Vec<u32>, usize)>>,
        // ---- H2 sync-cancel knobs ----
        // When `Some`, the FIRST `forward_with_hidden` (Step A) / the FIRST
        // `commit_mtp` flips the shared flag TRUE, emulating a client
        // disconnect landing mid-Step-A-forward / mid-cycle (between verify
        // and the emit loop). Timing the flip inside the stepper pins WHICH
        // sync poll observes it: forward → the Step-A poll; commit → the
        // emit-loop poll.
        flip_cancel_on_forward: Option<Arc<AtomicBool>>,
        flip_cancel_on_commit: Option<Arc<AtomicBool>>,
        // ---- target-state frontier model ----
        // Counts generated tokens the mock's "target state" has consumed,
        // with the PAGED stepper's rewind semantics: Step A +1, verify
        // +(depth+1), rollback = snapshot + accepted + 1, rollback_unemitted
        // −unemitted. Shared (`Rc`) with the owning `MockMtpBackend` so a
        // test can read the final frontier AFTER `into_desynced` consumes
        // the stepper.
        state_pos: std::rc::Rc<std::cell::Cell<i64>>,
        // Frontier captured by `snapshot_main_linear` — the base `rollback`
        // rewinds to (mirrors the pre-verify GDN snapshot).
        snap_pos: std::cell::Cell<i64>,
        // ---- recurrent-side frontier model ----
        // Recurrent twin of `state_pos`, moved by the same operations so
        // `frontier()` reports ONE consistent frontier by default. The
        // `forget_recurrent_on_*` knobs skip the matching rewind, modeling a
        // stepper that rewinds only its attention side — the engine's
        // post-rollback frontier asserts must trip on exactly that.
        recurrent_pos: std::cell::Cell<i64>,
        recurrent_snap: std::cell::Cell<i64>,
        forget_recurrent_on_rollback: bool,
        forget_recurrent_on_rollback_unemitted: bool,
        // ---- per-cycle lookahead reservation script ----
        // `None` ⇒ every reservation succeeds (the trait's default-`Ok(true)`
        // contract). `Some(n)` ⇒ the first n reservations succeed and every
        // later one reports exhaustion (`Ok(false)`), emulating a paged pool
        // with room for exactly n more verify cycles.
        reserve_ok_budget: Option<usize>,
        reserve_calls: std::cell::Cell<usize>,
        chained: bool,
        spans: Rc<RefCell<Vec<Span>>>,
    }

    /// Canned per-cycle script for the `run_mtp_cycle` integration tests.
    ///
    /// `vocab` / `hidden` size the logits/hidden arrays. `draft_argmax[i]` is
    /// the token the i-th `draft_step` will produce (argmax of its `[1,vocab]`
    /// logits at T=0). `verify_argmax[j]` is `argmax(verify_logits[0, j, :])` —
    /// length `depth + 1` — so the accept loop decides
    /// `verify_argmax[i] == draft_argmax[i]` per position and reads
    /// `verify_argmax[depth]` as the full-accept bonus. The mock builds an
    /// `embedding_weight` of `[vocab, hidden]` so the cycle's per-draft
    /// `embedding_weight.take(id)` succeeds.
    struct CycleScript {
        vocab: i64,
        hidden: i64,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        next_draft: std::cell::Cell<usize>,
        /// Value placed at every NON-argmax logit slot. `0.0` for the T=0
        /// sparse-accept tests (only the argmax matters there, so the softmax
        /// shape is irrelevant). The dense-accept tests set this to an
        /// under-flowing negative (`-1e30`, `exp == 0.0` in f32) so `softmax`
        /// is EXACTLY one-hot at the argmax: the draft / bonus / residual draws
        /// are degenerate and the stochastic `accept_with_residual` outcome is
        /// deterministic BY CONSTRUCTION, independent of both the MLX sampler
        /// RNG and the Rust accept RNG.
        neg_fill: f32,
        /// Non-argmax fill of the draft logits.
        draft_fill: f32,
    }

    /// Per-cycle argmax script for the whole-turn [`TurnScript`].
    /// `draft_argmax[i]` is the i-th `draft_step`'s argmax; `verify_argmax[j]`
    /// is `argmax(verify_logits[0, j, :])` (length `depth + 1`). The accept
    /// loop then decides `verify_argmax[i] == draft_argmax[i]` per position
    /// and reads `verify_argmax[depth]` as the full-accept bonus — exactly the
    /// `CycleScript` contract, replayed once per cycle.
    #[derive(Clone)]
    struct CycleArgmax {
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
    }

    /// Whole-turn argmax script driving `run_mtp_turn` over the mock with no
    /// Metal model.
    ///
    /// `step_a_tokens[n]` is the argmax of the n-th `forward_with_hidden`
    /// (Step A) `[1, vocab]` logits — the token Step A samples and emits at
    /// the top of outer iteration n. `cycles[c]` scripts cycle c's per-draft
    /// and per-verify argmaxes; the cursor advances once per `verify_step`
    /// (which marks the end of a cycle) and resets the in-cycle draft cursor.
    /// Cursors that run past the end of their script repeat the last value for
    /// Step A and yield argmax 0 for drafts so an over-long run stays defined.
    struct TurnScript {
        vocab: i64,
        hidden: i64,
        step_a_tokens: Vec<i32>,
        cycles: Vec<CycleArgmax>,
        fwd_cursor: std::cell::Cell<usize>,
        cycle_cursor: std::cell::Cell<usize>,
        draft_in_cycle: std::cell::Cell<usize>,
        /// When set, every target and draft is read from the output index it
        /// predicts instead of `step_a_tokens` / `cycles`.
        positions: Option<Positions>,
    }

    /// The draft at a listed output index.
    const MISS: i32 = 30;

    /// A position script: the target at output index `n` is `targets[n]`; the
    /// draft for `n` is the same except at `misses`. The mock reads the index
    /// from its committed length (`state_pos`).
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

    /// One verify of a turn: the output index its row 0 predicts, its depth,
    /// and the tokens it emitted.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Span {
        start: usize,
        depth: usize,
        emitted: usize,
    }

    impl MockMtpStepper {
        fn new() -> Self {
            Self {
                ledger: RefCell::new(Vec::new()),
                embedding: Embedding::from_weight(&lazy_scalar(1.0))
                    .expect("mock embedding construction is infallible"),
                committed_history: true,
                relabel: None,
                desynced: false,
                rollback_error: RefCell::new(None),
                replay_error: RefCell::new(None),
                cycle: None,
                turn: None,
                shared_ledger: None,
                commit_payload: RefCell::new(None),
                flip_cancel_on_forward: None,
                flip_cancel_on_commit: None,
                state_pos: std::rc::Rc::new(std::cell::Cell::new(0)),
                snap_pos: std::cell::Cell::new(0),
                recurrent_pos: std::cell::Cell::new(0),
                recurrent_snap: std::cell::Cell::new(0),
                forget_recurrent_on_rollback: false,
                forget_recurrent_on_rollback_unemitted: false,
                reserve_ok_budget: None,
                reserve_calls: std::cell::Cell::new(0),
                chained: false,
                spans: Rc::new(RefCell::new(Vec::new())),
            }
        }

        /// Build a canned-array mock for the `run_mtp_cycle` integration path.
        /// `embedding_weight` becomes a `[vocab, hidden]` array of zeros (only
        /// its shape + `take` indexing matter to the cycle).
        fn with_cycle(
            vocab: i64,
            hidden: i64,
            draft_argmax: Vec<i32>,
            verify_argmax: Vec<i32>,
        ) -> Self {
            let mut s = Self::new();
            let weight =
                MxArray::from_float32(&vec![0.0f32; (vocab * hidden) as usize], &[vocab, hidden])
                    .expect("embedding_weight [vocab,hidden] construction is infallible");
            s.embedding =
                Embedding::from_weight(&weight).expect("mock embedding construction is infallible");
            s.cycle = Some(CycleScript {
                vocab,
                hidden,
                draft_argmax,
                verify_argmax,
                next_draft: std::cell::Cell::new(0),
                neg_fill: 0.0,
                draft_fill: 0.0,
            });
            s
        }

        /// Like [`with_cycle`], but gives the logits EXACT zero-support at every
        /// non-argmax slot so the cycle can run its DENSE stochastic
        /// `accept_with_residual` branch (T>0) deterministically BY
        /// CONSTRUCTION. In f32 `exp(-1e30) == 0.0` (underflow), so `softmax`
        /// over these logits is exactly one-hot at the argmax: the per-position
        /// draft / bonus / residual categorical draws are degenerate (all mass
        /// on one token), so the emitted tokens do NOT depend on the MLX sampler
        /// RNG at all. A full-accept position then has draft logits == verify
        /// logits (accept ratio exactly 1.0, accept for any draw) and a
        /// disagreement puts ALL residual mass on the verifier argmax.
        ///
        /// A literal `-inf` would also be exact-one-hot but risks `inf * 0 ==
        /// NaN` in downstream ops; a finite under-flowing fill is strictly safer.
        fn with_cycle_dense(
            vocab: i64,
            hidden: i64,
            draft_argmax: Vec<i32>,
            verify_argmax: Vec<i32>,
        ) -> Self {
            let mut s = Self::with_cycle(vocab, hidden, draft_argmax, verify_argmax);
            if let Some(c) = s.cycle.as_mut() {
                c.neg_fill = -1.0e30;
                c.draft_fill = -1.0e30;
            }
            s
        }

        /// Build a whole-turn mock for the `run_mtp_turn` integration path.
        /// `embedding_weight` is a `[vocab, hidden]` zero table; the script
        /// drives Step A + every cycle deterministically.
        fn with_turn(
            vocab: i64,
            hidden: i64,
            step_a_tokens: Vec<i32>,
            cycles: Vec<CycleArgmax>,
        ) -> Self {
            let mut s = Self::new();
            let weight =
                MxArray::from_float32(&vec![0.0f32; (vocab * hidden) as usize], &[vocab, hidden])
                    .expect("embedding_weight [vocab,hidden] construction is infallible");
            s.embedding =
                Embedding::from_weight(&weight).expect("mock embedding construction is infallible");
            s.turn = Some(TurnScript {
                vocab,
                hidden,
                step_a_tokens,
                cycles,
                fwd_cursor: std::cell::Cell::new(0),
                cycle_cursor: std::cell::Cell::new(0),
                draft_in_cycle: std::cell::Cell::new(0),
                positions: None,
            });
            s
        }

        fn record(&self, c: Call) {
            if let Some(shared) = self.shared_ledger.as_ref() {
                shared.borrow_mut().push(c.clone());
            }
            self.ledger.borrow_mut().push(c);
        }

        fn snapshot(&self) -> Vec<Call> {
            self.ledger.borrow().clone()
        }
    }

    /// Build a `[1, vocab]` (or generally `[..., vocab]`) f32 logits row whose
    /// argmax over the final axis is `argmax_id`: a one-hot-ish vector with a
    /// large positive spike at `argmax_id` and zeros elsewhere.
    fn logits_row(vocab: i64, argmax_id: i32) -> Vec<f32> {
        logits_row_filled(vocab, argmax_id, 0.0)
    }

    /// `logits_row` with an explicit non-argmax fill value. A large negative
    /// fill (e.g. `-30.0`) makes `softmax` ~one-hot at `argmax_id`, which the
    /// dense `accept_with_residual` tests rely on for deterministic accept /
    /// reject (the argmax stays `argmax_id` for any fill `< 10.0`, so the T=0
    /// argmax-only callers are unaffected by the choice of fill).
    fn logits_row_filled(vocab: i64, argmax_id: i32, fill: f32) -> Vec<f32> {
        let mut row = vec![fill; vocab as usize];
        if (0..vocab as i32).contains(&argmax_id) {
            row[argmax_id as usize] = 10.0;
        }
        row
    }

    impl MtpStepper for MockMtpStepper {
        fn embedding(&self) -> &Embedding {
            self.record(Call::EmbeddingWeight);
            &self.embedding
        }

        fn committed_history_active(&self) -> bool {
            self.record(Call::CommittedHistoryActive);
            self.committed_history
        }

        fn chained_cycles_supported(&self) -> bool {
            self.chained
        }

        fn profiler_relabel(&self) -> Option<&'static str> {
            self.record(Call::ProfilerRelabel);
            self.relabel
        }

        fn forward_with_hidden(
            &mut self,
            _ids: &MxArray,
            _embedding: &Embedding,
        ) -> Result<(MxArray, MxArray, bool)> {
            self.record(Call::ForwardWithHidden);
            // Step A consumes the fed token: target state advances one row.
            self.state_pos.set(self.state_pos.get() + 1);
            self.recurrent_pos.set(self.recurrent_pos.get() + 1);
            // H2 knob: emulate a client disconnect landing DURING the Step-A
            // forward — the Step-A sync cancel poll (after the token push)
            // must observe it on this very step.
            if let Some(flag) = &self.flip_cancel_on_forward {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            match self.turn.as_ref() {
                Some(t) => {
                    // Step A logits `[1, vocab]` whose argmax (the T=0 draw,
                    // after the engine's `squeeze(axis=1)` on `needs_squeeze`)
                    // is the scripted `step_a_tokens[n]`; the last entry
                    // repeats once the script is exhausted. Hidden is
                    // `[1, hidden]` (eager Step-A shape; the engine reshapes
                    // it to `[1, 1, hidden]`).
                    let n = t.fwd_cursor.get();
                    t.fwd_cursor.set(n + 1);
                    let idx = n.min(t.step_a_tokens.len().saturating_sub(1));
                    let argmax_id = match &t.positions {
                        Some(positions) => positions.target(self.state_pos.get() as usize),
                        None => t.step_a_tokens.get(idx).copied().unwrap_or(0),
                    };
                    let logits =
                        MxArray::from_float32(&logits_row(t.vocab, argmax_id), &[1, 1, t.vocab])?;
                    let hidden =
                        MxArray::from_float32(&vec![0.0f32; t.hidden as usize], &[1, t.hidden])?;
                    Ok((logits, hidden, true))
                }
                // (logits [1,1], hidden [1,1], needs_squeeze) — eager shape.
                None => Ok((lazy_scalar(0.0), lazy_scalar(0.0), true)),
            }
        }

        fn draft_step(
            &mut self,
            _prev_h: &MxArray,
            _prev_emb: &MxArray,
        ) -> Result<(MxArray, MxArray)> {
            self.record(Call::DraftStep);
            if let Some(t) = self.turn.as_ref() {
                // h_next [1,1,hidden]; draft_logits [1,vocab] whose argmax (the
                // T=0 draw) is the current cycle's scripted `draft_argmax[i]`.
                let c_idx = t.cycle_cursor.get();
                let i = t.draft_in_cycle.get();
                t.draft_in_cycle.set(i + 1);
                let argmax_id = match &t.positions {
                    Some(positions) => positions.draft(self.state_pos.get() as usize + 1 + i),
                    None => t
                        .cycles
                        .get(c_idx)
                        .and_then(|c| c.draft_argmax.get(i).copied())
                        .unwrap_or(0),
                };
                let h_next =
                    MxArray::from_float32(&vec![0.0f32; t.hidden as usize], &[1, 1, t.hidden])?;
                let draft_logits =
                    MxArray::from_float32(&logits_row(t.vocab, argmax_id), &[1, t.vocab])?;
                return Ok((h_next, draft_logits));
            }
            match self.cycle.as_ref() {
                Some(c) => {
                    // h_next [1,1,hidden]; draft_logits [1,vocab] whose argmax
                    // (the T=0 draw) is the scripted `draft_argmax[step]`.
                    let i = c.next_draft.get();
                    c.next_draft.set(i + 1);
                    let argmax_id = c.draft_argmax.get(i).copied().unwrap_or(0);
                    let h_next =
                        MxArray::from_float32(&vec![0.0f32; c.hidden as usize], &[1, 1, c.hidden])?;
                    let draft_logits = MxArray::from_float32(
                        &logits_row_filled(c.vocab, argmax_id, c.draft_fill),
                        &[1, c.vocab],
                    )?;
                    Ok((h_next, draft_logits))
                }
                None => Ok((lazy_scalar(0.0), lazy_scalar(0.0))),
            }
        }

        fn verify_step(
            &mut self,
            _ids: &[u32],
            _embedding: &Embedding,
            depth: usize,
        ) -> Result<MtpVerifyOutput> {
            self.record(Call::VerifyStep { depth });
            // Verify consumes [anchor, d_0..d_{D-1}]: depth + 1 rows.
            self.state_pos.set(self.state_pos.get() + depth as i64 + 1);
            self.recurrent_pos
                .set(self.recurrent_pos.get() + depth as i64 + 1);
            if let Some(t) = self.turn.as_ref() {
                // logits [1, depth+1, vocab] with per-position argmax driven by
                // the current cycle's `verify_argmax`; hiddens
                // [1, depth+1, hidden]. `verify_step` marks the END of a cycle,
                // so AFTER building the outputs advance the cycle cursor and
                // reset the in-cycle draft cursor.
                let c_idx = t.cycle_cursor.get();
                let rows = depth + 1;
                let start = (self.state_pos.get() as usize + 1) - rows;
                self.spans.borrow_mut().push(Span {
                    start,
                    depth,
                    emitted: 0,
                });
                let mut flat: Vec<f32> = Vec::with_capacity(rows * t.vocab as usize);
                for j in 0..rows {
                    let argmax_id = match &t.positions {
                        Some(positions) => positions.target(start + j),
                        None => t
                            .cycles
                            .get(c_idx)
                            .and_then(|c| c.verify_argmax.get(j).copied())
                            .unwrap_or(0),
                    };
                    flat.extend(logits_row(t.vocab, argmax_id));
                }
                let logits = MxArray::from_float32(&flat, &[1, rows as i64, t.vocab])?;
                let hiddens = MxArray::from_float32(
                    &vec![0.0f32; rows * t.hidden as usize],
                    &[1, rows as i64, t.hidden],
                )?;
                t.cycle_cursor.set(c_idx + 1);
                t.draft_in_cycle.set(0);
                return Ok(MtpVerifyOutput::logits_only(logits, hiddens));
            }
            match self.cycle.as_ref() {
                Some(c) => {
                    // logits [1, depth+1, vocab] with per-position argmax driven
                    // by `verify_argmax`; hiddens [1, depth+1, hidden].
                    let rows = depth + 1;
                    let mut flat: Vec<f32> = Vec::with_capacity(rows * c.vocab as usize);
                    for j in 0..rows {
                        let argmax_id = c.verify_argmax.get(j).copied().unwrap_or(0);
                        flat.extend(logits_row_filled(c.vocab, argmax_id, c.neg_fill));
                    }
                    let logits = MxArray::from_float32(&flat, &[1, rows as i64, c.vocab])?;
                    let hiddens = MxArray::from_float32(
                        &vec![0.0f32; rows * c.hidden as usize],
                        &[1, rows as i64, c.hidden],
                    )?;
                    Ok(MtpVerifyOutput::logits_only(logits, hiddens))
                }
                None => Ok(MtpVerifyOutput::logits_only(
                    lazy_scalar(0.0),
                    lazy_scalar(0.0),
                )),
            }
        }

        fn snapshot_main_linear(&mut self) {
            self.record(Call::SnapshotMainLinear);
            self.snap_pos.set(self.state_pos.get());
            self.recurrent_snap.set(self.recurrent_pos.get());
        }

        fn rollback(&mut self, accepted_drafts: usize, depth: usize) {
            self.record(Call::Rollback {
                accepted: accepted_drafts,
                depth,
            });
            if let Some(span) = self.spans.borrow_mut().last_mut() {
                span.emitted = accepted_drafts + 1;
            }
            // Replay semantics: snapshot + [anchor, d_0..d_{K-1}] — the
            // accepted frontier, dropping the rejected verify tail.
            self.state_pos
                .set(self.snap_pos.get() + accepted_drafts as i64 + 1);
            if !self.forget_recurrent_on_rollback {
                self.recurrent_pos
                    .set(self.recurrent_snap.get() + accepted_drafts as i64 + 1);
            }
        }

        fn restore_and_replay_main(
            &mut self,
            accepted: &[u32],
            _embedding: &Embedding,
        ) -> Result<()> {
            self.record(Call::RestoreAndReplayMain {
                accepted: accepted.len(),
            });
            Ok(())
        }

        fn commit_mtp(
            &mut self,
            anchor: MtpCommitAnchor,
            _seed_h: &MxArray,
            _verify_hiddens: &MxArray,
            committed_ids: &[u32],
            k_accepted: usize,
            _embedding: &Embedding,
        ) -> Result<()> {
            self.record(Call::CommitMtp {
                anchor,
                k: k_accepted,
            });
            // H2 knob: emulate a client disconnect landing BETWEEN the
            // cycle's verify/commit and the emit loop — the emit-loop sync
            // cancel poll must observe it at the FIRST emitted cycle token.
            if let Some(flag) = &self.flip_cancel_on_commit {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            // Committed-sequence shape: `IncludeAnchor` prepends the anchor
            // (`[last_committed, d_0..d_{K-1}, boundary]` = K+2);
            // `SkipAlreadyCommittedAnchor` (chained cycles) omits it
            // (`[d_0..d_{K-1}, boundary]` = K+1).
            let expected_len = match anchor {
                MtpCommitAnchor::IncludeAnchor => k_accepted + 2,
                MtpCommitAnchor::SkipAlreadyCommittedAnchor => k_accepted + 1,
            };
            assert_eq!(
                committed_ids.len(),
                expected_len,
                "committed_ids length must match the anchor policy"
            );
            *self.commit_payload.borrow_mut() = Some((committed_ids.to_vec(), k_accepted));
            Ok(())
        }

        fn begin_cycle(&mut self, chained_anchor: bool) {
            self.record(Call::BeginCycle {
                chained: chained_anchor,
            });
        }

        fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
            self.record(Call::ReserveCycleLookahead { rows });
            let n = self.reserve_calls.get();
            self.reserve_calls.set(n + 1);
            Ok(self.reserve_ok_budget.is_none_or(|budget| n < budget))
        }

        fn eval_step(&self, _token: &MxArray, _logits: &MxArray, budget_forced: bool) {
            self.record(Call::EvalStep { budget_forced });
        }

        fn eval_step_with_chained_hidden(&self, _token: &MxArray, _chained_h: &MxArray) {
            self.record(Call::EvalStepWithChainedHidden);
        }

        fn rollback_unemitted(&mut self, unemitted: usize) {
            self.record(Call::RollbackUnemitted { unemitted });
            // Paged rewind semantics: BOTH target-state kinds drop the
            // accepted-but-unemitted tail, landing on the drop-last-of-emitted
            // frontier (the mid-cycle-stop postcondition).
            self.state_pos.set(self.state_pos.get() - unemitted as i64);
            if !self.forget_recurrent_on_rollback_unemitted {
                self.recurrent_pos
                    .set(self.recurrent_pos.get() - unemitted as i64);
            }
        }

        // NOT recorded in the ledger: the engine reads the frontier only
        // inside debug asserts, so recording it would make the call ledger
        // differ between debug and release builds.
        fn frontier(&self) -> Option<SpecFrontier> {
            Some(SpecFrontier {
                attn_tokens: self.state_pos.get().max(0) as u64,
                recurrent_tokens: Some(self.recurrent_pos.get().max(0) as u64),
            })
        }

        fn take_rollback_error(&mut self) -> Option<Error> {
            self.rollback_error.borrow_mut().take()
        }

        fn take_replay_error(&mut self) -> Option<Error> {
            self.record(Call::TakeReplayError);
            self.replay_error.borrow_mut().take()
        }

        fn into_desynced(self) -> bool {
            self.record(Call::IntoDesynced);
            self.desynced
        }
    }

    /// Drive a short scripted propose/verify/commit/rollback sequence
    /// through the trait, EXACTLY in the order `run_mtp_cycle` calls the
    /// stepper methods (Step A forward → begin_cycle → D draft steps →
    /// snapshot → verify → commit → rollback → restore/replay on reject →
    /// eval), then the iteration-boundary fused chained eval. Proves the
    /// strictly-sequential `&mut self` borrow model + GAT-free dyn-less
    /// dispatch compile and run — no Metal, no model.
    fn drive_one_reject_cycle(step: &mut MockMtpStepper, depth: usize, accepted: usize) {
        // Turn-entry reads (the engine pulls these once before the loop).
        let _relabel = step.profiler_relabel();
        let _committed = step.committed_history_active();

        // Step A: main-path forward → seed hidden/emb. `emb` is read
        // through `&self` then re-borrowed into the `&mut self` forward —
        // the clone breaks the borrow overlap the real loop also avoids.
        let emb = step.embedding().clone();
        let (_logits, _hidden, _sq) = step
            .forward_with_hidden(&lazy_scalar(0.0), &emb)
            .expect("mock forward never fails");

        // Re-anchor, then D draft steps threading (h_next, emb) forward.
        step.begin_cycle(false);
        let mut prev_h = lazy_scalar(0.0);
        let token_zero = MxArray::from_int32(&[0], &[1]).expect("mock token id");
        let mut prev_emb = emb.forward(&token_zero).expect("mock embedding lookup");
        for _ in 0..depth {
            let (h_next, _draft_logits) = step
                .draft_step(&prev_h, &prev_emb)
                .expect("mock draft never fails");
            prev_h = h_next;
            prev_emb = lazy_scalar(0.0);
        }

        step.snapshot_main_linear();
        let _verify = step
            .verify_step(&vec![0; depth + 1], &emb, depth)
            .expect("mock verify never fails");

        // Commit the K+2 committed sequence, then rollback + replay on the
        // partial-accept (reject) arm.
        let committed_ids: Vec<u32> = std::iter::repeat_n(7u32, accepted + 2).collect();
        step.commit_mtp(
            MtpCommitAnchor::IncludeAnchor,
            &lazy_scalar(0.0),
            &lazy_scalar(0.0),
            &committed_ids,
            accepted,
            &emb,
        )
        .expect("mock commit never fails");
        step.rollback(accepted, depth);
        if accepted < depth {
            let accepted_ids: Vec<u32> = std::iter::repeat_n(7u32, accepted).collect();
            step.restore_and_replay_main(&accepted_ids, &emb)
                .expect("mock replay never fails");
        }
        // The engine surfaces any stashed replay error after the
        // (infallible) rollback.
        let _stashed = step.take_replay_error();

        // Per-token eval + the iteration-boundary fused chained eval.
        step.eval_step(&lazy_scalar(0.0), &lazy_scalar(0.0), false);
        step.eval_step_with_chained_hidden(&lazy_scalar(0.0), &lazy_scalar(0.0));
    }

    #[test]
    fn mtp_stepper_reject_cycle_call_sequence() {
        let mut step = MockMtpStepper::new();
        drive_one_reject_cycle(&mut step, 3, 1);
        let desynced = step.snapshot();
        // `into_desynced` consumes `self`; capture the terminal value
        // separately after snapshotting the ledger.
        let mut step2 = MockMtpStepper::new();
        drive_one_reject_cycle(&mut step2, 3, 1);
        let terminal_desynced = step2.into_desynced();

        assert_eq!(
            desynced,
            vec![
                Call::ProfilerRelabel,
                Call::CommittedHistoryActive,
                Call::EmbeddingWeight,
                Call::ForwardWithHidden,
                Call::BeginCycle { chained: false },
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 1,
                },
                Call::Rollback {
                    accepted: 1,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 1 },
                Call::TakeReplayError,
                Call::EvalStep {
                    budget_forced: false,
                },
                Call::EvalStepWithChainedHidden,
            ],
            "the engine must drive the MTP propose/verify/commit/rollback \
             sequence in the order run_mtp_cycle calls the stepper methods"
        );
        // Paged MUST report not-desynced; the mock default mirrors that.
        assert!(
            !terminal_desynced,
            "into_desynced default (paged contract) is false"
        );
    }

    #[test]
    fn mtp_stepper_full_accept_skips_restore_and_replay() {
        // K == depth (full accept) → the engine SKIPS restore_and_replay_main
        // (verify already advanced the linear state through all D drafts).
        let mut step = MockMtpStepper::new();
        drive_one_reject_cycle(&mut step, 2, 2);
        let seq = step.snapshot();
        assert!(
            !seq.contains(&Call::RestoreAndReplayMain { accepted: 2 }),
            "full accept must NOT replay"
        );
        assert!(
            seq.contains(&Call::Rollback {
                accepted: 2,
                depth: 2,
            }),
            "full accept still calls rollback(accepted=depth, depth) for GDN normalization"
        );
    }

    #[test]
    fn mtp_stepper_surfaces_stashed_replay_error() {
        // A stashed rollback-replay error is surfaced by take_replay_error
        // (the engine then `?`-propagates it AFTER the infallible rollback).
        let mut step = MockMtpStepper::new();
        *step.replay_error.borrow_mut() = Some(Error::from_reason("scripted replay failure"));
        step.rollback(1, 3);
        let err = step.take_replay_error();
        assert!(err.is_some(), "stashed replay error must surface");
        assert_eq!(err.expect("present").reason, "scripted replay failure");
        // Drained: a second take yields None.
        assert!(
            step.take_replay_error().is_none(),
            "take_replay_error drains the stash"
        );
    }

    #[test]
    fn mtp_stepper_into_desynced_paged_vs_flat() {
        // Flat/MoE may set the desync flag on a mid-cycle stop; paged MUST
        // return false. Both arms compile through the consuming `self`
        // signature.
        let flat = {
            let mut s = MockMtpStepper::new();
            s.desynced = true;
            s.rollback_unemitted(2); // mid-cycle stop left 2 unemitted
            s
        };
        assert!(flat.into_desynced(), "flat mid-cycle stop reports desynced");

        let paged = {
            let mut s = MockMtpStepper::new();
            s.desynced = false; // paged truncates the adapter, never flat-desyncs
            s.rollback_unemitted(2);
            s
        };
        assert!(
            !paged.into_desynced(),
            "paged into_desynced contract is false"
        );
    }

    // -----------------------------------------------------------------------
    // `run_mtp_cycle` integration tests — DRIVE the relocated cycle over the
    // `MockMtpStepper` with REAL shaped canned arrays so the T=0 sparse-accept
    // branch's argmax/eval/slice math actually runs (no Metal model). Mock
    // numerics are fake, so the assertions are STRUCTURAL: emitted token
    // count, accepted-draft K (read off the `CommitMtp` ledger entry), and the
    // call ORDER `run_mtp_cycle` itself drives.
    // -----------------------------------------------------------------------

    /// T=0 greedy `ChatParams` — drives `run_mtp_cycle` down the
    /// sparse-accept (deterministic argmax) branch with all penalties at
    /// their no-op defaults. Only the fields the cycle reads are set
    /// meaningfully; the rest are inert.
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
            mtp_depth: 3,
            mtp_adaptive_depth: false,
        }
    }

    /// T=1.0 `ChatParams` — drives `run_mtp_cycle` down the DENSE stochastic
    /// `accept_with_residual` branch: `temperature == 1.0` is not greedy
    /// (`use_sparse_accept == false`) and `top_k == 0` fails
    /// `sparse_distribution_supported` (`use_sparse_stochastic_accept ==
    /// false`), so neither sparse fast path applies. All penalties stay at
    /// their no-op defaults.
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

    /// Outcome of one scripted `run_mtp_cycle` over the canned mock.
    struct ScriptedCycle {
        outcome: MtpCycleOutcome,
        ledger: Vec<Call>,
        /// `(committed_ids, k_accepted)` the cycle handed to `commit_mtp` —
        /// the exact committed-token sequence under the chosen anchor policy.
        commit_payload: Option<(Vec<u32>, usize)>,
        /// Whether the T=0 sparse-accept commit path (`mtp_accept_argmax`)
        /// actually ran. Fail-closed coverage: a test asserting the
        /// deterministic-commit contract must confirm it took that branch.
        ran_sparse: bool,
    }

    /// Run one scripted `run_mtp_cycle` over the canned mock with an explicit
    /// EV depth policy and commit anchor. Forces the sparse-accept gate ON so
    /// the deterministic T=0 branch runs, and enables the profiler so
    /// `ran_sparse` can fail-closed.
    fn run_scripted_cycle_full(
        vocab: i64,
        hidden: i64,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        depth: usize,
        last_committed_id: u32,
        ev_policy: Option<ExpectedValueDepthPolicy>,
        commit_anchor: MtpCommitAnchor,
    ) -> ScriptedCycle {
        let _force = ForceSparseAcceptGuard::force(true);
        let mut step = MockMtpStepper::with_cycle(vocab, hidden, draft_argmax, verify_argmax);
        let params = greedy_params();
        let mut rng = rand::rng();
        let mut profiler = mlx_core::decode_profiler::DecodeProfiler::new("mtp_test", "test");
        profiler.enable_for_test();
        // Embedding weight is the mock's own `[vocab, hidden]` table.
        let emb = step.embedding.clone();
        let prev_hidden =
            MxArray::from_float32(&vec![0.0f32; hidden as usize], &[1, 1, hidden]).unwrap();
        let prev_emb =
            MxArray::from_float32(&vec![0.0f32; hidden as usize], &[1, 1, hidden]).unwrap();
        let token_history: Vec<u32> = vec![1, 2, 3];
        let mut ev = ev_policy;
        let (outcome, _vh) = run_mtp_cycle(
            &mut step,
            prev_hidden,
            prev_emb,
            last_committed_id,
            &emb,
            &token_history,
            &params,
            &mut rng,
            &mut profiler,
            depth,
            ev.as_mut(),
            commit_anchor,
            None,
        )
        .expect("scripted run_mtp_cycle must succeed");
        let ledger = step.snapshot();
        let commit_payload = step.commit_payload.borrow().clone();
        let ran_sparse = profiler.ran_phase("mtp_accept_argmax");
        ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ran_sparse,
        }
    }

    /// Thin wrapper for the common case: no EV gate, `IncludeAnchor` (Step-A)
    /// commit policy. Returns just the outcome + call ledger.
    fn run_scripted_cycle(
        vocab: i64,
        hidden: i64,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        depth: usize,
        last_committed_id: u32,
    ) -> (MtpCycleOutcome, Vec<Call>) {
        let r = run_scripted_cycle_full(
            vocab,
            hidden,
            draft_argmax,
            verify_argmax,
            depth,
            last_committed_id,
            None,
            MtpCommitAnchor::IncludeAnchor,
        );
        (r.outcome, r.ledger)
    }

    /// Outcome of one scripted `run_mtp_cycle` that took the DENSE stochastic
    /// `accept_with_residual` branch. The three `ran_*` flags fail-closed:
    /// the dense branch fires `mtp_accept_loop` and NEITHER sparse phase, so a
    /// test asserts `ran_accept_loop && !ran_argmax_sparse &&
    /// !ran_stochastic_sparse` to prove it really exercised the dense path.
    struct DenseScriptedCycle {
        outcome: MtpCycleOutcome,
        ledger: Vec<Call>,
        commit_payload: Option<(Vec<u32>, usize)>,
        ran_accept_loop: bool,
        ran_argmax_sparse: bool,
        ran_stochastic_sparse: bool,
    }

    /// Run one scripted `run_mtp_cycle` down the DENSE stochastic
    /// `accept_with_residual` branch (T=1.0). Forces the sparse-accept gate
    /// OFF (defensive — T≠0 already disqualifies it). `with_cycle_dense`'s
    /// exact-one-hot logits make every draw degenerate, so the result is
    /// deterministic by construction; the FIXED RNG seed is belt-and-suspenders
    /// (with one-hot support the accept/residual draw never has a choice to
    /// make). Captures the profiler phases so the caller can prove the dense
    /// branch ran.
    ///
    /// This restores the engine-level dense-accept coverage the deleted
    /// `mod mtp_cycle_tests` provided at T=1.0 (the migrated `run_scripted_cycle`
    /// tests only exercise the T=0 sparse-accept branch).
    fn run_scripted_cycle_dense(
        vocab: i64,
        hidden: i64,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        depth: usize,
        last_committed_id: u32,
        commit_anchor: MtpCommitAnchor,
    ) -> DenseScriptedCycle {
        let _force = ForceSparseAcceptGuard::force(false);
        let mut step = MockMtpStepper::with_cycle_dense(vocab, hidden, draft_argmax, verify_argmax);
        let params = dense_params();
        let mut rng =
            <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0xD0E5_DEAD_BEEF_F00D);
        let mut profiler = mlx_core::decode_profiler::DecodeProfiler::new("mtp_dense_test", "test");
        profiler.enable_for_test();
        let emb = step.embedding.clone();
        let prev_hidden =
            MxArray::from_float32(&vec![0.0f32; hidden as usize], &[1, 1, hidden]).unwrap();
        let prev_emb =
            MxArray::from_float32(&vec![0.0f32; hidden as usize], &[1, 1, hidden]).unwrap();
        let token_history: Vec<u32> = vec![1, 2, 3];
        let (outcome, _vh) = run_mtp_cycle(
            &mut step,
            prev_hidden,
            prev_emb,
            last_committed_id,
            &emb,
            &token_history,
            &params,
            &mut rng,
            &mut profiler,
            depth,
            None,
            commit_anchor,
            None,
        )
        .expect("scripted dense run_mtp_cycle must succeed");
        DenseScriptedCycle {
            outcome,
            ledger: step.snapshot(),
            commit_payload: step.commit_payload.borrow().clone(),
            ran_accept_loop: profiler.ran_phase("mtp_accept_loop"),
            ran_argmax_sparse: profiler.ran_phase("mtp_accept_argmax"),
            ran_stochastic_sparse: profiler.ran_phase("mtp_accept_sparse_probs"),
        }
    }

    /// Assert the cycle really took the DENSE `accept_with_residual` branch:
    /// the accept loop ran and NEITHER sparse fast path did.
    fn assert_dense_branch(r: &DenseScriptedCycle, label: &str) {
        assert!(
            r.ran_accept_loop,
            "{label}: the accept loop must have run (dense branch fires `mtp_accept_loop`)"
        );
        assert!(
            !r.ran_argmax_sparse,
            "{label}: must NOT take the T=0 sparse-accept fast path (`mtp_accept_argmax`)"
        );
        assert!(
            !r.ran_stochastic_sparse,
            "{label}: must NOT take the batched sparse-stochastic fast path \
             (`mtp_accept_sparse_probs`)"
        );
    }

    /// Extract the `k_accepted` the cycle reported through its single
    /// `CommitMtp` call (the only K surface in the ledger).
    fn commit_k(ledger: &[Call]) -> usize {
        ledger
            .iter()
            .find_map(|c| match c {
                Call::CommitMtp { k, .. } => Some(*k),
                _ => None,
            })
            .expect("run_mtp_cycle must emit exactly one CommitMtp")
    }

    #[test]
    fn run_mtp_cycle_full_accept_depth3() {
        // depth 3, every draft accepted: verify argmax == draft id at 0,1,2;
        // position 3 is the full-accept bonus (id 6). The cycle commits all 3
        // drafts + the bonus (4 tokens), K == depth, and SKIPS
        // restore_and_replay_main (verify already advanced the linear state).
        let ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![3, 4, 5],
            vec![3, 4, 5, 6],
            3,
            3,
            None,
            MtpCommitAnchor::IncludeAnchor,
        );

        assert_eq!(
            outcome.tokens,
            vec![3, 4, 5, 6],
            "full accept emits 3 accepted drafts + bonus"
        );
        assert_eq!(outcome.requested_depth, 3);
        assert_eq!(outcome.effective_depth, 3);
        assert_eq!(commit_k(&ledger), 3, "K == effective_depth on full accept");
        assert_eq!(
            commit_payload,
            Some((vec![3u32, 3, 4, 5, 6], 3)),
            "full-accept IncludeAnchor commits [last_committed, all drafts, bonus]"
        );

        // Call ORDER the cycle itself drives (turn-entry reads like
        // profiler_relabel / committed_history_active / embedding_weight and
        // the Step-A forward / begin_cycle live in the macro/engine, NOT in
        // run_mtp_cycle — so they MUST NOT appear here).
        assert_eq!(
            ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 3,
                },
                Call::Rollback {
                    accepted: 3,
                    depth: 3,
                },
            ],
            "full-accept cycle: 3 drafts → snapshot → verify → commit → rollback (no replay)"
        );
        assert!(
            !ledger
                .iter()
                .any(|c| matches!(c, Call::RestoreAndReplayMain { .. })),
            "full accept must NOT restore_and_replay_main"
        );
    }

    #[test]
    fn run_mtp_cycle_full_accept_depth2() {
        // depth 2 full accept: tokens = [d0, d1, bonus] (3), K == 2, no replay.
        let (outcome, ledger) = run_scripted_cycle(8, 4, vec![2, 5], vec![2, 5, 7], 2, 4);
        assert_eq!(outcome.tokens, vec![2, 5, 7]);
        assert_eq!(outcome.effective_depth, 2);
        assert_eq!(commit_k(&ledger), 2);
        assert!(
            !ledger
                .iter()
                .any(|c| matches!(c, Call::RestoreAndReplayMain { .. })),
            "depth-2 full accept must NOT replay"
        );
    }

    #[test]
    fn run_mtp_cycle_partial_accept_rejects_at_pos1() {
        // depth 3, reject at position 1: draft ids [3,4,5]; verify argmax
        // [3, 9, *, *] → pos 0 accepts (3==3), pos 1 rejects (9 != 4) and the
        // residual 9 is emitted. Emitted tokens = [3, 9] (1 accepted draft + 1
        // residual), K == 1, and restore_and_replay_main IS called with the 1
        // accepted draft.
        let (outcome, ledger) = run_scripted_cycle(16, 4, vec![3, 4, 5], vec![3, 9, 0, 0], 3, 3);

        assert_eq!(
            outcome.tokens,
            vec![3, 9],
            "reject at pos1 emits 1 accepted draft + residual"
        );
        assert_eq!(outcome.effective_depth, 3, "all 3 drafts were still built");
        assert_eq!(commit_k(&ledger), 1, "K == accepted-draft prefix length");

        assert_eq!(
            ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 1,
                },
                Call::Rollback {
                    accepted: 1,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 2 },
            ],
            "reject cycle: drafts → snapshot → verify → commit → rollback → replay"
        );
    }

    #[test]
    fn run_mtp_cycle_all_reject_emits_residual() {
        // depth 3, reject at position 0: draft [1,2,3]; verify argmax
        // [6,7,0,0] → pos 0 rejects (6 != 1) and the residual (6) is emitted.
        // Emits exactly 1 residual, K == 0, rollback (0,3) so the dispatch
        // delta `0 - 3 = -3` rewinds the full window, and replay re-runs only
        // the anchor (`[last_committed]`, len 1).
        let ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![1, 2, 3],
            vec![6, 7, 0, 0],
            3,
            0,
            None,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_eq!(
            outcome.tokens,
            vec![6],
            "all-reject emits exactly 1 residual"
        );
        assert_eq!(outcome.effective_depth, 3, "all 3 drafts were still built");
        assert_eq!(commit_k(&ledger), 0, "K == 0 on first-position reject");
        assert_eq!(
            commit_payload,
            Some((vec![0u32, 6], 0)),
            "all-reject IncludeAnchor commits [last_committed, residual]"
        );
        assert_eq!(
            ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 0,
                },
                Call::Rollback {
                    accepted: 0,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 1 },
            ],
            "all-reject: drafts → snapshot → verify → commit → rollback → replay(anchor only)"
        );
    }

    #[test]
    fn run_mtp_cycle_depth_one_degenerates() {
        // depth 1: 1 draft + 1 verify slot. Full accept → 2 tokens
        // [draft, bonus]; K == 1; verify already advanced the linear state so
        // there is NO replay.
        let ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![5],
            vec![5, 7],
            1,
            0,
            None,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_eq!(
            outcome.tokens,
            vec![5, 7],
            "depth-1 full accept = [draft, bonus]"
        );
        assert_eq!(outcome.effective_depth, 1);
        assert_eq!(commit_k(&ledger), 1);
        assert_eq!(
            commit_payload,
            Some((vec![0u32, 5, 7], 1)),
            "depth-1 full-accept commits [last_committed, draft, bonus]"
        );
        assert!(
            !ledger
                .iter()
                .any(|c| matches!(c, Call::RestoreAndReplayMain { .. })),
            "depth-1 full accept must NOT replay"
        );
    }

    #[test]
    fn run_mtp_cycle_partial_reject_at_pos2_reports_k2() {
        // depth 3, reject at position 2: draft [1,2,3]; verify argmax
        // [1,2,6,0] → pos 0,1 accept, pos 2 rejects (6 != 3), residual 6.
        // Emits [1,2,6] (2 accepted drafts + residual). K == 2 (NOT 3 — the
        // residual has no draft K/V slot and is excluded), rollback (2,3),
        // replay = [anchor, d_0, d_1] (len 3). Locks the off-by-one regression.
        let ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            16,
            4,
            vec![1, 2, 3],
            vec![1, 2, 6, 0],
            3,
            0,
            None,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_eq!(
            outcome.tokens,
            vec![1, 2, 6],
            "2 accepted drafts + residual"
        );
        assert_eq!(
            commit_k(&ledger),
            2,
            "K == accepted-draft prefix length (residual excluded)"
        );
        assert_eq!(
            commit_payload,
            Some((vec![0u32, 1, 2, 6], 2)),
            "partial-reject IncludeAnchor commits [last_committed, accepted drafts, residual]"
        );
        assert_eq!(
            ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 2,
                },
                Call::Rollback {
                    accepted: 2,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 3 },
            ],
            "partial-reject K=2: replay [anchor, d_0, d_1] (len 3)"
        );
    }

    // ---- DENSE stochastic `accept_with_residual` branch (T=1.0) ----
    // The tests above force the T=0 sparse-accept fast path. These three drive
    // the same accept / partial-reject / all-reject contracts through the DENSE
    // `accept_with_residual` branch instead (T=1.0, exact-one-hot logits →
    // deterministic by construction), restoring the engine-level coverage the
    // deleted `mod mtp_cycle_tests` provided at T=1.0. Each asserts (via
    // `assert_dense_branch`) that it really took the dense path — the accept
    // loop ran and NEITHER sparse fast path did.

    #[test]
    fn run_mtp_cycle_dense_full_accept_depth3() {
        // depth 3, every draft accepted through the DENSE accept ratio
        // (draft logits == verify logits at each accept position → ratio
        // exactly 1.0). Commits 3 drafts + bonus, K == depth, no replay.
        let r = run_scripted_cycle_dense(
            8,
            4,
            vec![3, 4, 5],
            vec![3, 4, 5, 6],
            3,
            3,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_dense_branch(&r, "dense_full_accept");
        assert_eq!(
            r.outcome.tokens,
            vec![3, 4, 5, 6],
            "dense full accept emits 3 accepted drafts + bonus"
        );
        assert_eq!(r.outcome.effective_depth, 3);
        assert_eq!(
            r.commit_payload,
            Some((vec![3u32, 3, 4, 5, 6], 3)),
            "dense full-accept IncludeAnchor commits [last_committed, all drafts, bonus]"
        );
        assert_eq!(
            r.ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 3,
                },
                Call::Rollback {
                    accepted: 3,
                    depth: 3,
                },
            ],
            "dense full-accept: 3 drafts → snapshot → verify → commit → rollback (no replay)"
        );
    }

    #[test]
    fn run_mtp_cycle_dense_partial_reject_at_pos2() {
        // depth 3, dense accept at pos 0,1 (ratio 1.0), reject at pos 2 (target
        // mass sits on verifier argmax 6, so the dense reject + residual draw
        // lands on 6). Emits [1,2,6], K == 2, rollback (2,3), replay len 3.
        let r = run_scripted_cycle_dense(
            16,
            4,
            vec![1, 2, 3],
            vec![1, 2, 6, 0],
            3,
            0,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_dense_branch(&r, "dense_partial_reject");
        assert_eq!(
            r.outcome.tokens,
            vec![1, 2, 6],
            "dense partial-reject: 2 accepted drafts + residual"
        );
        assert_eq!(
            r.commit_payload,
            Some((vec![0u32, 1, 2, 6], 2)),
            "dense partial-reject IncludeAnchor commits [last_committed, accepted drafts, residual]"
        );
        assert_eq!(
            r.ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 2,
                },
                Call::Rollback {
                    accepted: 2,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 3 },
            ],
            "dense partial-reject K=2: replay [anchor, d_0, d_1] (len 3)"
        );
    }

    #[test]
    fn run_mtp_cycle_dense_all_reject_emits_residual() {
        // depth 3, dense reject at position 0 (target mass on verifier argmax
        // 6 → residual draw is 6). Emits exactly 1 residual, K == 0, rollback
        // (0,3), replay re-runs only the anchor (len 1).
        let r = run_scripted_cycle_dense(
            8,
            4,
            vec![1, 2, 3],
            vec![6, 7, 0, 0],
            3,
            0,
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_dense_branch(&r, "dense_all_reject");
        assert_eq!(
            r.outcome.tokens,
            vec![6],
            "dense all-reject emits exactly 1 residual"
        );
        assert_eq!(
            r.commit_payload,
            Some((vec![0u32, 6], 0)),
            "dense all-reject IncludeAnchor commits [last_committed, residual]"
        );
        assert_eq!(
            r.ledger,
            vec![
                Call::DraftStep,
                Call::DraftStep,
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 3 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 0,
                },
                Call::Rollback {
                    accepted: 0,
                    depth: 3,
                },
                Call::RestoreAndReplayMain { accepted: 1 },
            ],
            "dense all-reject: drafts → snapshot → verify → commit → rollback → replay(anchor only)"
        );
    }

    #[test]
    fn run_mtp_cycle_ev_depth_gate_shortens_effective_depth() {
        // Caller requests depth 3, but the EV cost model (accept ewma
        // [0.70, 0.10, ..], `min_extra_accept` 0.30) votes against deepening
        // past `base_depth = 1`, so verify/rollback/commit must all use the
        // shortened `effective_depth = 1`. `for_test` leaves `allow_deepen`
        // true, so the cost model is the sole gate (matches the original
        // closure-driven contract test).
        let ev = ExpectedValueDepthPolicy::for_test(3, 1, [0.70, 0.10, 0.05, 0.05, 0.05], 0.30);
        let ScriptedCycle {
            outcome,
            ledger,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![1, 2, 3],
            vec![1, 4],
            3,
            0,
            Some(ev),
            MtpCommitAnchor::IncludeAnchor,
        );
        assert_eq!(outcome.requested_depth, 3);
        assert_eq!(
            outcome.effective_depth, 1,
            "EV gate shortened the cycle to one draft"
        );
        assert_eq!(
            outcome.tokens,
            vec![1, 4],
            "shortened full accept emits the accepted draft plus bonus"
        );
        assert_eq!(commit_k(&ledger), 1);
        assert_eq!(
            commit_payload,
            Some((vec![0u32, 1, 4], 1)),
            "commit payload matches the shortened verify window"
        );
        assert_eq!(
            ledger,
            vec![
                Call::DraftStep,
                Call::SnapshotMainLinear,
                Call::VerifyStep { depth: 1 },
                Call::CommitMtp {
                    anchor: MtpCommitAnchor::IncludeAnchor,
                    k: 1,
                },
                Call::Rollback {
                    accepted: 1,
                    depth: 1,
                },
            ],
            "EV-gated cycle: 1 draft → snapshot → verify(depth 1) → commit → rollback (no replay)"
        );
    }

    #[test]
    fn run_mtp_cycle_chained_full_accept_skips_anchor() {
        // Chained cycle (`SkipAlreadyCommittedAnchor`): the anchor was already
        // committed by the prior cycle, so a full-accept commit carries only
        // the newly emitted tokens `[d_0, d_1, d_2, bonus]` (K+1, no anchor).
        let ScriptedCycle {
            outcome,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![1, 2, 3],
            vec![1, 2, 3, 4],
            3,
            0,
            None,
            MtpCommitAnchor::SkipAlreadyCommittedAnchor,
        );
        assert_eq!(outcome.tokens, vec![1, 2, 3, 4]);
        assert_eq!(
            commit_payload,
            Some((vec![1u32, 2, 3, 4], 3)),
            "chained full-accept commits only newly emitted tokens (no anchor)"
        );
    }

    #[test]
    fn run_mtp_cycle_chained_partial_reject_skips_anchor() {
        // Chained partial reject (K=2): commit carries only `[d_0, d_1,
        // residual]` — the anchor is not re-committed.
        let ScriptedCycle {
            outcome,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![1, 2, 3],
            vec![1, 2, 6, 0],
            3,
            0,
            None,
            MtpCommitAnchor::SkipAlreadyCommittedAnchor,
        );
        assert_eq!(outcome.tokens, vec![1, 2, 6]);
        assert_eq!(
            commit_payload,
            Some((vec![1u32, 2, 6], 2)),
            "chained partial-reject must not re-commit the anchor token"
        );
    }

    #[test]
    fn run_mtp_cycle_chained_all_reject_single_residual() {
        // Chained all-reject (K=0): commit carries only the single residual
        // (`[residual]`, K+1 = 1) under the chained one-token commit path.
        let ScriptedCycle {
            outcome,
            commit_payload,
            ..
        } = run_scripted_cycle_full(
            8,
            4,
            vec![1, 2, 3],
            vec![6, 7, 0, 0],
            3,
            0,
            None,
            MtpCommitAnchor::SkipAlreadyCommittedAnchor,
        );
        assert_eq!(outcome.tokens, vec![6]);
        assert_eq!(
            commit_payload,
            Some((vec![6u32], 0)),
            "chained all-reject uses the one-token residual commit path"
        );
    }

    /// The T=0 safety gate that graduates `MLX_MTP_EV_ALLOW_DEEPEN`.
    ///
    /// Invariant: intra-cycle deepening can only EXTEND the committed sequence
    /// — it must NEVER mutate an already-committed prefix. The SAME
    /// deterministic T=0 cycle is run twice, differing only in `allow_deepen`
    /// (shallow `false` stops the gate at `base_depth = 1`; deep `true` extends
    /// it to `max_depth = 3`). `accept_ewma` pinned high + costs zeroed
    /// (`for_test`) so the cost model always votes to deepen when allowed —
    /// `allow_deepen` is the SOLE difference. With drafter/verifier argmaxes
    /// equal on every overlapping position both runs full-accept, and the
    /// shallow token/commit window MUST be a byte-identical prefix of the deep
    /// one.
    ///
    /// GREEN => the Rust accept/commit layer the EV gate controls is
    /// depth-invariant at T=0 => the deepen flag is safe. RED => a REAL safety
    /// violation; keep the flag OFF and root-cause. Do NOT weaken this test.
    #[test]
    fn run_mtp_cycle_ev_deepen_t0_committed_tokens_byte_identical() {
        // draft d_0=1, d_1=2, d_2=3; verifier argmax matches each plus a bonus
        // argmax (4) at the final slot — depth-independent (causal) per slot.
        let run = |allow_deepen: bool| -> ScriptedCycle {
            let mut ev =
                ExpectedValueDepthPolicy::for_test(3, 1, [0.99, 0.99, 0.99, 0.99, 0.99], 0.0);
            ev.set_allow_deepen(allow_deepen);
            run_scripted_cycle_full(
                8,
                4,
                vec![1, 2, 3],
                vec![1, 2, 3, 4],
                3,
                0,
                Some(ev),
                MtpCommitAnchor::IncludeAnchor,
            )
        };

        let shallow = run(false);
        let deep = run(true);

        // Fail closed: the byte-equivalence claim is only meaningful if both
        // runs drove the production T=0 sparse-accept commit path.
        assert!(
            shallow.ran_sparse && deep.ran_sparse,
            "both runs must exercise the T=0 sparse-accept commit path"
        );

        // Sanity: the flag actually changed the drafted depth (else vacuous).
        assert_eq!(
            shallow.outcome.effective_depth, 1,
            "allow_deepen=false stops the gate at base_depth=1"
        );
        assert_eq!(
            deep.outcome.effective_depth, 3,
            "allow_deepen=true extends the gate to max_depth on a full-accept chain"
        );

        assert_eq!(shallow.outcome.tokens, vec![1u32, 2]);
        assert_eq!(deep.outcome.tokens, vec![1u32, 2, 3, 4]);

        // THE SAFETY INVARIANT: the shallow emitted-token window is a
        // byte-identical PREFIX of the deep window — deepening only appends.
        assert!(
            deep.outcome
                .tokens
                .starts_with(&shallow.outcome.tokens[..1]),
            "deepen must not mutate the first committed token: shallow={:?} deep={:?}",
            shallow.outcome.tokens,
            deep.outcome.tokens
        );
        assert_eq!(
            shallow.outcome.tokens[1], deep.outcome.tokens[1],
            "shallow full-accept bonus@K_s equals the token deeper drafting commits at that slot"
        );

        // Commit payloads carry the same invariant (IncludeAnchor →
        // [last_committed, emitted...]).
        let (shallow_ids, shallow_k) = shallow.commit_payload.expect("shallow commit");
        let (deep_ids, deep_k) = deep.commit_payload.expect("deep commit");
        assert_eq!(shallow_ids, vec![0u32, 1, 2]);
        assert_eq!(deep_ids, vec![0u32, 1, 2, 3, 4]);
        assert_eq!(shallow_k, 1);
        assert_eq!(deep_k, 3);
        assert_eq!(
            shallow_ids[..2],
            deep_ids[..2],
            "committed anchor + first accepted draft are byte-identical across depths"
        );
    }

    // -----------------------------------------------------------------------
    // `run_mtp_turn` integration tests — DRIVE the relocated OUTER MTP loop
    // end-to-end over a scripted `MockMtpBackend` (whose `begin_mtp_decode`
    // hands back a turn-scripted `MockMtpStepper`). NO model, NO Metal. The
    // mock argmaxes are fake, so the assertions are STRUCTURAL: the emitted
    // token sequence, the finish_reason, the `last_in_cache` / `desynced`
    // outs, and the `MtpStepper` call ledger (forward / begin_cycle / draft /
    // snapshot / verify / commit / rollback / rollback_unemitted /
    // take_replay_error / into_desynced) the engine drives.
    //
    // The mock stepper reports no chained-cycle support, so the loop runs its
    // always-Step-A mode on every GPU generation: the chained default is on
    // from M5, and these ledgers assert the Step-A shape.
    // -----------------------------------------------------------------------

    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    use mlx_core::engine::backend::{
        ChatBackend, FinalizeArgs, MtpBackend, MtpTurnSetup, ResetScope, SaveStateArgs, TurnSetup,
    };
    use mlx_core::engine::penalties::{ReasoningClose, ReasoningTracker};
    use mlx_core::engine::types::ChatResult;
    use mlx_core::stream::Stream;
    use mlx_core::tokenizer::Qwen3Tokenizer;

    /// A never-constructed [`DecodeStep`] so `MockMtpBackend` can satisfy the
    /// `ChatBackend::Decode<'a>: DecodeStep` bound. `begin_decode` is never
    /// called on the MTP path, so the methods are unreachable in practice —
    /// they propagate an error instead of panicking (no `unreachable!`).
    struct NeverDecode;
    impl mlx_core::engine::backend::DecodeStep for NeverDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            Err(Error::from_reason("NeverDecode::forward must not run"))
        }
        fn eval_step(&mut self, _next_token: &MxArray, _logits: &MxArray, _budget_forced: bool) {}
    }

    /// Scripted [`MtpBackend`] for the `run_mtp_turn` integration tests. Holds
    /// the turn script + the canned terminal outs; `begin_mtp_decode` builds a
    /// fresh `MockMtpStepper` wired to the shared ledger so the test can read
    /// the call sequence AFTER `run_mtp_turn` consumes the stepper.
    struct MockMtpBackend {
        vocab: i64,
        hidden: i64,
        step_a_tokens: Vec<i32>,
        cycles: Vec<CycleArgmax>,
        /// Canned [`MtpStepper::into_desynced`] terminal (paged MUST be false;
        /// flat/MoE may set true on a mid-cycle stop).
        desynced: bool,
        /// Optional rollback failure surfaced immediately via `take_rollback_error`
        /// before token emission.
        rollback_error: Option<&'static str>,
        /// Optional full-accept rollback replay failure surfaced only at the
        /// post-loop `take_replay_error` check.
        replay_error: Option<&'static str>,
        /// Shared ledger the constructed stepper mirrors every call into.
        ledger: Rc<RefCell<Vec<Call>>>,
        /// Records that `begin_mtp_decode` ran exactly once.
        begin_calls: std::cell::Cell<usize>,
        /// Last counts passed to `record_turn_mtp_acceptance` (the
        /// engine's acceptance-gate hook); `None` when never called.
        recorded_counts: std::cell::RefCell<Option<(u64, u64)>>,
        /// H2 knobs forwarded into the constructed stepper — see
        /// [`MockMtpStepper::flip_cancel_on_forward`] /
        /// [`MockMtpStepper::flip_cancel_on_commit`].
        flip_cancel_on_forward: Option<Arc<AtomicBool>>,
        flip_cancel_on_commit: Option<Arc<AtomicBool>>,
        /// Shared with the constructed stepper: the mock target-state frontier
        /// (see [`MockMtpStepper::state_pos`]), readable after `run_mtp_turn`
        /// consumed the stepper.
        state_pos: Rc<std::cell::Cell<i64>>,
        /// The `setup.lookahead_rows` value `begin_mtp_decode` received —
        /// pins the engine's plan-property threading (I1).
        lookahead_rows_seen: std::cell::Cell<usize>,
        /// Per-cycle reservation budget forwarded into the constructed
        /// stepper — see [`MockMtpStepper::reserve_ok_budget`].
        reserve_ok_budget: Option<usize>,
        /// One-sided-rewind knobs forwarded into the constructed stepper —
        /// see [`MockMtpStepper::recurrent_pos`].
        forget_recurrent_on_rollback: bool,
        forget_recurrent_on_rollback_unemitted: bool,
        positions: Option<Positions>,
        chained: bool,
        spans: Rc<RefCell<Vec<Span>>>,
    }

    impl MockMtpBackend {
        fn new(
            vocab: i64,
            hidden: i64,
            step_a_tokens: Vec<i32>,
            cycles: Vec<CycleArgmax>,
            desynced: bool,
        ) -> Self {
            Self {
                vocab,
                hidden,
                step_a_tokens,
                cycles,
                desynced,
                rollback_error: None,
                replay_error: None,
                ledger: Rc::new(RefCell::new(Vec::new())),
                begin_calls: std::cell::Cell::new(0),
                recorded_counts: std::cell::RefCell::new(None),
                flip_cancel_on_forward: None,
                flip_cancel_on_commit: None,
                state_pos: Rc::new(std::cell::Cell::new(0)),
                lookahead_rows_seen: std::cell::Cell::new(usize::MAX),
                reserve_ok_budget: None,
                forget_recurrent_on_rollback: false,
                forget_recurrent_on_rollback_unemitted: false,
                positions: None,
                chained: false,
                spans: Rc::new(RefCell::new(Vec::new())),
            }
        }

        /// A turn over a position script (vocab 32).
        fn positions(targets: Vec<i32>, misses: Vec<usize>) -> Self {
            let mut backend = Self::new(32, 4, Vec::new(), Vec::new(), false);
            backend.positions = Some(Positions { targets, misses });
            backend
        }

        /// The stepper reports chained-cycle support; the loop chains when
        /// the process switch is on too.
        fn with_chained_cycles(mut self, chained: bool) -> Self {
            self.chained = chained;
            self
        }

        fn spans(&self) -> Vec<Span> {
            self.spans.borrow().clone()
        }

        /// Model a stepper whose `rollback` rewinds only its attention side,
        /// leaving `recurrent_tokens` stale at the verify frontier.
        fn with_forgotten_recurrent_on_rollback(mut self) -> Self {
            self.forget_recurrent_on_rollback = true;
            self
        }

        /// Model a stepper whose `rollback_unemitted` rewinds only its
        /// attention side, leaving `recurrent_tokens` stale.
        fn with_forgotten_recurrent_on_rollback_unemitted(mut self) -> Self {
            self.forget_recurrent_on_rollback_unemitted = true;
            self
        }

        fn with_rollback_error(mut self, reason: &'static str) -> Self {
            self.rollback_error = Some(reason);
            self
        }

        fn with_replay_error(mut self, reason: &'static str) -> Self {
            self.replay_error = Some(reason);
            self
        }

        /// Admit only the first `budget` per-cycle lookahead reservations;
        /// every later one reports exhaustion (`Ok(false)`).
        fn with_reserve_ok_budget(mut self, budget: usize) -> Self {
            self.reserve_ok_budget = Some(budget);
            self
        }

        /// H2: flip `flag` TRUE inside every Step-A forward (first flip is
        /// the observable one — the flag is monotonic for the turn).
        fn with_cancel_flip_on_forward(mut self, flag: Arc<AtomicBool>) -> Self {
            self.flip_cancel_on_forward = Some(flag);
            self
        }

        /// H2: flip `flag` TRUE inside every `commit_mtp` (between the
        /// cycle's verify and the engine's emit loop).
        fn with_cancel_flip_on_commit(mut self, flag: Arc<AtomicBool>) -> Self {
            self.flip_cancel_on_commit = Some(flag);
            self
        }

        fn ledger_snapshot(&self) -> Vec<Call> {
            self.ledger.borrow().clone()
        }
    }

    // Minimal `ChatBackend` surface — apart from `execution_plan` (read once
    // at turn entry for the lookahead margin), `run_mtp_turn` calls none of
    // these (it only drives `begin_mtp_decode` + the `MtpStepper`), so the
    // never-reached methods propagate an error instead of panicking.
    impl ChatBackend for MockMtpBackend {
        fn execution_plan(&self) -> mlx_core::engine::plan::ExecutionPlan {
            // Publish a flat NativeMtp plan so `run_mtp_turn`'s
            // `turn_lookahead_rows` read is exercised (recorded via
            // `lookahead_rows_seen`); everything else stays text-only.
            mlx_core::engine::plan::ExecutionPlan {
                speculative: Some(mlx_core::engine::plan::SpeculativePlan {
                    kind: mlx_core::engine::plan::SpeculativeKind::NativeMtp,
                    supported_input_media: mlx_core::engine::plan::MediaCapabilities::NONE,
                    supported_context_media: mlx_core::engine::plan::MediaCapabilities::NONE,
                    supports_paged_attention: false,
                    supports_streaming: true,
                }),
                ..mlx_core::engine::plan::ExecutionPlan::TEXT_ONLY
            }
        }
        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            Err(Error::from_reason(
                "MockMtpBackend::tokenizer must not run (run_mtp_turn never reads it)",
            ))
        }
        fn family_name(&self) -> &'static str {
            "mock_mtp"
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
            Err(Error::from_reason("MockMtpBackend::prefill must not run"))
        }

        type Decode<'a>
            = NeverDecode
        where
            Self: 'a;

        fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
            Err(Error::from_reason(
                "MockMtpBackend::begin_decode must not run on the MTP path",
            ))
        }

        fn finalize_turn(&self, _args: FinalizeArgs<'_>) -> Result<ChatResult> {
            Err(Error::from_reason(
                "MockMtpBackend::finalize_turn must not run (run_mtp_turn never finalizes)",
            ))
        }
    }

    impl MtpBackend for MockMtpBackend {
        type MtpDecode<'a>
            = MockMtpStepper
        where
            Self: 'a;

        fn begin_mtp_decode(&mut self, setup: &MtpTurnSetup<'_>) -> Result<Self::MtpDecode<'_>> {
            self.begin_calls.set(self.begin_calls.get() + 1);
            self.lookahead_rows_seen.set(setup.lookahead_rows);
            let mut step = MockMtpStepper::with_turn(
                self.vocab,
                self.hidden,
                self.step_a_tokens.clone(),
                self.cycles.clone(),
            );
            step.desynced = self.desynced;
            if let Some(reason) = self.rollback_error {
                *step.rollback_error.borrow_mut() = Some(Error::from_reason(reason));
            }
            if let Some(reason) = self.replay_error {
                *step.replay_error.borrow_mut() = Some(Error::from_reason(reason));
            }
            step.shared_ledger = Some(Rc::clone(&self.ledger));
            step.flip_cancel_on_forward = self.flip_cancel_on_forward.clone();
            step.flip_cancel_on_commit = self.flip_cancel_on_commit.clone();
            step.state_pos = Rc::clone(&self.state_pos);
            step.reserve_ok_budget = self.reserve_ok_budget;
            step.forget_recurrent_on_rollback = self.forget_recurrent_on_rollback;
            step.forget_recurrent_on_rollback_unemitted =
                self.forget_recurrent_on_rollback_unemitted;
            if let Some(turn) = step.turn.as_mut() {
                turn.positions = self.positions.clone();
            }
            step.chained = self.chained;
            step.spans = Rc::clone(&self.spans);
            Ok(step)
        }

        fn record_turn_mtp_acceptance(&mut self, accepted: u64, attempted: u64) {
            self.ledger.borrow_mut().push(Call::RecordTurnMtpAcceptance);
            *self.recorded_counts.borrow_mut() = Some((accepted, attempted));
        }
    }

    struct TurnOut {
        outcome: mlx_core::engine::penalties::ReasoningOutcome,
        acceptance: Option<(f64, Vec<f64>, u32)>,
        generated: Vec<u32>,
        profiled_generated_tokens: u64,
        profiled_decode_tokens: u64,
        finish_reason: String,
        last_in_cache: bool,
        desynced: bool,
        rollback_unemitted: usize,
        ledger: Vec<Call>,
    }

    /// Drive `run_mtp_turn` over the scripted backend with greedy T=0 params
    /// (sparse-accept forced ON so the deterministic argmax branch runs). The
    /// prefill seed `y` is `first_token`; `max_new_tokens` bounds the budget.
    fn drive_turn(
        backend: &mut MockMtpBackend,
        first_token: u32,
        max_new_tokens: i32,
        eos_id: u32,
        depth: usize,
    ) -> TurnOut {
        drive_turn_with_cancel(backend, first_token, max_new_tokens, eos_id, depth, None)
    }

    /// [`drive_turn`] with an H2 sync cancel flag threaded into
    /// `MtpTurnArgs.cancel_flag` — the streaming ctx stays `None`, so any
    /// "cancelled" outcome can ONLY come from the ungated sync polls.
    fn drive_turn_with_cancel(
        backend: &mut MockMtpBackend,
        first_token: u32,
        max_new_tokens: i32,
        eos_id: u32,
        depth: usize,
        cancel_flag: Option<&AtomicBool>,
    ) -> TurnOut {
        drive_turn_with_tracker(
            backend,
            first_token,
            max_new_tokens,
            eos_id,
            depth,
            cancel_flag,
            ReasoningTracker::new(false, None, &[]),
        )
    }

    fn drive_turn_with_tracker(
        backend: &mut MockMtpBackend,
        first_token: u32,
        max_new_tokens: i32,
        eos_id: u32,
        depth: usize,
        cancel_flag: Option<&AtomicBool>,
        tracker: ReasoningTracker,
    ) -> TurnOut {
        let params = {
            let mut p = greedy_params();
            p.max_new_tokens = max_new_tokens;
            p.mtp_depth = depth;
            p
        };
        drive_turn_with_params(backend, first_token, params, eos_id, cancel_flag, tracker)
    }

    fn drive_turn_with_params(
        backend: &mut MockMtpBackend,
        first_token: u32,
        params: ChatParams,
        eos_id: u32,
        cancel_flag: Option<&AtomicBool>,
        mut tracker: ReasoningTracker,
    ) -> TurnOut {
        let _force_sparse = ForceSparseAcceptGuard::force(true);
        let max_new_tokens = params.max_new_tokens;
        let depth = params.mtp_depth;
        let mut profiler = mlx_core::decode_profiler::DecodeProfiler::new("mtp_turn_test", "test");
        // The production profiler is enabled by tracing/profiling config. Force
        // it on here so `mark_first_token` participates in the test-only total
        // while the scripted turn still runs without a model.
        profiler.enable_for_test();
        let mut generated: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<Instant> = None;
        let mut rng = rand::rng();
        let y = MxArray::from_int32(&[first_token as i32], &[1])
            .unwrap_or_else(|e| panic!("y construction: {}", e.reason));
        let generation_stream = Stream::generation();

        let outcome = run_mtp_turn(
            backend,
            &mut rng,
            MtpTurnArgs {
                y,
                depth,
                params: &params,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens,
                eos_id,
                generated_tokens: &mut generated,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                prompt_hidden: None,
                prompt_hidden_ids: None,
                cancel_flag,
            },
            // The whole-turn mock tests drive the SYNC path.
            None,
        )
        .unwrap_or_else(|e| panic!("run_mtp_turn failed: {}", e.reason));

        // The loop keeps token_history in lockstep with generated_tokens.
        assert_eq!(token_history, generated, "history must mirror generated");
        let (profiled_generated_tokens, profiled_decode_tokens) = profiler.token_counts_for_test();

        TurnOut {
            outcome: tracker.outcome(),
            acceptance: profiler.mtp_acceptance_summary(),
            generated,
            profiled_generated_tokens,
            profiled_decode_tokens,
            finish_reason,
            last_in_cache: outcome.last_in_cache,
            desynced: outcome.desynced,
            rollback_unemitted: outcome.rollback_unemitted,
            ledger: backend.ledger_snapshot(),
        }
    }

    /// Plain decoding over a position script: the end token when one is due,
    /// else the target, until `eos` or `max` tokens.
    fn plain(
        targets: &[i32],
        mut tracker: ReasoningTracker,
        eos: u32,
        max: usize,
    ) -> (Vec<u32>, mlx_core::engine::penalties::ReasoningOutcome) {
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

    fn verify_depths(ledger: &[Call]) -> Vec<usize> {
        ledger
            .iter()
            .filter_map(|c| match c {
                Call::VerifyStep { depth } => Some(*depth),
                _ => None,
            })
            .collect()
    }

    /// Content tokens 1..=7 by position; no end token, no EOS.
    fn content(n: usize) -> i32 {
        1 + (n % 7) as i32
    }

    /// 507 thinking tokens of a loop, then the loop goes on: the guard hits at
    /// 512 and the cut lands 64 tokens on; the cycle that holds the cut runs
    /// at full depth and selects the end at its cut row.
    #[test]
    fn a_cycle_hit_inside_an_mtp_cycle_cuts_as_a_row() {
        for depth in [1, 3] {
            for chained in [false, true] {
                let mut targets = vec![5; 200];
                targets[75] = 15;
                let mut backend =
                    MockMtpBackend::positions(targets, Vec::new()).with_chained_cycles(chained);
                let mut tracker = ReasoningTracker::guarded(true, None, &[8, 9], true);
                for _ in 0..507 {
                    tracker.observe_token(5);
                }
                let out = drive_turn_with_tracker(&mut backend, 5, 200, 15, depth, None, tracker);
                let label = format!("depth={depth}, chained={chained}");
                assert!(out.generated[..69].iter().all(|&t| t == 5), "{label}");
                assert_eq!(&out.generated[69..71], &[8, 9], "{label}");
                assert!(out.generated[71..75].iter().all(|&t| t == 5), "{label}");
                assert_eq!(out.generated.len(), 76, "{label}");
                assert_eq!(out.finish_reason, "stop", "{label}");
                assert!(
                    verify_depths(&out.ledger).iter().all(|&d| d == depth),
                    "{label}: {:?}",
                    verify_depths(&out.ledger)
                );
                assert!(
                    backend
                        .spans()
                        .iter()
                        .any(|span| span.start <= 69 && 69 < span.start + span.emitted),
                    "{label}: a cycle selects the end at its cut row"
                );
                assert_eq!(out.outcome.close, Some(ReasoningClose::Cycle), "{label}");
                assert!(!out.desynced);
            }
        }
    }

    #[test]
    fn thinking_budget_is_exact_across_mtp_cycles() {
        let end = [8, 10, 9];
        for budget in [0, 1, 2, 3, 5, 12, 16] {
            for depth in [1, 3, 5] {
                for chained in [false, true] {
                    let stop = budget as usize + end.len() + 10;
                    let mut targets: Vec<i32> = (0..200).map(content).collect();
                    targets[stop] = 15;
                    let misses = vec![2, 7, budget as usize + 1, budget as usize + 5];
                    let mut backend = MockMtpBackend::positions(targets.clone(), misses)
                        .with_chained_cycles(chained);
                    let tracker = || ReasoningTracker::new(true, Some(budget), &end);
                    let out = drive_turn_with_tracker(
                        &mut backend,
                        targets[0] as u32,
                        200,
                        15,
                        depth,
                        None,
                        tracker(),
                    );
                    let (expected, outcome) = plain(&targets, tracker(), 15, 200);
                    let label = format!("budget={budget}, depth={depth}, chained={chained}");
                    assert_eq!(out.generated, expected, "{label}");
                    assert_eq!(out.outcome, outcome, "{label}");
                    assert_eq!(out.outcome.close, Some(ReasoningClose::Budget), "{label}");
                    assert_eq!(out.outcome.cut_at, Some(budget as u32), "{label}");
                    assert_eq!(out.finish_reason, "stop", "{label}");
                    assert!(
                        verify_depths(&out.ledger).iter().all(|&d| d == depth),
                        "{label}: every cycle keeps its depth, {:?}",
                        verify_depths(&out.ledger)
                    );
                    assert!(!out.desynced, "{label}");
                }
            }
        }
    }

    /// Plain decoding that stops on any of `stops`.
    fn plain_stops(
        targets: &[i32],
        mut tracker: ReasoningTracker,
        stops: &[u32],
        max: usize,
    ) -> (Vec<u32>, mlx_core::engine::penalties::ReasoningOutcome) {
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

    /// `max_new_tokens` reached inside the end text: the turn ends there,
    /// as plain decoding does.
    #[test]
    fn max_new_tokens_inside_the_end_matches_plain() {
        let end = [8, 10, 11, 12, 9];
        for budget in [0, 1, 3, 5] {
            for inside in 1..end.len() {
                for depth in [1, 3, 5] {
                    for chained in [false, true] {
                        let max = budget as usize + inside;
                        let targets: Vec<i32> = (0..200).map(content).collect();
                        let misses = vec![2, budget as usize + 1];
                        let mut backend = MockMtpBackend::positions(targets.clone(), misses)
                            .with_chained_cycles(chained);
                        let tracker = || ReasoningTracker::new(true, Some(budget), &end);
                        let out = drive_turn_with_tracker(
                            &mut backend,
                            targets[0] as u32,
                            max as i32,
                            15,
                            depth,
                            None,
                            tracker(),
                        );
                        let (expected, outcome) = plain(&targets, tracker(), 15, max);
                        let label = format!(
                            "budget={budget}, inside={inside}, depth={depth}, chained={chained}"
                        );
                        assert_eq!(out.generated, expected, "{label}");
                        assert_eq!(out.outcome, outcome, "{label}");
                        assert_eq!(out.finish_reason, "length", "{label}");
                        assert!(!out.desynced, "{label}");
                    }
                }
            }
        }
    }

    /// An EOS, or an extra EOS id, inside the end text stops the turn on it,
    /// as plain decoding does.
    #[test]
    fn an_eos_inside_the_end_stops_the_turn() {
        for (label, end, extra) in [
            ("eos", [8, 15, 9], Vec::new()),
            ("extra eos", [8, 14, 9], vec![14]),
        ] {
            for budget in [0, 1, 3, 5] {
                for depth in [1, 3, 5] {
                    for chained in [false, true] {
                        let targets: Vec<i32> = (0..200).map(content).collect();
                        let misses = vec![2, budget as usize + 1];
                        let mut backend = MockMtpBackend::positions(targets.clone(), misses)
                            .with_chained_cycles(chained);
                        let tracker = || ReasoningTracker::new(true, Some(budget), &end);
                        let mut params = greedy_params();
                        params.max_new_tokens = 200;
                        params.mtp_depth = depth;
                        params.extra_eos_ids = extra.clone();
                        let out = drive_turn_with_params(
                            &mut backend,
                            targets[0] as u32,
                            params,
                            15,
                            None,
                            tracker(),
                        );
                        let mut stops = vec![15];
                        stops.extend(&extra);
                        let (expected, outcome) = plain_stops(&targets, tracker(), &stops, 200);
                        let label =
                            format!("{label}: budget={budget}, depth={depth}, chained={chained}");
                        assert_eq!(expected.len(), budget as usize + 2, "{label}");
                        assert_eq!(out.generated, expected, "{label}");
                        assert_eq!(out.outcome, outcome, "{label}");
                        assert_eq!(out.finish_reason, "stop", "{label}");
                        assert!(!out.desynced, "{label}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_64_token_end_takes_at_most_twelve_cycles_at_depth_5() {
        let mut end = vec![10u32; 63];
        end.push(9);
        let budget = 3;
        for chained in [false, true] {
            let mut targets: Vec<i32> = (0..200).map(content).collect();
            targets[budget + end.len() + 4] = 15;
            let mut backend =
                MockMtpBackend::positions(targets.clone(), Vec::new()).with_chained_cycles(chained);
            let tracker = || ReasoningTracker::new(true, Some(budget as i32), &end);
            let out = drive_turn_with_tracker(
                &mut backend,
                targets[0] as u32,
                200,
                15,
                5,
                None,
                tracker(),
            );
            let (expected, _) = plain(&targets, tracker(), 15, 200);
            assert_eq!(out.generated, expected, "chained={chained}");
            let ends = budget..budget + end.len();
            let cycles = backend
                .spans()
                .iter()
                .filter(|span| (span.start..span.start + span.emitted).any(|n| ends.contains(&n)))
                .count();
            assert!(
                cycles <= 1 + (end.len() - 1).div_ceil(6),
                "chained={chained}: {cycles} cycles"
            );
        }
    }

    #[test]
    fn end_tokens_are_not_counted_as_drafts() {
        let end: Vec<u32> = (16..28).chain([9]).collect();
        for chained in [false, true] {
            let targets: Vec<i32> = (0..200).map(content).collect();
            let mut backend =
                MockMtpBackend::positions(targets.clone(), Vec::new()).with_chained_cycles(chained);
            let tracker = || ReasoningTracker::new(true, Some(0), &end);
            let out = drive_turn_with_tracker(
                &mut backend,
                targets[0] as u32,
                end.len() as i32,
                15,
                3,
                None,
                tracker(),
            );
            assert_eq!(out.generated, end, "chained={chained}");
            assert!(
                count(&out.ledger, |c| matches!(c, Call::VerifyStep { .. })) > 0,
                "chained={chained}: cycles drafted the end"
            );
            assert_eq!(
                out.acceptance.map(|(_, _, cycles)| cycles),
                None,
                "chained={chained}: end tokens are not drafts"
            );
        }
    }

    #[test]
    fn end_cycles_do_not_feed_the_depth_policy() {
        let content_depths = |thinking: bool| {
            let targets: Vec<i32> = (0..200).map(content).collect();
            let mut backend = MockMtpBackend::positions(targets.clone(), Vec::new());
            let end: Vec<u32> = (16..28).chain([9]).collect();
            let tracker = if thinking {
                ReasoningTracker::new(true, Some(0), &end)
            } else {
                ReasoningTracker::new(false, None, &[])
            };
            let mut params = greedy_params();
            params.max_new_tokens = 60;
            params.mtp_depth = 3;
            params.mtp_adaptive_depth = true;
            let out =
                drive_turn_with_params(&mut backend, targets[0] as u32, params, 15, None, tracker);
            let after = if thinking { end.len() } else { 0 };
            assert_eq!(&out.generated[..after], &end[..after]);
            backend
                .spans()
                .iter()
                .filter(|span| span.start >= after)
                .map(|span| span.depth)
                .take(6)
                .collect::<Vec<_>>()
        };
        let plain = content_depths(false);
        assert_eq!(plain, vec![1, 1, 2, 2, 3, 3]);
        assert_eq!(content_depths(true), plain);
    }

    /// One cycle of `run_mtp_cycle` with a cut, over the canned mock.
    #[allow(clippy::too_many_arguments)]
    fn cut_cycle(
        params: &ChatParams,
        verify_fill: f32,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        depth: usize,
        cut: Option<&mlx_core::engine::penalties::ThinkingCut>,
        seed: u64,
    ) -> Result<(MtpCycleOutcome, Option<(f64, Vec<f64>, u32)>)> {
        cut_cycle_ev(
            params,
            verify_fill,
            draft_argmax,
            verify_argmax,
            depth,
            cut,
            seed,
            None,
        )
    }

    /// [`cut_cycle`] with the expected-value depth gate.
    #[allow(clippy::too_many_arguments)]
    fn cut_cycle_ev(
        params: &ChatParams,
        verify_fill: f32,
        draft_argmax: Vec<i32>,
        verify_argmax: Vec<i32>,
        depth: usize,
        cut: Option<&mlx_core::engine::penalties::ThinkingCut>,
        seed: u64,
        ev: Option<&mut ExpectedValueDepthPolicy>,
    ) -> Result<(MtpCycleOutcome, Option<(f64, Vec<f64>, u32)>)> {
        let _force = ForceSparseAcceptGuard::force(true);
        let mut step = MockMtpStepper::with_cycle(16, 4, draft_argmax, verify_argmax);
        if let Some(c) = step.cycle.as_mut() {
            c.neg_fill = verify_fill;
            c.draft_fill = -1.0e30;
        }
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(seed);
        let mut profiler = mlx_core::decode_profiler::DecodeProfiler::new("mtp_cut_test", "test");
        profiler.enable_for_test();
        let emb = step.embedding.clone();
        let zeros = || MxArray::from_float32(&[0.0f32; 4], &[1, 1, 4]).unwrap();
        let (outcome, _) = run_mtp_cycle(
            &mut step,
            zeros(),
            zeros(),
            0,
            &emb,
            &[1, 2, 3],
            params,
            &mut rng,
            &mut profiler,
            depth,
            ev,
            MtpCommitAnchor::IncludeAnchor,
            cut,
        )?;
        Ok((outcome, profiler.mtp_acceptance_summary()))
    }

    fn sparse_params() -> ChatParams {
        ChatParams {
            sampling_config: Some(SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(4),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            ..greedy_params()
        }
    }

    /// The cut of a tracker with `budget` and `end` after `thought` thinking
    /// tokens and `ended` end tokens.
    fn cut_after(
        budget: i32,
        end: &[u32],
        thought: usize,
        ended: usize,
    ) -> mlx_core::engine::penalties::ThinkingCut {
        let mut tracker = ReasoningTracker::new(true, Some(budget), end);
        for _ in 0..thought {
            tracker.observe_token(5);
        }
        for &token in &end[..ended] {
            tracker.observe_token(token);
        }
        tracker.thinking_cut().expect("a cut")
    }

    #[test]
    fn a_cut_row_accepts_a_drafted_end_and_rejects_the_rest() {
        let cut = cut_after(1, &[8, 9], 0, 0);
        assert_eq!(cut.row, 1);
        for (label, params, fill) in [
            ("greedy", greedy_params(), 0.0),
            ("sparse", sparse_params(), -1.0e30),
            ("dense", dense_params(), -1.0e30),
        ] {
            let (outcome, acceptance) = cut_cycle(
                &params,
                fill,
                vec![5, 8, 7],
                vec![5, 6, 7, 7],
                3,
                Some(&cut),
                7,
            )
            .unwrap_or_else(|e| panic!("{label}: {}", e.reason));
            assert_eq!(outcome.tokens, vec![5, 8, 9], "{label}");
            assert_eq!(outcome.effective_depth, 3, "{label}");
            let (mean, _, cycles) = acceptance.expect("a drafted cycle");
            assert_eq!((mean, cycles), (2.0, 1), "{label}");
        }
    }

    #[test]
    fn rows_beside_the_cut_keep_their_draws() {
        let row2 = cut_after(2, &[8, 9], 0, 0);
        let row3 = cut_after(3, &[8, 9], 0, 0);
        assert_eq!((row2.row, row3.row), (2, 3));
        for (label, params) in [("sparse", sparse_params()), ("dense", dense_params())] {
            let mut two_rows = 0;
            for seed in 0..16 {
                let run = |cut: Option<&mlx_core::engine::penalties::ThinkingCut>| {
                    cut_cycle(&params, 6.0, vec![5, 6, 7], vec![5, 6, 7, 7], 3, cut, seed)
                        .unwrap_or_else(|e| panic!("{label}: {}", e.reason))
                        .0
                        .tokens
                };
                let none = run(None);
                let at2 = run(Some(&row2));
                let at3 = run(Some(&row3));
                let n = none.len().min(2);
                assert_eq!(at2[..at2.len().min(2)], none[..n], "{label} seed={seed}");
                assert_eq!(at3[..at3.len().min(2)], none[..n], "{label} seed={seed}");
                two_rows += usize::from(none.len() >= 2);
            }
            assert!(two_rows > 0, "{label}: no seed reached row 1");
        }

        // Row 0 with the close left: it replaces the first proposal, and the
        // drafter's own rows 1-2 still accept against their own q.
        let close = cut_after(0, &[8, 9], 0, 1);
        assert_eq!((close.row, close.replaced(3)), (0, 1));
        for (label, params) in [("sparse", sparse_params()), ("dense", dense_params())] {
            let (outcome, acceptance) = cut_cycle(
                &params,
                -1.0e30,
                vec![1, 5, 6],
                vec![4, 5, 6, 7],
                3,
                Some(&close),
                3,
            )
            .unwrap_or_else(|e| panic!("{label}: {}", e.reason));
            assert_eq!(outcome.tokens, vec![9, 5, 6, 7], "{label}");
            let (mean, _, cycles) = acceptance.expect("two drafted rows");
            assert_eq!((mean, cycles), (2.0, 1), "{label}");
        }
    }

    /// The depth gate counts drafted positions only: two end tokens fill
    /// rows 0-1, the drafter's first token is position 0 (EWMA 0.99) and
    /// goes on to a second; that one's next position (EWMA 0.10) stops it.
    /// Counting the end tokens would judge the first draft at position 2 and
    /// stop after it. The policy then holds what the two drafts did.
    #[test]
    fn the_depth_gate_counts_drafted_positions_only() {
        let cut = cut_after(0, &[8, 9], 0, 0);
        assert_eq!((cut.row, cut.replaced(5)), (0, 2));
        let mut ev = ExpectedValueDepthPolicy::for_test(5, 1, [0.99, 0.99, 0.10, 0.10, 0.10], 0.30);
        let (outcome, acceptance) = cut_cycle_ev(
            &greedy_params(),
            0.0,
            vec![1, 1, 5, 6, 7],
            vec![8, 9, 5, 6, 7, 7],
            5,
            Some(&cut),
            7,
            Some(&mut ev),
        )
        .unwrap_or_else(|e| panic!("{}", e.reason));
        assert_eq!(outcome.effective_depth, 4, "{:?}", outcome.tokens);
        assert_eq!(outcome.tokens, vec![8, 9, 5, 6, 7]);
        let (mean, _, cycles) = acceptance.expect("a drafted cycle");
        assert_eq!((mean, cycles), (2.0, 1));
    }

    /// Count ledger entries matching a predicate.
    fn count(ledger: &[Call], pred: impl Fn(&Call) -> bool) -> usize {
        ledger.iter().filter(|c| pred(c)).count()
    }

    /// Catches: a reserver re-deriving `depth + 1` locally instead of reading
    /// the plan property, and the adaptive ladder being sized by the requested
    /// seed depth (the throughput policy's Explore state sweeps to
    /// `MAX_DEPTH` regardless of the seed).
    #[test]
    fn turn_lookahead_rows_reads_the_plan_property() {
        use mlx_core::engine::adaptive_depth::MAX_DEPTH;
        use mlx_core::engine::mtp_turn::turn_lookahead_rows;
        let plan = mlx_core::engine::plan::SpeculativePlan {
            kind: mlx_core::engine::plan::SpeculativeKind::NativeMtp,
            supported_input_media: mlx_core::engine::plan::MediaCapabilities::NONE,
            supported_context_media: mlx_core::engine::plan::MediaCapabilities::NONE,
            supports_paged_attention: true,
            supports_streaming: true,
        };

        let mut params = greedy_params();
        params.mtp_depth = 3;
        assert_eq!(turn_lookahead_rows(plan, &params), 4);

        params.mtp_adaptive_depth = true;
        params.mtp_depth = 1;
        assert_eq!(
            turn_lookahead_rows(plan, &params),
            MAX_DEPTH as usize + 1,
            "adaptive turns must cover the full explore ladder"
        );

        params.mtp_depth = MAX_DEPTH as usize + 2;
        assert_eq!(
            turn_lookahead_rows(plan, &params),
            MAX_DEPTH as usize + 3,
            "a requested depth above the ladder still bounds the margin"
        );
    }

    /// Catches: the engine dropping the plan→setup threading — every
    /// `begin_mtp_decode` must receive the plan-derived lookahead margin,
    /// not a default or a locally re-derived value.
    #[test]
    fn run_mtp_turn_threads_plan_lookahead_into_setup() {
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8, 9], vec![cycle; 4], false);
        let out = drive_turn(&mut backend, 3, 8, 15, 2);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            backend.lookahead_rows_seen.get(),
            3,
            "fixed depth-2 turn: the setup must carry lookahead_rows(2) = 3"
        );
    }

    /// Catches: the per-cycle lookahead reservation being skipped on cycle
    /// ≥ 2 (the turn-entry reservation in `begin_mtp_decode` only covers the
    /// first cycle's cursor), and the engine routing a later cycle's
    /// exhaustion to a turn error instead of the pre-cycle AR fallback.
    #[test]
    fn run_mtp_turn_reserves_lookahead_per_cycle_and_falls_back_to_ar() {
        // depth 2, full-accept cycles scripted for FOUR cycles — but the
        // reservation budget admits only the FIRST. Cycle 1 runs MTP and
        // commits [4, 5, bonus 6]; every later iteration's reservation
        // reports exhaustion, so the engine skips the cycle and Step A
        // AR-decodes one token per iteration until the length budget.
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let mut backend =
            MockMtpBackend::new(16, 4, vec![7, 8, 9, 10, 11, 12], vec![cycle; 4], false)
                .with_reserve_ok_budget(1);
        // Budget 8: seed(3) + StepA(7) + cycle1(4,5,6) = 5 tokens, then
        // AR-only StepA(8)=6, StepA(9)=7, StepA(10)=8 → length stop right
        // after the 4th Step A (before its iteration reaches the cycle).
        let out = drive_turn(&mut backend, 3, 8, 15, 2);

        assert_eq!(
            out.generated,
            vec![3, 7, 4, 5, 6, 8, 9, 10],
            "cycle 1 commits via MTP; cycles ≥ 2 fall back to Step-A AR decode"
        );
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::VerifyStep { .. })),
            1,
            "the exhausted reservation must gate every cycle after the first"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::ForwardWithHidden)),
            4,
            "one Step A per outer iteration: the MTP iteration + 3 AR fallbacks"
        );
        // The reservation runs before EVERY cycle attempt (iterations 0-2;
        // iteration 3's Step A trips the length cap before the pre-cycle
        // point), each asking for the plan-derived depth-2 margin — never
        // once per turn.
        assert_eq!(
            out.ledger
                .iter()
                .filter_map(|c| match c {
                    Call::ReserveCycleLookahead { rows } => Some(*rows),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            vec![3, 3, 3],
            "the lookahead reservation must run before every cycle with \
             lookahead_rows(2) = 3"
        );
        assert!(!out.desynced, "AR fallback is not a mid-cycle stop");
        assert_eq!(out.rollback_unemitted, 0);
    }

    #[test]
    fn run_mtp_turn_normal_full_length_run() {
        // depth 2, every cycle FULL-ACCEPT, no EOS — a genuine MULTI-cycle run
        // that walks to the LENGTH budget. Step A emits the prefill seed (3)
        // first; then each outer iteration's Step A forwards the prior accepted
        // token and emits a NEW non-EOS token, and the cycle emits its
        // depth+1 accepted-drafts+bonus. vocab 16; no token is the EOS id (15).
        //
        // Per-cycle full accept: verify_argmax == draft_argmax at positions
        // 0,1 and a bonus at position 2.
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        // Step A tokens for iterations: 7, 8, 9, ... (non-EOS). Plenty of
        // cycles scripted; the length cap stops the run.
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![7, 8, 9, 10, 11, 12],
            vec![cycle; 8],
            /* desynced */ false,
        );

        // Budget 8 drives TWO full outer iterations (the near-tail cap shrinks
        // the 2nd cycle's depth so the run lands EXACTLY on the budget — a
        // clean top-of-loop length exit, not a mid-cycle truncation):
        //   gen: [3]                  (initial seed emit)
        //   iter0 Step A -> 7         gen=[3,7]
        //   iter0 cycle(depth 2) full accept -> 4,5,bonus 6   gen=[3,7,4,5,6]
        //   iter1 Step A -> 8         gen=[3,7,4,5,6,8]
        //   iter1 cycle: remaining=2 -> near-tail cap depth 1 -> draft 4,
        //                verify [4,5] full accept -> 4,bonus 5  gen=[...,4,5]
        //   iter2 top: len 8 >= 8 -> length stop (clean, last_in_cache true).
        let out = drive_turn(&mut backend, 3, 8, 15, 2);

        assert_eq!(
            out.generated,
            vec![3, 7, 4, 5, 6, 8, 4, 5],
            "seed + 2 full outer iterations (Step A + full-accept cycle each)"
        );
        assert_eq!(
            out.profiled_generated_tokens,
            out.generated.len() as u64,
            "variable 3-token and 2-token MTP cycle commits must be counted once each"
        );
        assert_eq!(
            out.profiled_decode_tokens,
            out.generated.len().saturating_sub(1) as u64,
            "decode count excludes only the initial TTFT token"
        );
        assert_eq!(out.finish_reason, "length");
        // Clean length exit at the top of the loop (no mid-cycle truncation):
        // the boundary token was emitted by a completed cycle, no
        // rollback_unemitted, no desync.
        assert!(out.last_in_cache, "clean length exit keeps last_in_cache");
        assert!(!out.desynced, "no mid-cycle stop -> not desynced");
        assert_eq!(out.rollback_unemitted, 0);
        assert_eq!(backend.begin_calls.get(), 1, "exactly one begin_mtp_decode");

        // Ledger: TWO Step-A forwards + TWO cycles (begin_cycle / snapshot /
        // verify / commit / rollback each). The 2nd cycle is depth-1 (near-tail
        // cap), so DraftStep count is 2 (cycle0) + 1 (cycle1) = 3. The terminal
        // take_replay_error + into_desynced fire exactly once each.
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::ForwardWithHidden)),
            2,
            "two Step-A forwards (chained OFF -> Step A every outer iteration)"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::BeginCycle { .. })),
            2
        );
        assert_eq!(count(&out.ledger, |c| matches!(c, Call::DraftStep)), 3);
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::VerifyStep { .. })),
            2
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::CommitMtp { .. })),
            2
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::Rollback { .. })),
            2
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RollbackUnemitted { .. })),
            0,
            "clean length exit -> no rollback_unemitted"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::TakeReplayError)),
            1,
            "engine surfaces full-accept replay error once post-loop"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::IntoDesynced)),
            1,
            "engine consumes the stepper's desync out once"
        );
        // The MTP acceptance-gate hook only fires for DEPTH-1 turns (the
        // threshold's calibration domain). This run is depth 2 then a
        // near-tail depth-1 cap (mean 1.5), so it must NOT publish history.
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            0,
            "a mixed-depth turn must not publish gate history"
        );
        assert!(
            backend.recorded_counts.borrow().is_none(),
            "no acceptance sample recorded for a mixed-depth turn"
        );
    }

    #[test]
    fn run_mtp_turn_depth1_records_acceptance() {
        // depth 1, full accept (draft 4 + bonus 5), clean length exit:
        //   gen: [3] (seed) + N x (Step A + cycle)
        let cycle = CycleArgmax {
            draft_argmax: vec![4],
            verify_argmax: vec![4, 5],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8, 9, 10, 11], vec![cycle; 8], false);
        let out = drive_turn(&mut backend, 3, 13, 15, 1);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            1,
            "a depth-1 turn publishes its acceptance counts exactly once"
        );
        let recorded = *backend.recorded_counts.borrow();
        assert!(
            matches!(recorded, Some((a, t)) if t > 0 && a == t),
            "full-accept depth-1 turn records accepted == attempted counts, got {recorded:?}"
        );
    }

    #[test]
    fn run_mtp_turn_single_cycle_still_records_counts() {
        // A 1-cycle depth-1 turn records its raw (accepted, attempted)
        // counts — undersampling is NOT filtered at the recording layer;
        // the gate's confidence-aware decision (mtp_accept_gate_blocks)
        // is what prevents a single 0-of-1 fluke from wrongly gating.
        let cycle = CycleArgmax {
            draft_argmax: vec![4],
            verify_argmax: vec![4, 5],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8], vec![cycle; 2], false);
        let out = drive_turn(&mut backend, 3, 4, 15, 1);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            1,
            "a depth-1 turn always publishes its acceptance counts"
        );
        assert!(
            backend.recorded_counts.borrow().is_some(),
            "a 1-cycle depth-1 turn still records (1,1)"
        );
    }

    #[test]
    fn run_mtp_turn_requested_depth_gt_1_never_publishes() {
        // The gate is scoped to REQUESTED depth-1 turns: eligibility is
        // decided by `p.mtp_depth`, not the observed mean. A depth-2
        // request whose only cycle is near-tail-capped to depth 1 observes
        // a mean depth of EXACTLY 1.0 — the old mean-based check would have
        // published history for it, but the request is depth-2 and must not.
        let cycle = CycleArgmax {
            draft_argmax: vec![4],
            verify_argmax: vec![4, 5],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8], vec![cycle; 2], false);
        // Budget 4: seed (3), Step A (7), then remaining=2 near-tail-caps the
        // depth-2 request's cycle to depth 1 -> emits 4 + bonus 5, length stop.
        let out = drive_turn(&mut backend, 3, 4, 15, 2);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(out.generated, vec![3, 7, 4, 5]);
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            0,
            "a depth-2 request must never publish gate history, even when every \
             cycle is near-tail-capped to depth 1"
        );
        assert!(
            backend.recorded_counts.borrow().is_none(),
            "no acceptance sample recorded for a depth-2 request"
        );
    }

    #[test]
    fn run_mtp_turn_early_eos_stop() {
        // depth 2. The FIRST cycle's verify emits the EOS id (15) at accept
        // position 1, so the emit loop commits the accepted draft (4) then the
        // EOS (15) and STOPS with finish_reason "stop". last_in_cache is false:
        // the EOS is the cycle's boundary token (its K/V is only laid down by
        // the next cycle's Step A, which never runs).
        let cycle = CycleArgmax {
            // draft 0 -> 4 (accepted: verify_argmax[0]==4); draft 1 -> 5
            // (REJECTED: verify_argmax[1]==15 != 5) so the residual 15 (EOS)
            // is emitted and the accept loop stops. Emitted cycle tokens:
            // [4, 15].
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 15, 6],
        };
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![7, 8, 9],
            vec![cycle; 4],
            /* desynced */ false,
        );

        // gen: [3] (seed), iter0 Step A -> 7 (=[3,7]), cycle emits 4 then 15:
        //   push 4 (=[3,7,4]); push 15 -> EOS -> stop mid-cycle? No: the cycle
        //   emitted ALL its tokens [4,15] (cycle_emitted == 2 == len), so this
        //   is a stop on the LAST cycle token -> last_in_cache = (2 < 2) = false,
        //   no rollback_unemitted (unemitted == 0).
        let out = drive_turn(&mut backend, 3, 64, 15, 2);

        assert_eq!(
            out.generated,
            vec![3, 7, 4, 15],
            "seed + Step-A(7) + cycle(accept 4, residual EOS 15)"
        );
        assert_eq!(out.profiled_generated_tokens, out.generated.len() as u64);
        assert_eq!(
            out.profiled_decode_tokens,
            out.generated.len().saturating_sub(1) as u64,
            "the terminal EOS token is committed output and must be counted"
        );
        assert_eq!(out.finish_reason, "stop");
        assert!(
            !out.last_in_cache,
            "EOS is the cycle's unforwarded boundary token -> not in cache"
        );
        assert!(!out.desynced, "stop on the LAST cycle token -> no desync");
        assert_eq!(out.rollback_unemitted, 0);
        // The EOS landed as the cycle's final emitted token, so the emit loop
        // ran to completion (no unemitted remainder).
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RollbackUnemitted { .. })),
            0,
            "EOS on the last cycle token -> emit loop completed, no rollback_unemitted"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::VerifyStep { .. })),
            1,
            "stopped during the first cycle"
        );
        assert_eq!(count(&out.ledger, |c| matches!(c, Call::IntoDesynced)), 1);
    }

    #[test]
    fn run_mtp_turn_mid_cycle_stop_rolls_back_unemitted() {
        // A TRUE mid-cycle stop: the cycle FULLY accepts depth-3 drafts but an
        // EOS lands as the 2nd ACCEPTED draft (not the last token), so the emit
        // loop breaks BEFORE the cycle's remaining tokens — leaving an
        // unemitted remainder the engine rolls back via rollback_unemitted, and
        // the flat stepper reports desynced.
        //
        // (A length-budget mid-cycle stop is impossible by construction: the
        // near-tail depth cap shrinks the cycle so it emits exactly the
        // remaining budget, never overshooting. EOS / repetition / cancel are
        // the only mid-cycle stop sources — here EOS as an accepted draft.)
        //
        // drafts [4, 15(EOS), 6]; verify_argmax [4, 15, 6, 7] → all 3 accepted
        // (4==4, 15==15, 6==6) + bonus 7, so outcome.tokens = [4, 15, 6, 7].
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 15, 6],
            verify_argmax: vec![4, 15, 6, 7],
        };
        // desynced = true: the flat/MoE stepper sets its desync flag when
        // rollback_unemitted fires with unemitted > 0.
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![9, 10, 11],
            vec![cycle; 4],
            /* desynced */ true,
        );

        // gen: [3] (seed), iter0 Step A -> 9 (=[3,9]). A generous budget (64)
        // keeps the near-tail cap from shrinking depth, so the full depth-3
        // cycle runs: outcome.tokens = [4, 15, 6, 7]. Emit loop:
        //   push 4  -> gen=[3,9,4]
        //   push 15 -> EOS -> "stop", cycle_emitted = 2 < tokens.len 4 ->
        //              last_in_cache = true; hit_stop; break.
        //   unemitted = 4 - 2 = 2 -> rollback_unemitted(2).
        let out = drive_turn(&mut backend, 3, 64, 15, 3);

        assert_eq!(
            out.generated,
            vec![3, 9, 4, 15],
            "seed + Step-A(9) + 2 of the cycle's 4 tokens before the mid-cycle EOS"
        );
        assert_eq!(out.profiled_generated_tokens, out.generated.len() as u64);
        assert_eq!(
            out.profiled_decode_tokens,
            out.generated.len().saturating_sub(1) as u64,
            "accepted-but-unemitted cycle tail must not be counted"
        );
        assert_eq!(out.finish_reason, "stop");
        // The EOS (15) is an emitted-but-not-last cycle token whose K/V verify
        // wrote, and the boundary (bonus 7) was never emitted — so the last
        // EMITTED token IS in cache: cycle_emitted (2) < tokens.len (4).
        assert!(
            out.last_in_cache,
            "mid-cycle stop before the boundary keeps the last emitted token in cache"
        );
        assert!(
            out.desynced,
            "mid-cycle stop with unemitted>0 leaves the flat caches desynced"
        );
        assert_eq!(
            out.rollback_unemitted, 2,
            "engine outcome must independently report the rolled-back cycle tail"
        );
        // rollback_unemitted fired exactly once with the 2-token remainder
        // ([6, 7], the accepted-but-unemitted cycle tail).
        assert_eq!(
            out.ledger
                .iter()
                .filter_map(|c| match c {
                    Call::RollbackUnemitted { unemitted } => Some(*unemitted),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            vec![2],
            "rollback_unemitted(2) — the 2 accepted-but-unemitted cycle tokens"
        );
        assert_eq!(count(&out.ledger, |c| matches!(c, Call::IntoDesynced)), 1);
    }

    #[test]
    fn run_mtp_turn_mid_cycle_stop_rewinds_paged_state() {
        // PAGED twin of `run_mtp_turn_mid_cycle_stop_rolls_back_unemitted`:
        // same mid-cycle EOS script, but the stepper models the paged
        // target-state frontier (`state_pos`) with the paged rewind semantics
        // and reports `desynced == false` (the paged contract — no heal
        // latch, the state itself is rewound).
        //
        // Frontier accounting for this script (positions count consumed
        // generated tokens): Step A(seed 3) -> 1; snapshot -> base 1;
        // verify(depth 3: anchor 9 + drafts 4,15,6) -> 5; full-accept
        // rollback -> snap+3+1 = 5; emit 4 then EOS 15 stops the emit loop
        // with 2 of outcome.tokens=[4,15,6,7] emitted -> unemitted 2 ->
        // rollback_unemitted(2) -> 3 = generated.len() - 1, the
        // drop-last-of-emitted frontier the saved history is truncated to.
        //
        // Catches: dropping the paged rewind (frontier stays 5 ≠ 3) and the
        // u-vs-u−1 off-by-one (frontier 4 ≠ 3) — plus the engine passing
        // anything other than exactly `outcome.tokens.len() - cycle_emitted`.
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 15, 6],
            verify_argmax: vec![4, 15, 6, 7],
        };
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![9, 10, 11],
            vec![cycle; 4],
            /* desynced */ false,
        );
        let out = drive_turn(&mut backend, 3, 64, 15, 3);

        assert_eq!(out.generated, vec![3, 9, 4, 15]);
        assert_eq!(out.finish_reason, "stop");
        assert!(
            !out.desynced,
            "paged mid-cycle stop must NOT report desynced — the state is rewound instead"
        );
        assert_eq!(
            out.rollback_unemitted, 2,
            "engine outcome must report the rolled-back cycle tail"
        );
        assert_eq!(
            out.ledger
                .iter()
                .filter_map(|c| match c {
                    Call::RollbackUnemitted { unemitted } => Some(*unemitted),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            vec![2],
            "the engine must pass exactly outcome.tokens.len() - cycle_emitted, once"
        );
        assert_eq!(
            backend.state_pos.get(),
            (out.generated.len() - 1) as i64,
            "after rollback_unemitted every paged target-state kind must sit at \
             the drop-last-of-emitted frontier"
        );
    }

    /// The I4 frontier tripwire behind the paged mid-cycle rewind: a stepper
    /// whose `rollback_unemitted` rewinds only its attention side (stale
    /// `recurrent_tokens`) must trip the engine's post-`rollback_unemitted`
    /// debug assert. Catches: removing that assert — this test then FAILS
    /// (no panic) instead of passing.
    #[test]
    #[should_panic(expected = "recurrent state at a different frontier")]
    fn run_mtp_turn_mid_cycle_stop_stale_recurrent_trips_frontier_assert() {
        // Same mid-cycle EOS script as
        // `run_mtp_turn_mid_cycle_stop_rewinds_paged_state`: full-accept
        // depth-3 cycle, EOS lands as the 2nd emitted token, unemitted = 2.
        // The forgetful stepper drops attn by 2 but leaves recurrent at the
        // rollback frontier — the assert right after `rollback_unemitted`
        // must see the disagreement. (The cycle-rollback assert stays quiet:
        // this stepper's `rollback` is symmetric.)
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 15, 6],
            verify_argmax: vec![4, 15, 6, 7],
        };
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![9, 10, 11],
            vec![cycle; 4],
            /* desynced */ false,
        )
        .with_forgotten_recurrent_on_rollback_unemitted();
        let _ = drive_turn(&mut backend, 3, 64, 15, 3);
    }

    /// The same tripwire at the cycle-rollback point: a stepper whose
    /// `rollback` replays only its attention side must trip the engine's
    /// post-rollback frontier assert on a PARTIAL accept (a full accept
    /// leaves both counts at the verify end, where a stale recurrent count
    /// is indistinguishable). Catches: removing the `run_mtp_cycle` assert —
    /// this test then FAILS (no panic) instead of passing.
    #[test]
    #[should_panic(expected = "recurrent state at a different frontier")]
    fn run_mtp_cycle_partial_accept_stale_recurrent_trips_frontier_assert() {
        // drafts [4, 5, 6]; verify [4, 9, ..] → d0 accepted, d1 rejected →
        // rollback(accepted=1, depth=3) lands attn at snapshot+2 while the
        // forgetful recurrent side stays at the verify end (snapshot+4).
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5, 6],
            verify_argmax: vec![4, 9, 9, 9],
        };
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![9, 10, 11],
            vec![cycle; 4],
            /* desynced */ false,
        )
        .with_forgotten_recurrent_on_rollback();
        let _ = drive_turn(&mut backend, 3, 64, 15, 3);
    }

    #[test]
    fn run_mtp_turn_replay_error_prevents_completed_profile() {
        let mut backend =
            MockMtpBackend::new(16, 4, Vec::new(), Vec::new(), /* desynced */ false)
                .with_replay_error("scripted replay failure");
        let mut params = greedy_params();
        // Emit only the prefill seed, then take the stashed replay error at the
        // post-loop boundary. This isolates report/error ordering from MTP-cycle
        // acceptance behavior.
        params.max_new_tokens = 1;
        params.mtp_depth = 2;

        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut profiler =
            mlx_core::decode_profiler::DecodeProfiler::new("mtp_turn_replay_error_test", "test");
        profiler.enable_for_test();
        let mut generated = Vec::new();
        let mut token_history = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant = None;
        let mut rng = rand::rng();
        let y = MxArray::from_int32(&[3], &[1]).expect("seed construction");
        let generation_stream = Stream::generation();

        let result = run_mtp_turn(
            &mut backend,
            &mut rng,
            MtpTurnArgs {
                y,
                depth: params.mtp_depth,
                params: &params,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens: params.max_new_tokens,
                eos_id: 15,
                generated_tokens: &mut generated,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                prompt_hidden: None,
                prompt_hidden_ids: None,
                cancel_flag: None,
            },
            None,
        );

        let err = match result {
            Err(e) => e,
            Ok(_) => panic!("stashed replay failure must abort the turn"),
        };
        assert_eq!(err.reason, "scripted replay failure");
        assert_eq!(generated, vec![3], "the committed seed remains observable");
        assert_eq!(token_history, generated, "histories remain in lockstep");
        assert_eq!(
            profiler.report_count_for_test(),
            0,
            "a failed replay must not publish a completed decode profile"
        );
        let ledger = backend.ledger_snapshot();
        assert_eq!(count(&ledger, |c| matches!(c, Call::TakeReplayError)), 1);
        assert_eq!(
            count(&ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            0,
            "a replayed/aborted turn must not publish an acceptance sample"
        );
        assert_eq!(
            count(&ledger, |c| matches!(c, Call::IntoDesynced)),
            0,
            "the error returns before consuming the successful outcome"
        );
    }

    #[test]
    fn run_mtp_turn_full_accept_rollback_error_aborts_immediately() {
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![7, 8, 9],
            vec![cycle; 4],
            /* desynced */ false,
        )
        .with_rollback_error("full-accept rollback failure");
        let mut params = greedy_params();
        params.max_new_tokens = 12;
        params.mtp_depth = 2;

        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut profiler =
            mlx_core::decode_profiler::DecodeProfiler::new("mtp_turn_full_accept_err", "test");
        profiler.enable_for_test();
        let mut generated = Vec::new();
        let mut token_history = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant = None;
        let mut rng = rand::rng();
        let y = MxArray::from_int32(&[3], &[1]).expect("seed construction");
        let generation_stream = Stream::generation();

        let result = run_mtp_turn(
            &mut backend,
            &mut rng,
            MtpTurnArgs {
                y,
                depth: params.mtp_depth,
                params: &params,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens: params.max_new_tokens,
                eos_id: 15,
                generated_tokens: &mut generated,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                prompt_hidden: None,
                prompt_hidden_ids: None,
                cancel_flag: None,
            },
            None,
        );

        let err = match result {
            Err(e) => e,
            Ok(_) => panic!("full-accept rollback failure must abort the cycle immediately"),
        };
        assert_eq!(err.reason, "full-accept rollback failure");
        // Seed (3) + Step A (7) were emitted before cycle 1; none of cycle 1's
        // tokens ([4, 5, 6]) may be emitted after rollback fails.
        assert_eq!(generated, vec![3, 7]);
        let ledger = backend.ledger_snapshot();
        assert_eq!(
            count(&ledger, |c| matches!(c, Call::VerifyStep { .. })),
            1,
            "must abort after the failing cycle without running another cycle"
        );
        assert_eq!(
            count(&ledger, |c| matches!(c, Call::TakeReplayError)),
            0,
            "must NOT invoke take_replay_error mid-cycle (preserves sibling CUDA/GDN backends)"
        );
    }

    #[test]
    fn run_mtp_turn_sync_preset_cancel_stops_before_any_forward() {
        // H2: a NON-streaming turn (streaming ctx None) whose cancel flag is
        // already set when the loop starts — the ungated loop-top poll must
        // exit "cancelled" after the seed, before ANY Step-A forward or
        // speculative cycle. Catches the mutation that re-gates the loop-top
        // poll on `streaming.is_some()` (the pre-fix behavior): under it this
        // turn walks the FULL 13-token budget and finishes "length".
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8, 9], vec![cycle; 8], false);
        let cancel = Arc::new(AtomicBool::new(true));
        let out = drive_turn_with_cancel(&mut backend, 3, 13, 15, 2, Some(cancel.as_ref()));

        assert_eq!(out.finish_reason, "cancelled");
        assert_eq!(out.generated, vec![3], "only the prefill seed commits");
        assert!(
            !out.last_in_cache,
            "the unforwarded seed is not in the physical cache"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::ForwardWithHidden)),
            0,
            "a pre-set cancel stops the turn before any Step-A forward"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::BeginCycle { .. })),
            0,
            "no speculative cycle runs after a pre-set cancel"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            0,
            "a cancelled turn must not publish acceptance-gate history"
        );
    }

    #[test]
    fn run_mtp_turn_sync_cancel_during_step_a_forward() {
        // H2: the disconnect lands DURING the first Step-A forward (the mock
        // flips the shared flag inside `forward_with_hidden`). The ungated
        // Step-A poll — same snapshot point as the streaming twin's: after
        // the token push, before the EOS check — must exit "cancelled" on
        // that very step, before the speculative cycle. Catches the mutation
        // that re-gates the Step-A poll on the streaming ctx: under it the
        // loop-top poll only fires on the NEXT iteration, AFTER a full
        // speculative cycle ran and emitted (BeginCycle > 0, generated > 2).
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8, 9], vec![cycle; 8], false)
            .with_cancel_flip_on_forward(Arc::clone(&cancel));
        let out = drive_turn_with_cancel(&mut backend, 3, 13, 15, 2, Some(cancel.as_ref()));

        assert_eq!(out.finish_reason, "cancelled");
        assert_eq!(
            out.generated,
            vec![3, 7],
            "seed + the Step-A token whose forward observed the disconnect"
        );
        assert!(
            !out.last_in_cache,
            "the just-committed Step-A token is forwarded only by the next iteration"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::ForwardWithHidden)),
            1,
            "exactly the forward that observed the disconnect"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::BeginCycle { .. })),
            0,
            "the Step-A poll breaks before the speculative cycle"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RollbackUnemitted { .. })),
            0,
            "no cycle ran, so there is no unemitted tail to roll back"
        );
    }

    #[test]
    fn run_mtp_turn_sync_cancel_mid_cycle_rolls_back_unemitted() {
        // H2: the disconnect lands BETWEEN the cycle's verify/commit and the
        // emit loop (the mock flips the flag inside `commit_mtp`). The
        // ungated emit-loop poll — same snapshot point as the streaming
        // twin's: after the push/observe of each accepted token, before its
        // EOS check — must stop at the FIRST emitted cycle token with the
        // mid-cycle boundary semantics: the emitted token's K/V was written
        // by verify (`last_in_cache`), and the 2-token accepted tail is
        // rolled back + latches the desync out. Catches the mutation that
        // re-gates the emit-loop poll on the streaming ctx: under it the
        // whole cycle emits and the turn keeps running (reason "length",
        // no RollbackUnemitted).
        let cycle = CycleArgmax {
            draft_argmax: vec![4, 5],
            verify_argmax: vec![4, 5, 6],
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let mut backend = MockMtpBackend::new(
            16,
            4,
            vec![7, 8, 9],
            vec![cycle; 8],
            /* desynced (canned flat mid-cycle latch) */ true,
        )
        .with_cancel_flip_on_commit(Arc::clone(&cancel));
        let out = drive_turn_with_cancel(&mut backend, 3, 20, 15, 2, Some(cancel.as_ref()));

        assert_eq!(out.finish_reason, "cancelled");
        assert_eq!(
            out.generated,
            vec![3, 7, 4],
            "seed + Step-A token + exactly ONE emitted cycle token"
        );
        assert!(
            out.last_in_cache,
            "verify wrote the emitted (non-boundary) cycle token's K/V"
        );
        assert_eq!(
            out.rollback_unemitted, 2,
            "the accepted-but-unemitted cycle tail ([5, 6]) is rolled back"
        );
        assert!(
            out.desynced,
            "a mid-cycle sync cancel surfaces the stepper's desync latch"
        );
        assert_eq!(
            out.ledger
                .iter()
                .filter_map(|c| match c {
                    Call::RollbackUnemitted { unemitted } => Some(*unemitted),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            vec![2],
            "rollback_unemitted(2) fires exactly once"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::RecordTurnMtpAcceptance)),
            0,
            "a cancelled turn must not publish acceptance-gate history"
        );
    }

    #[test]
    fn mtp_first_draft_counts_from_profiler() {
        use mlx_core::decode_profiler::DecodeProfiler;
        // 10 depth-1 cycles, first draft accepted 7 times => (7, 10).
        let mut profiler = DecodeProfiler::new("test", "test");
        for i in 0..10 {
            profiler.record_mtp_cycle(1, if i < 7 { 1 } else { 0 });
        }
        let (accepted, attempted) = profiler.mtp_first_draft_counts().expect("cycles recorded");
        assert_eq!((accepted, attempted), (7, 10));
    }

    #[test]
    fn mtp_first_draft_counts_is_none_when_no_cycle_ran() {
        use mlx_core::decode_profiler::DecodeProfiler;
        // A plain-AR turn records no speculative cycle -> no counts are
        // published (the family keeps its prior gate state).
        let profiler = DecodeProfiler::new("test", "test");
        assert!(profiler.mtp_first_draft_counts().is_none());
    }

    #[test]
    fn mtp_first_draft_counts_count_only_slot_zero() {
        use mlx_core::decode_profiler::DecodeProfiler;
        // Depth-3 cycles: the counts must reflect ONLY draft slot 0
        // (leading-acceptance model: cycle k accepts positions 0..k).
        let mut profiler = DecodeProfiler::new("test", "test");
        profiler.record_mtp_cycle(3, 2); // position 0 accepted
        profiler.record_mtp_cycle(3, 1); // position 0 accepted
        profiler.record_mtp_cycle(3, 0); // position 0 rejected
        let (accepted, attempted) = profiler.mtp_first_draft_counts().expect("cycles recorded");
        assert_eq!((accepted, attempted), (2, 3));
    }

    /// R2 — `begin_cycle` must never fire on a cycle that then SKIPS. It trims the
    /// drafter cache and `KVCache::trim` cannot grow back, so a cycle that anchors
    /// and then hits the near-tail `cycle_depth < 1` `continue` strands the drafter
    /// one slot low and the NEXT cycle's draft overwrites the last COMMITTED pair.
    ///
    /// The invariant: `BeginCycle` count == `VerifyStep` count. Family-independent —
    /// qwen3_5 and qwen3_5_moe share this loop.
    ///
    /// MUTATION: moving `step.begin_cycle(...)` back above the near-tail guard.
    #[test]
    fn near_tail_skipped_cycle_does_not_anchor_the_drafter() {
        let cycle = CycleArgmax {
            // depth 1, full accept: draft 4 matches verify slot 0, bonus 5.
            draft_argmax: vec![4],
            verify_argmax: vec![4, 5],
        };
        let mut backend = MockMtpBackend::new(16, 4, vec![7, 8, 9], vec![cycle; 4], false);
        let out = drive_turn(&mut backend, 3, 6, 15, 1);

        assert_eq!(
            out.generated,
            vec![3, 7, 4, 5, 8, 9],
            "seed + Step A + one full-accept cycle + Step A (skipped cycle) + Step A"
        );
        assert_eq!(out.finish_reason, "length");
        let begin_cycles = count(&out.ledger, |c| matches!(c, Call::BeginCycle { .. }));
        let verifies = count(&out.ledger, |c| matches!(c, Call::VerifyStep { .. }));
        assert_eq!(
            verifies, 1,
            "the fixture must exercise exactly one REAL speculative cycle"
        );
        assert_eq!(
            count(&out.ledger, |c| matches!(c, Call::ForwardWithHidden)),
            3,
            "three outer iterations must run, so the near-tail skip is reached"
        );
        assert_eq!(
            begin_cycles, verifies,
            "begin_cycle must fire once per cycle that actually drafts; a \
             near-tail-skipped cycle that anchors strands the drafter cursor \
             one slot low (trim cannot grow back)"
        );
    }
}
