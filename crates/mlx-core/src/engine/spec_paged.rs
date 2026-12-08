//! Family-neutral contract for paged speculative KV bookkeeping.
//!
//! One speculative verify cycle touches the paged cache in exactly four
//! moves — reserve the lookahead region, write the verify rows, commit the
//! accepted prefix, settle durable state — and [`SpecPagedCache`] names them
//! once, so every paged speculative core (dense/MoE native MTP, gemma4
//! DSpark) lands on the same call order instead of re-deriving it against
//! raw adapter/coordinator surfaces. Scheduled Gemma DSpark and opt-in Muse
//! DFlash also use this facade through `ScheduledDraftVerify`. Flat Muse
//! DFlash and the gemma4 assistant retain their `Gemma4LayerCache`
//! snapshot/commit path; qwen3.8 DFlash2 is flat-only and off-facade as well.
//!
//! The middle two moves are one TRANSACTION: opening a cycle reads the
//! pre-cycle frontier OFF THE CACHE and hands back a [`VerifyTicket`]
//! carrying it alongside the row width, and only that ticket can close the
//! cycle. The commit is therefore handed exactly one caller-derived number,
//! the accepted row count, and derives the rollback itself — instead of a
//! second count that can disagree with the first and turn a partial accept
//! into a truncation of committed history. The ticket's mint is
//! module-private to keep it that way: the two openers are the only way in.
//!
//! # Not ported: vLLM's per-group metadata capture
//!
//! vLLM snapshots per-kv-cache-group attention metadata and swaps drafter
//! block tables around its verify pass because its verify runs outside the
//! module that owns the group routing. That capture is unnecessary here **by construction**:
//! our verify forward runs inside the family's grouped layer loop
//! (`gemma4::run_paged_prefill_layer_loop`, `muse_glimmer::run_paged_layer_loop`,
//! the qwen3_5 paged verify cores), which routes each layer's cache group
//! through the coordinator internally — no out-of-band per-group view ever
//! exists that could go stale or need capturing.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::engine::backend::{PagedBackend, TurnOutput};
use crate::engine::paged_turn::{FinishPagedTurnArgs, finish_paged_turn};

use crate::engine::backend::SpecFrontier;

/// Paged speculative turns that ended without running the family epilogue.
static ABANDONED_SPEC_TURN_EPILOGUES: AtomicU64 = AtomicU64::new(0);

/// Observation hook for [`ABANDONED_SPEC_TURN_EPILOGUES`] — the counter a
/// forked epilogue bumps, so L-EPILOGUE has a reader that does not depend on
/// `debug_assertions`.
#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
pub fn abandoned_spec_turn_epilogues() -> u64 {
    ABANDONED_SPEC_TURN_EPILOGUES.load(Ordering::Relaxed)
}

/// The obligation to run the family turn epilogue, as a value (L-EPILOGUE).
///
/// Minted once at a paged speculative dispatch and moved into the driver.
/// The only successful discharge is [`Self::finish`], whose body IS
/// `engine::paged_turn::finish_paged_turn`; [`Self::abort`] is the error
/// exit, where no epilogue may run because nothing may be published. A
/// driver that writes its own reconcile/finalize/save leaves the token to
/// [`Drop`], which counts the abandonment and trips a debug assertion. Not
/// `Clone`: one turn, one epilogue.
///
/// # Scope: this observes the drivers that TAKE a token
///
/// `finish_paged_turn` is `pub` and is reached directly by
/// `engine::paged_turn::run_paged_turn` and by the continuous-batching
/// scheduler's per-row epilogue, so holding a token is opt-in rather than a
/// type-system seal: a driver that mints none still compiles and stays
/// green. `engine::dspark_turn::run_paged_dspark_turn` is the one driver
/// that opts in; qwen3.5-MoE paged MTP reaches the same epilogue through
/// `run_paged_turn`, which satisfies the law but is not observed here.
///
/// One fork is live and unobserved: qwen3.5 DENSE paged MTP runs its own
/// `paged_turn_sync_core` / `paged_turn_stream_core`
/// (`models::qwen3_5::model`), which never calls `finish_paged_turn` at all
/// — it finalizes, saves the history and checkpoints GDN inline. Sealing the
/// epilogue behind this token would not catch that, because there is no call
/// to seal; closing it means routing the dense cores onto the generic paged
/// driver, which is a change to those cores, not to this type.
#[must_use = "a paged speculative turn must exit through SpecTurnEpilogue::{finish, abort}"]
#[derive(Debug)]
pub struct SpecTurnEpilogue {
    seq_id: u32,
    discharged: bool,
}

impl SpecTurnEpilogue {
    pub fn begin(seq_id: u32) -> Self {
        Self {
            seq_id,
            discharged: false,
        }
    }

    /// Reconcile -> finalize -> save, for a turn that completed.
    pub(crate) fn finish<B: PagedBackend>(
        mut self,
        backend: &mut B,
        args: FinishPagedTurnArgs<'_>,
    ) -> napi::Result<TurnOutput> {
        self.discharged = true;
        finish_paged_turn(backend, args)
    }

    /// A stop that ended the turn after its lane was vacated: nothing is
    /// published, the result is emitted on what it generated.
    pub(crate) fn vacated<B: PagedBackend>(
        mut self,
        backend: &mut B,
        args: FinishPagedTurnArgs<'_>,
    ) -> napi::Result<TurnOutput> {
        self.discharged = true;
        backend.abort_paged_turn();
        crate::engine::paged_turn::emit_paged_turn_result(backend, args)
    }

    /// Error exit: release the live request instead of publishing anything.
    pub fn abort<B: PagedBackend>(mut self, backend: &mut B) {
        self.discharged = true;
        backend.abort_paged_turn();
    }
}

impl Drop for SpecTurnEpilogue {
    fn drop(&mut self) {
        // Firing while the thread already unwinds would abort the process
        // and bury the original panic.
        if self.discharged || std::thread::panicking() {
            return;
        }
        ABANDONED_SPEC_TURN_EPILOGUES.fetch_add(1, Ordering::Relaxed);
        let seq_id = self.seq_id;
        tracing::error!(
            target: "mlx_core::engine::spec_paged",
            seq_id,
            "a paged speculative turn exited without the family epilogue"
        );
        debug_assert!(
            false,
            "sequence {seq_id} forked its own paged speculative turn epilogue"
        );
    }
}

/// An OPEN speculative verify cycle for one sequence.
///
/// Minted by the two cycle openers and consumed by
/// [`SpecPagedCache::commit_cycle`], which is the only way to close a cycle.
/// It carries the two facts the commit would otherwise have to trust a
/// caller for — which sequence the cycle belongs to, and how far the cursor
/// sat before the write, read off the cache at the open — so the commit
/// needs exactly ONE caller-supplied number (the accepted row count) and
/// derives the rollback itself.
///
/// Not `Clone`/`Copy`: one cycle, one close.
#[must_use = "an open verify cycle must be closed by SpecPagedCache::commit_cycle"]
#[derive(Debug)]
pub struct VerifyTicket {
    seq_id: u32,
    pre_attn_tokens: u64,
    rows: usize,
    /// Set by [`SpecPagedCache::commit_cycle`], the ticket's only consumer.
    /// A ticket dropped with this clear is a cycle abandoned between the
    /// open and the commit — see the [`Drop`] impl.
    closed: bool,
}

impl VerifyTicket {
    /// The one mint, deliberately module-private.
    ///
    /// It takes the pre-cycle frontier as an argument, and both openers
    /// ([`SpecPagedCache::record_verify`] and
    /// [`SpecPagedCache::open_core_write_cycle`]) read that frontier off the
    /// cache before calling it. Widening this to `pub` would let a
    /// driver supply a REMEMBERED basis instead, and a basis whose staleness
    /// the row width absorbs passes every check the commit can make — the
    /// commit only ever sees their sum. The test named for this constructor
    /// (`a_forged_basis_is_why_the_mint_is_module_private`) runs that shape
    /// and shows the rollback reaching into committed history.
    fn open(seq_id: u32, pre_attn_tokens: u64, rows: usize) -> Self {
        Self {
            seq_id,
            pre_attn_tokens,
            rows,
            closed: false,
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn open_for_test(seq_id: u32, pre_attn_tokens: u64, rows: usize) -> Self {
        Self::open(seq_id, pre_attn_tokens, rows)
    }

    pub fn seq_id(&self) -> u32 {
        self.seq_id
    }

    /// The attention frontier the cycle opened at — where a reject-all
    /// commit returns the cursor to.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn pre_attn_tokens(&self) -> u64 {
        self.pre_attn_tokens
    }

    /// Rows the verify write added. The commit's `keep` may not exceed it.
    pub fn rows(&self) -> usize {
        self.rows
    }
}

/// Diagnostic for a cycle abandoned between its open and its commit — the
/// shape an early `?` in a driver takes, which the `#[must_use]` above
/// cannot see because the ticket was bound to a variable. The cache is left
/// with the verify rows recorded past the committed frontier and no handle
/// to retract them, so this is a driver bug rather than a recoverable state.
impl Drop for VerifyTicket {
    fn drop(&mut self) {
        // Firing while the thread already unwinds would abort the process
        // and bury the original panic.
        if self.closed || std::thread::panicking() {
            return;
        }
        let (seq_id, pre_attn_tokens, rows) = (self.seq_id, self.pre_attn_tokens, self.rows);
        tracing::error!(
            target: "mlx_core::engine::spec_paged",
            seq_id,
            pre_attn_tokens,
            rows,
            "a speculative verify cycle was abandoned without a commit — the write \
             cursor is left ahead of the committed frontier"
        );
        debug_assert!(
            false,
            "the verify cycle for sequence {seq_id} ({rows} rows opened at \
             {pre_attn_tokens} attention tokens) was dropped without commit_cycle"
        );
    }
}

/// Facade over the paged-KV bookkeeping one speculative verify cycle needs.
///
/// Implemented by the per-family paged cache owners (the qwen3_5 dense/MoE
/// adapter-backed steppers, `Gemma4KVCacheCoordinator` for gemma4 and muse).
/// The engine-side speculative loops (`run_mtp_turn`, `run_dspark_turn`)
/// stay on their existing stepper traits; this contract is what those
/// steppers' paged modes are written against, so the ordering laws below
/// hold for every family by conformance rather than by convention.
///
/// Implementations supply the four primitives ([`Self::reserve_lookahead`],
/// [`Self::record_rows`], [`Self::rollback_rows`], [`Self::settle_committed`])
/// plus [`Self::frontier`] and the [`Self::settle_captures_durable_state`]
/// declaration. The cycle transaction ([`Self::record_verify`],
/// [`Self::open_core_write_cycle`], [`Self::commit_cycle`]) is PROVIDED and
/// must not be re-derived per family — that is what keeps the commit
/// arithmetic single-sourced. A wrapper that enforces call order overrides
/// the transaction methods; it must override BOTH cycle openers and the
/// commit, or an out-of-band cycle escapes its bookkeeping. Those two
/// openers are exhaustive only because [`VerifyTicket`]'s mint is
/// module-private — a driver that could mint its own ticket would open
/// cycles a wrapper never sees, and its conformance gate would stay green
/// while enforcing nothing.
///
/// # L-SETTLE (I9) — settle at the committed frontier, never the cursor
///
/// Between a sequence's cycle open ([`Self::record_verify`] or
/// [`Self::open_core_write_cycle`]) and its [`Self::commit_cycle`], the
/// write cursor sits up to the whole lookahead ahead of the committed
/// frontier. In that gap the following is FORBIDDEN for that sequence,
/// because it is IRREVERSIBLE — it publishes or destroys state a rollback
/// can still retract:
///
/// - cold / durable checkpoint capture,
/// - sidecar capture,
/// - prefix-block registration,
/// - freeing any block at or above the committed cutoff.
///
/// The following IS PERMITTED in the gap, and real drivers depend on it:
///
/// - evaluating pending pool writes (it materializes rows already written,
///   publishes nothing, and frees nothing),
/// - the committed-basis sliding-window prune.
///
/// Why the committed-basis prune is safe, in full: its cutoff is
/// `committed - window`, and `committed - window <= committed <= p` for
/// every speculative row position `p` in the open cycle, so the pruned
/// range and the rollback range are disjoint — a committed-basis prune can
/// never reach a row the commit may retract. What it must never take is the
/// CURSOR basis (`cursor - window`), which can exceed `committed` and null
/// the block the rollback returns the live window into. Two gates hold this
/// down, and both would be illegal under a blanket no-settle-in-cycle
/// reading: `prune_committed_cutoff_never_nulls_rollback_range`
/// (`transformer::paged_kv_cache_adapter`) at adapter scope, and
/// `settle_committed_never_nulls_the_rollback_range_at_coordinator_level`
/// (`models::gemma4::model`) at coordinator scope.
///
/// Which CACHE that settle may come from is a separate question, and the
/// answer is scope-by-scope. A COORDINATOR-scope handle that settles only
/// pending-write eval plus that prune (`PruneOnlySpecPagedCache`) declares
/// [`SpecPagedCache::settle_captures_durable_state`] `false`. Every FAMILY
/// scope layers a cold-checkpoint rung walk over the same prune and must
/// declare `true` — muse included: both `MusePagedSettle::Cursor` and
/// `MusePagedSettle::Committed` reach
/// `remember_sliding_cold_checkpoints_at_frontier`, so muse has NO mode that
/// prunes without capturing.
///
/// [`NoDurableSettleInCycle`] is the executable form of this law.
/// [`NoSettleInCycle`] enforces the stricter shape — no settle of any kind
/// in the gap — which fits a driver that settles only post-commit, but by
/// construction cannot wrap one that settles per chunk.
///
/// # L-EPILOGUE — one epilogue
///
/// Every paged speculative turn exits only through the family's
/// `finish_paged_turn` shape (reconcile → finalize → save,
/// `engine/paged_turn.rs`); prefix registration hard-requires
/// `request_tokens.len() == num_tokens`, which keeps the
/// never-persist-the-unverified cap (I3) single-sourced. Neither an
/// implementation of this trait nor a caller may fork a private epilogue —
/// a forked epilogue re-opens the GDN-seam bug class.
///
/// [`SpecTurnEpilogue`] is the executable form for the drivers that TAKE a
/// token: one handed the token at dispatch can discharge it only by
/// [`SpecTurnEpilogue::finish`], which IS `finish_paged_turn`, or
/// [`SpecTurnEpilogue::abort`], which releases the request and runs no
/// epilogue at all, and forking an epilogue instead leaves the token to
/// `Drop`, which counts the abandonment and trips a debug assertion. It
/// does not seal the law against a driver that mints none — the scope note
/// on [`SpecTurnEpilogue`] names which paths are observed and which fork is
/// still live.
#[allow(dead_code)]
pub trait SpecPagedCache {
    /// Reserve block capacity for `rows` rows past `seq_id`'s current
    /// committed frontier WITHOUT advancing any token cursor — the
    /// speculative lookahead region. Called once per cycle: every committed
    /// token moves the frontier, so a turn-entry reservation only covers the
    /// first cycle.
    ///
    /// `Ok(true)` = the coming verify write is covered. `Ok(false)` = pool
    /// exhaustion with untouched state; the caller skips the cycle and
    /// decodes autoregressively instead of erroring the turn. Non-capacity
    /// failures are `Err`.
    fn reserve_lookahead(&mut self, seq_id: u32, rows: usize) -> Result<bool, String>;

    /// Append `tokens` at the optimistic write cursor, in pre-reserved
    /// blocks. Atomic per slice: on failure no partial suffix stays
    /// recorded. Drivers call [`Self::record_verify`], which wraps this in a
    /// cycle; this primitive exists so the wrapping lives once.
    ///
    /// A family whose verify core records its own rows has no facade write
    /// at all, and refuses both this and [`Self::record_verify`] with an
    /// `Err` pointing at [`Self::open_core_write_cycle`] — a facade-written
    /// row would be one no forward produced, and one the commit may KEEP.
    /// `DenseMtpStepper` (`models::qwen3_5::model`) is that shape.
    fn record_rows(&mut self, seq_id: u32, tokens: &[u32]) -> Result<(), String>;

    /// Retract the last `rows` recorded rows of `seq_id`. Cursor arithmetic:
    /// paged positions are absolute and sliding groups null-prune instead of
    /// wrapping, so no block is freed and the next record overwrites in place. Called only by [`Self::commit_cycle`], with a
    /// count derived from the cycle's ticket and never zero.
    fn rollback_rows(&mut self, seq_id: u32, rows: usize) -> Result<(), String>;

    /// Settle durable/derived cache state at the COMMITTED frontier: the
    /// family's per-step settle re-anchored from the write cursor to
    /// `committed_tokens`. The only legal settle entry point during a
    /// speculative turn (L-SETTLE).
    fn settle_committed(&mut self, seq_id: u32, committed_tokens: u64) -> Result<(), String>;

    /// Whether [`Self::settle_committed`] can do IRREVERSIBLE work — cold /
    /// durable checkpoint capture, sidecar capture, prefix-block
    /// registration, or freeing a block at or above the committed cutoff.
    ///
    /// This is a claim about the implementation, and it is what lets
    /// [`NoDurableSettleInCycle`] admit a per-chunk settle from one cache
    /// while refusing it from another: a `true` cache may not be settled
    /// inside an open cycle at ALL. Required rather than defaulted so a new
    /// implementation cannot inherit permission it did not think about.
    fn settle_captures_durable_state(&self) -> bool;

    /// The one frontier every cache group agrees on for `seq_id`, or `None`
    /// when the cache cannot name one (unknown sequence, or groups
    /// disagreeing mid-flight). This is the paged survival of the flat
    /// snapshot/commit transaction's all-groups-advanced-exactly assert;
    /// the engine's post-rollback debug asserts consume it through the
    /// stepper `frontier()` hooks, and [`Self::commit_cycle`] checks the
    /// cycle against it.
    fn frontier(&self, seq_id: u32) -> Option<SpecFrontier>;

    /// Record the cycle's verify write `[anchor, drafts..]` and OPEN the
    /// cycle it belongs to. Refused by a family whose core writes its own
    /// rows — see [`Self::record_rows`].
    fn record_verify(&mut self, seq_id: u32, tokens: &[u32]) -> Result<VerifyTicket, String> {
        let pre_attn_tokens = committed_attn_tokens(self, seq_id)?;
        self.record_rows(seq_id, tokens)?;
        Ok(VerifyTicket::open(seq_id, pre_attn_tokens, tokens.len()))
    }

    /// Open a cycle for a verify write the family's own core performs.
    ///
    /// Some families record the verify rows inside their verify core rather
    /// than through [`Self::record_verify`] — the qwen3_5 dense paged verify
    /// writes its `[anchor, drafts..]` slice as part of the forward, and
    /// routing that write back out through the facade would record the rows
    /// twice. Call this BEFORE the core write, so it reads the pre-cycle
    /// frontier off the cache, and pass the exact row width the core is
    /// about to write: the commit checks the cursor actually moved by that
    /// many rows, so an out-of-band write of a different width is caught
    /// before anything is rolled back.
    fn open_core_write_cycle(&mut self, seq_id: u32, rows: usize) -> Result<VerifyTicket, String> {
        let pre_attn_tokens = committed_attn_tokens(self, seq_id)?;
        Ok(VerifyTicket::open(seq_id, pre_attn_tokens, rows))
    }

    /// Overwrite the trailing `tokens.len()` placeholder (`u32::MAX`) entries
    /// recorded for `seq_id` with real verified host token IDs. Families that
    /// opt into device-resident scheduled verification override this (e.g.,
    /// delegating to `PagedKVCacheAdapter::patch_last_recorded_tokens` or
    /// `Inkling2KVCacheCoordinator::patch_last_recorded_tokens_all`).
    fn patch_recorded_tokens(&mut self, seq_id: u32, _tokens: &[u32]) -> Result<(), String> {
        Err(format!(
            "patch_recorded_tokens(seq={seq_id}): cache does not support patching placeholder verify tokens"
        ))
    }

    /// Patch the open verify cycle `ticket`'s trailing placeholder records for
    /// `seq_id` with real host token IDs before [`Self::commit_cycle`].
    fn patch_verify_tokens(
        &mut self,
        seq_id: u32,
        ticket: &VerifyTicket,
        tokens: &[u32],
    ) -> Result<(), String> {
        if ticket.seq_id != seq_id {
            return Err(format!(
                "patch_verify_tokens(seq={seq_id}) was handed sequence {}'s verify ticket",
                ticket.seq_id
            ));
        }
        if tokens.len() != ticket.rows {
            return Err(format!(
                "patch_verify_tokens(seq={seq_id}): token count {} != open ticket rows {}",
                tokens.len(),
                ticket.rows
            ));
        }
        let open_at = committed_attn_tokens(self, seq_id)?;
        let expected_open = ticket.pre_attn_tokens + ticket.rows as u64;
        if open_at != expected_open {
            return Err(format!(
                "patch_verify_tokens(seq={seq_id}): the cache sits at {open_at} attention tokens \
                 but the ticket describes a cycle of {} rows opened at {} (expected {expected_open})",
                ticket.rows, ticket.pre_attn_tokens
            ));
        }
        self.patch_recorded_tokens(seq_id, tokens)
    }

    /// Close the cycle `ticket` opened: of the rows the verify wrote, keep
    /// the accepted prefix of `keep` and roll back the rest.
    ///
    /// Checked in this order, so a rejection mutates nothing:
    ///
    /// 1. the ticket names `seq_id` — checked FIRST, before the full-accept
    ///    path can return, so a wrong sequence cannot slip through a commit
    ///    that happens to roll back zero rows;
    /// 2. `keep <= ticket.rows()` — `Err`, never a panic;
    /// 3. the cursor sits exactly `ticket.rows()` past the frontier the
    ///    ticket opened at, i.e. the ticket describes THIS cycle. That
    ///    refuses a ticket left over from an earlier cycle, and one whose
    ///    row width does not match what an out-of-band core actually wrote,
    ///    before any rollback runs. What it cannot separate is a basis and a
    ///    width that drifted TOGETHER — their sum is all the cache has to
    ///    compare against — which is why the ticket mint is module-private
    ///    and both openers read the basis off the cache.
    ///
    /// Then the rollback runs, and the post-commit frontier must be exactly
    /// `ticket.pre_attn_tokens() + keep`; a family whose `rollback_rows`
    /// retracts a different count than it was asked for is reported here.
    ///
    /// The ticket is consumed on EVERY path. A refused commit therefore
    /// leaves the cycle open — rows still recorded past the committed
    /// frontier, no handle left to retract them — which is fail-closed on
    /// purpose: the caller must fail the turn rather than settle or persist
    /// that sequence. A call-order wrapper keeps refusing that sequence's
    /// settles until a later cycle on it commits cleanly.
    fn commit_cycle(
        &mut self,
        seq_id: u32,
        mut ticket: VerifyTicket,
        keep: usize,
    ) -> Result<(), String> {
        // The commit consumes the handle on refusals too, so the
        // abandoned-cycle guard must not fire for any path below.
        ticket.closed = true;
        if ticket.seq_id != seq_id {
            return Err(format!(
                "commit_cycle(seq={seq_id}) was handed sequence {}'s verify ticket",
                ticket.seq_id
            ));
        }
        let Some(rollback) = ticket.rows.checked_sub(keep) else {
            return Err(format!(
                "commit_cycle(seq={seq_id}) kept {keep} of only {} verify rows — keep may \
                 never exceed the rows the cycle wrote",
                ticket.rows
            ));
        };
        let open_at = committed_attn_tokens(self, seq_id)?;
        let expected_open = ticket.pre_attn_tokens + ticket.rows as u64;
        if open_at != expected_open {
            return Err(format!(
                "commit_cycle(seq={seq_id}): the cache sits at {open_at} attention tokens \
                 but the ticket describes a cycle of {} rows opened at {} (expected \
                 {expected_open}) — stale or oversized ticket, nothing rolled back",
                ticket.rows, ticket.pre_attn_tokens
            ));
        }
        if rollback > 0 {
            self.rollback_rows(seq_id, rollback)?;
        }
        let landed = committed_attn_tokens(self, seq_id)?;
        let expected = ticket.pre_attn_tokens + keep as u64;
        if landed != expected {
            return Err(format!(
                "commit_cycle(seq={seq_id}) landed on {landed} attention tokens, not the \
                 pre-cycle frontier {} plus the {keep} kept rows ({expected})",
                ticket.pre_attn_tokens
            ));
        }
        Ok(())
    }
}

/// The attention frontier `seq_id` sits at, or the error a cycle boundary
/// reports when the cache cannot name one.
fn committed_attn_tokens<C: SpecPagedCache + ?Sized>(
    cache: &C,
    seq_id: u32,
) -> Result<u64, String> {
    cache
        .frontier(seq_id)
        .map(|frontier| frontier.attn_tokens)
        .ok_or_else(|| format!("the paged cache cannot name a frontier for sequence {seq_id}"))
}

/// Executable form of the STRICT L-SETTLE shape: wraps any
/// [`SpecPagedCache`] and refuses a `settle_committed` issued inside an open
/// cycle, whatever its basis. Conformance harness for a driver that settles
/// only post-commit; a driver that settles per chunk at the committed basis
/// is lawful (see L-SETTLE) and belongs in [`NoDurableSettleInCycle`].
#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
pub struct NoSettleInCycle<C> {
    inner: C,
    /// Sequences with an open verify cycle.
    open_cycles: std::collections::HashSet<u32>,
}

#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
impl<C> NoSettleInCycle<C> {
    pub fn new(inner: C) -> Self {
        Self {
            inner,
            open_cycles: std::collections::HashSet::new(),
        }
    }

    pub fn inner(&self) -> &C {
        &self.inner
    }

    /// Mutable access to the wrapped cache, for the out-of-band write an
    /// [`SpecPagedCache::open_core_write_cycle`] cycle is opened around: the
    /// family's own core performs it, so it cannot go through the facade.
    /// Only calls made THROUGH the wrapper are checked — a settle issued on
    /// the inner cache escapes the bookkeeping.
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn inner_mut(&mut self) -> &mut C {
        &mut self.inner
    }

    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn into_inner(self) -> C {
        self.inner
    }
}

#[cfg(any(test, feature = "test-hooks"))]
impl<C: SpecPagedCache> SpecPagedCache for NoSettleInCycle<C> {
    fn reserve_lookahead(&mut self, seq_id: u32, rows: usize) -> Result<bool, String> {
        self.inner.reserve_lookahead(seq_id, rows)
    }

    fn record_rows(&mut self, seq_id: u32, tokens: &[u32]) -> Result<(), String> {
        self.inner.record_rows(seq_id, tokens)
    }

    fn rollback_rows(&mut self, seq_id: u32, rows: usize) -> Result<(), String> {
        self.inner.rollback_rows(seq_id, rows)
    }

    fn settle_committed(&mut self, seq_id: u32, committed_tokens: u64) -> Result<(), String> {
        if self.open_cycles.contains(&seq_id) {
            return Err(format!(
                "L-SETTLE violation: settle_committed(seq={seq_id}) inside an open verify \
                 cycle — this cache is wrapped in the strict no-settle-in-cycle checker"
            ));
        }
        self.inner.settle_committed(seq_id, committed_tokens)
    }

    fn settle_captures_durable_state(&self) -> bool {
        self.inner.settle_captures_durable_state()
    }

    fn frontier(&self, seq_id: u32) -> Option<SpecFrontier> {
        self.inner.frontier(seq_id)
    }

    fn patch_recorded_tokens(&mut self, seq_id: u32, tokens: &[u32]) -> Result<(), String> {
        self.inner.patch_recorded_tokens(seq_id, tokens)
    }

    fn record_verify(&mut self, seq_id: u32, tokens: &[u32]) -> Result<VerifyTicket, String> {
        let ticket = self.inner.record_verify(seq_id, tokens)?;
        self.open_cycles.insert(seq_id);
        Ok(ticket)
    }

    fn open_core_write_cycle(&mut self, seq_id: u32, rows: usize) -> Result<VerifyTicket, String> {
        let ticket = self.inner.open_core_write_cycle(seq_id, rows)?;
        self.open_cycles.insert(seq_id);
        Ok(ticket)
    }

    fn commit_cycle(
        &mut self,
        seq_id: u32,
        ticket: VerifyTicket,
        keep: usize,
    ) -> Result<(), String> {
        self.inner.commit_cycle(seq_id, ticket, keep)?;
        self.open_cycles.remove(&seq_id);
        Ok(())
    }
}

/// Executable form of L-SETTLE as written: wraps any [`SpecPagedCache`] and
/// refuses only the IRREVERSIBLE half inside an open cycle, so a real driver
/// — one whose layer loop settles per chunk while speculative rows are
/// pending — can be wrapped in it.
///
/// Inside an open cycle a settle is refused when either
///
/// - the wrapped cache declares [`SpecPagedCache::settle_captures_durable_state`]
///   (its settle can checkpoint, capture a sidecar, or register prefix
///   blocks — none of which a rollback can retract), or
/// - the requested basis is past the frontier the cycle opened at, i.e. the
///   caller is settling at the WRITE CURSOR and would prune against rows the
///   commit can still retract.
///
/// A committed-basis settle from a non-durable cache passes through, with
/// the L-SETTLE proof behind it.
#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
pub struct NoDurableSettleInCycle<C> {
    inner: C,
    /// Open cycles, each mapped to the committed frontier it opened at —
    /// the highest basis a settle may name while the cycle is open.
    open_cycles: std::collections::HashMap<u32, u64>,
}

#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
impl<C> NoDurableSettleInCycle<C> {
    pub fn new(inner: C) -> Self {
        Self {
            inner,
            open_cycles: std::collections::HashMap::new(),
        }
    }

    pub fn inner(&self) -> &C {
        &self.inner
    }

    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn into_inner(self) -> C {
        self.inner
    }
}

#[cfg(any(test, feature = "test-hooks"))]
impl<C: SpecPagedCache> SpecPagedCache for NoDurableSettleInCycle<C> {
    fn reserve_lookahead(&mut self, seq_id: u32, rows: usize) -> Result<bool, String> {
        self.inner.reserve_lookahead(seq_id, rows)
    }

    fn record_rows(&mut self, seq_id: u32, tokens: &[u32]) -> Result<(), String> {
        self.inner.record_rows(seq_id, tokens)
    }

    fn rollback_rows(&mut self, seq_id: u32, rows: usize) -> Result<(), String> {
        self.inner.rollback_rows(seq_id, rows)
    }

    fn settle_committed(&mut self, seq_id: u32, committed_tokens: u64) -> Result<(), String> {
        if let Some(&committed_basis) = self.open_cycles.get(&seq_id) {
            if self.inner.settle_captures_durable_state() {
                return Err(format!(
                    "L-SETTLE violation: settle_committed(seq={seq_id}) inside an open \
                     verify cycle on a cache whose settle captures durable state — a \
                     rollback cannot retract a checkpoint, a sidecar, or a registered \
                     prefix block"
                ));
            }
            if committed_tokens > committed_basis {
                return Err(format!(
                    "L-SETTLE violation: settle_committed(seq={seq_id}) at basis \
                     {committed_tokens} inside a cycle opened at committed frontier \
                     {committed_basis} — that is the write cursor, not the committed \
                     frontier, and it prunes against rows the commit can still retract"
                ));
            }
        }
        self.inner.settle_committed(seq_id, committed_tokens)
    }

    fn settle_captures_durable_state(&self) -> bool {
        self.inner.settle_captures_durable_state()
    }

    fn frontier(&self, seq_id: u32) -> Option<SpecFrontier> {
        self.inner.frontier(seq_id)
    }

    fn patch_recorded_tokens(&mut self, seq_id: u32, tokens: &[u32]) -> Result<(), String> {
        self.inner.patch_recorded_tokens(seq_id, tokens)
    }

    fn record_verify(&mut self, seq_id: u32, tokens: &[u32]) -> Result<VerifyTicket, String> {
        let ticket = self.inner.record_verify(seq_id, tokens)?;
        self.open_cycles.insert(seq_id, ticket.pre_attn_tokens());
        Ok(ticket)
    }

    fn open_core_write_cycle(&mut self, seq_id: u32, rows: usize) -> Result<VerifyTicket, String> {
        let ticket = self.inner.open_core_write_cycle(seq_id, rows)?;
        self.open_cycles.insert(seq_id, ticket.pre_attn_tokens());
        Ok(ticket)
    }

    fn commit_cycle(
        &mut self,
        seq_id: u32,
        ticket: VerifyTicket,
        keep: usize,
    ) -> Result<(), String> {
        self.inner.commit_cycle(seq_id, ticket, keep)?;
        self.open_cycles.remove(&seq_id);
        Ok(())
    }
}
