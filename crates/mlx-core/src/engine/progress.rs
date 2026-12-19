//! Per-request streaming progress, written by the model thread and read by
//! JS through [`crate::engine::types::ChatStreamHandle::progress`].
//!
//! One [`TurnProgress`] lives behind an `Arc` shared by the handle and the
//! request's [`crate::model_thread::StreamTx`]. The model thread is the only
//! writer; coupled state transitions (including `(phase, prefill_done,
//! own_prefill_us)`) are published under a lock-free single-writer seqlock
//! (`prefill_pair_seq`) so `snapshot()` never observes a torn pair.
//!
//! Code that holds the sink reaches the progress through
//! [`crate::engine::backend::ChunkSink::progress`]. Whole-turn prefill loops
//! that cannot see the sink use the thread-local installed by
//! [`install_turn_progress`] for the duration of one whole-turn streaming
//! command. The scheduled lane reads the thread-local only during its prefix
//! prepare ([`install_prepare_progress`]).
//!
//! Before its prefill a turn is `queued` (the thread works on something
//! else), `slot` (the scheduler could not start it for lanes or memory) or
//! `prepare` (the thread renders it, matches its prefix, restores or replays
//! its state). From `prefill` on the phase never moves back.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};
use std::time::Instant;

use crate::engine::prompt_parts::PendingPromptParts;
use crate::engine::types::ChatStreamProgress;

const PHASE_QUEUED: u8 = 0;
const PHASE_SLOT: u8 = 1;
const PHASE_PREPARE: u8 = 2;
const PHASE_PREFILL: u8 = 3;
const PHASE_DECODE: u8 = 4;
const PHASE_DONE: u8 = 5;

const SLOT_REASON_NONE: u8 = 0;
const SLOT_REASON_EXCLUSIVE: u8 = 1;
const SLOT_REASON_COALESCE: u8 = 2;
const SLOT_REASON_PREFILL_ORDER: u8 = 3;
const SLOT_REASON_MEMORY: u8 = 4;
const SLOT_REASON_LANE: u8 = 5;

/// `prefill_total` / `prefill_done` / `cached_tokens` before they are known.
const UNKNOWN: u32 = u32::MAX;
/// A microsecond stamp before it is set.
const UNSET: u64 = 0;

fn slot_reason_name(reason: u8) -> Option<&'static str> {
    match reason {
        SLOT_REASON_EXCLUSIVE => Some("exclusive"),
        SLOT_REASON_COALESCE => Some("coalesce"),
        SLOT_REASON_PREFILL_ORDER => Some("prefill_order"),
        SLOT_REASON_MEMORY => Some("memory"),
        SLOT_REASON_LANE => Some("lane"),
        _ => None,
    }
}

mod waiting_vis {
    /// What a turn waits on before its prefill.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Waiting {
        /// The thread runs other work.
        Queued,
        /// Lanes are full, a start ahead of it is held, or memory refused it.
        #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
        Slot,
        /// An exclusive barrier turn drains active lanes before running.
        Drain,
        /// Waiting for a leader turn to publish a shared cold prefix.
        SlotCoalesce,
        /// Waiting for prefill admission ordering (`!serves_candidate`).
        SlotPrefillOrder,
        /// Waiting for KV pool, recurrent state, governor, or preempted memory.
        SlotMemory,
        /// Waiting for a free scheduler lane or non-preemptible lane.
        SlotLane,
        /// The thread prepares this turn.
        Prepare,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use waiting_vis::Waiting;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use waiting_vis::Waiting;

impl Waiting {
    fn phase(self) -> u8 {
        match self {
            Self::Queued => PHASE_QUEUED,
            Self::Slot
            | Self::Drain
            | Self::SlotCoalesce
            | Self::SlotPrefillOrder
            | Self::SlotMemory
            | Self::SlotLane => PHASE_SLOT,
            Self::Prepare => PHASE_PREPARE,
        }
    }

    fn slot_reason(self) -> u8 {
        match self {
            Self::Drain => SLOT_REASON_EXCLUSIVE,
            Self::SlotCoalesce => SLOT_REASON_COALESCE,
            Self::SlotPrefillOrder => SLOT_REASON_PREFILL_ORDER,
            Self::SlotMemory => SLOT_REASON_MEMORY,
            Self::SlotLane => SLOT_REASON_LANE,
            Self::Queued | Self::Slot | Self::Prepare => SLOT_REASON_NONE,
        }
    }
}

/// One waiting kind's time in one word, so a reader never pairs a closed sum
/// with the start of a span it already holds: `2·closed` while no span of
/// the kind runs, `2·(closed − start) + 1` while one opened at `start` runs
/// (microseconds).
#[derive(Debug, Default)]
struct WaitTime(AtomicI64);

impl WaitTime {
    fn open(&self, now: u64) {
        let word = self.0.load(Ordering::Relaxed);
        if word & 1 == 0 {
            self.0
                .store((((word >> 1) - now as i64) << 1) | 1, Ordering::Relaxed);
        }
    }

    fn close(&self, now: u64) {
        let word = self.0.load(Ordering::Relaxed);
        if word & 1 == 1 {
            self.0
                .store(((word >> 1) + now as i64) << 1, Ordering::Relaxed);
        }
    }

    fn read(&self, now: u64) -> u64 {
        let word = self.0.load(Ordering::Relaxed);
        let base = word >> 1;
        let us = if word & 1 == 1 {
            base + now as i64
        } else {
            base
        };
        us.max(0) as u64
    }
}

#[derive(Debug)]
pub struct TurnProgress {
    created: Instant,
    phase: AtomicU8,
    slot_reason: AtomicU8,
    /// The last non-`none` slot reason observed; retained after the turn
    /// leaves `slot` so completion records can still report why it waited.
    last_slot_reason: AtomicU8,
    prefill_total: AtomicU32,
    prefill_done: AtomicU32,
    cached_tokens: AtomicU32,
    generated: AtomicU32,
    /// Microseconds since `created`, at least 1 once set.
    picked_up_us: AtomicU64,
    slot: WaitTime,
    prepare: WaitTime,
    /// Microseconds since `created`, at least 1 once set. A whole turn's
    /// start: the prefill clock runs from here until `prefill_start_us`.
    turn_start_us: AtomicU64,
    /// Microseconds since `created`, at least 1 once set.
    prefill_start_us: AtomicU64,
    /// Microseconds spent in this turn's own scheduled prefill slices before
    /// the first token; 0 when no scheduled slices have been recorded.
    own_prefill_us: AtomicU64,
    /// Microseconds since `created`, at least 1 once set.
    first_token_us: AtomicU64,
    /// Microseconds since `created`, at least 1 once set. The elapsed
    /// clocks stop here.
    end_us: AtomicU64,
    /// Single-writer seqlock sequence number guarding coherent snapshots of
    /// `(phase, slot_reason, last_slot_reason, prefill_total, prefill_done,
    /// cached_tokens, own_prefill_us, prefill_start_us, turn_start_us,
    /// first_token_us, end_us)`. Even = quiescent, odd = writer updating.
    prefill_pair_seq: AtomicU64,
    /// The admitted prompt's count, taken by the terminal chunk.
    prompt_parts: std::sync::Mutex<Option<PendingPromptParts>>,
}

impl Default for TurnProgress {
    fn default() -> Self {
        Self::new()
    }
}

impl TurnProgress {
    pub fn new() -> Self {
        Self {
            created: Instant::now(),
            phase: AtomicU8::new(PHASE_QUEUED),
            slot_reason: AtomicU8::new(SLOT_REASON_NONE),
            last_slot_reason: AtomicU8::new(SLOT_REASON_NONE),
            prefill_total: AtomicU32::new(UNKNOWN),
            prefill_done: AtomicU32::new(UNKNOWN),
            cached_tokens: AtomicU32::new(UNKNOWN),
            generated: AtomicU32::new(0),
            picked_up_us: AtomicU64::new(UNSET),
            slot: WaitTime::default(),
            prepare: WaitTime::default(),
            turn_start_us: AtomicU64::new(UNSET),
            prefill_start_us: AtomicU64::new(UNSET),
            own_prefill_us: AtomicU64::new(0),
            first_token_us: AtomicU64::new(UNSET),
            end_us: AtomicU64::new(UNSET),
            prefill_pair_seq: AtomicU64::new(0),
            prompt_parts: std::sync::Mutex::new(None),
        }
    }

    /// The admitted prompt's count; a later admission (a preemption replay) replaces it.
    pub(crate) fn set_prompt_parts(&self, parts: Option<PendingPromptParts>) {
        if let Ok(mut slot) = self.prompt_parts.lock() {
            *slot = parts;
        }
    }

    pub(crate) fn take_prompt_parts(&self) -> Option<PendingPromptParts> {
        self.prompt_parts.lock().ok()?.take()
    }

    fn now_us(&self) -> u64 {
        (self.created.elapsed().as_micros() as u64).max(1)
    }

    fn phase(&self) -> u8 {
        self.phase.load(Ordering::Relaxed)
    }

    /// Publish a group of atomic state updates coherently under the single-writer
    /// seqlock so concurrent `snapshot()` readers never observe torn pairs.
    #[inline]
    fn write_prefill_seq(&self, f: impl FnOnce()) {
        let seq = self.prefill_pair_seq.load(Ordering::Relaxed);
        self.prefill_pair_seq
            .store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        f();
        self.prefill_pair_seq
            .store(seq.wrapping_add(2), Ordering::Release);
    }

    /// The model thread took the request off its channel. Only the first
    /// call counts: the wait ends there.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn picked_up(&self) {
        self.picked_up_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn picked_up(&self) {
        self.picked_up_inner();
    }

    fn picked_up_inner(&self) {
        if self.picked_up_us.load(Ordering::Relaxed) == UNSET {
            self.picked_up_us.store(self.now_us(), Ordering::Relaxed);
        }
    }

    fn wait_time(&self, phase: u8) -> Option<&WaitTime> {
        match phase {
            PHASE_SLOT => Some(&self.slot),
            PHASE_PREPARE => Some(&self.prepare),
            _ => None,
        }
    }

    /// Ends the open waiting span at `now`, adding it to the sum of its kind.
    fn close_span(&self, now: u64) {
        if let Some(time) = self.wait_time(self.phase()) {
            time.close(now);
        }
    }

    /// The thread now does `next` for this turn. A no-op from `prefill` on.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn enter(&self, next: Waiting) {
        self.enter_inner(next);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn enter(&self, next: Waiting) {
        self.enter_inner(next);
    }

    fn enter_inner(&self, next: Waiting) {
        let cur_phase = self.phase();
        if cur_phase >= PHASE_PREFILL {
            return;
        }
        self.picked_up();
        let next_phase = next.phase();
        let next_slot_reason = next.slot_reason();
        // `Slot` and `Drain` share `PHASE_SLOT` and `self.slot`: moving between
        // them flips only `slot_reason` so `slot_ms` ticks continuously without
        // close/reopen churn.
        if cur_phase != next_phase {
            let now = self.now_us();
            self.close_span(now);
            if let Some(time) = self.wait_time(next_phase) {
                time.open(now);
            }
        }
        self.write_prefill_seq(|| {
            if next_slot_reason != SLOT_REASON_NONE {
                self.last_slot_reason
                    .store(next_slot_reason, Ordering::Relaxed);
            }
            self.slot_reason.store(next_slot_reason, Ordering::Relaxed);
            self.phase.store(next_phase, Ordering::Relaxed);
        });
    }

    /// `cached` prefix tokens are being restored. Kept only while preparing.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn restoring(&self, cached: u32) {
        self.restoring_inner(cached);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn restoring(&self, cached: u32) {
        self.restoring_inner(cached);
    }

    fn restoring_inner(&self, cached: u32) {
        if self.phase() == PHASE_PREPARE {
            self.write_prefill_seq(|| {
                self.cached_tokens.store(cached, Ordering::Relaxed);
            });
        }
    }

    /// A whole turn starts: the prefill clock runs from here, prefill
    /// totals are not known yet.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn begin_turn(&self) {
        self.begin_turn_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn begin_turn(&self) {
        self.begin_turn_inner();
    }

    fn begin_turn_inner(&self) {
        self.picked_up();
        if self.phase() >= PHASE_PREFILL {
            return;
        }
        let now = self.now_us();
        self.close_span(now);
        self.write_prefill_seq(|| {
            self.turn_start_us.store(now, Ordering::Relaxed);
            self.slot_reason.store(SLOT_REASON_NONE, Ordering::Relaxed);
            self.phase.store(PHASE_PREFILL, Ordering::Relaxed);
        });
    }

    /// Prefill of `total` tokens starts on top of `cached` reused prefix
    /// tokens. Ignored once decode has started. The prefill clock starts at
    /// the first call that brings the totals; a later call (a preemption
    /// replay) keeps it. A whole turn's time before it reads as `setup_ms`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn begin_prefill(&self, total: u32, cached: u32) {
        self.begin_prefill_inner(total, cached);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn begin_prefill(&self, total: u32, cached: u32) {
        self.begin_prefill_inner(total, cached);
    }

    fn begin_prefill_inner(&self, total: u32, cached: u32) {
        if self.phase() >= PHASE_DECODE {
            return;
        }
        let now = self.now_us();
        if self.phase() < PHASE_PREFILL {
            self.picked_up();
            self.close_span(now);
        }
        let first = self.prefill_total.load(Ordering::Relaxed) == UNKNOWN;
        self.write_prefill_seq(|| {
            self.prefill_total.store(total, Ordering::Relaxed);
            self.prefill_done.store(0, Ordering::Relaxed);
            self.cached_tokens.store(cached, Ordering::Relaxed);
            if first {
                self.prefill_start_us.store(now, Ordering::Relaxed);
            }
            self.slot_reason.store(SLOT_REASON_NONE, Ordering::Relaxed);
            self.phase.store(PHASE_PREFILL, Ordering::Relaxed);
        });
    }

    /// `done` of the `total` prefill tokens are materialized. Clamped to the
    /// total; a smaller value than before (preemption replay) is kept.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn prefill_advanced(&self, done: u32) {
        self.advance_prefill_with_own_us_inner(done, 0);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prefill_advanced(&self, done: u32) {
        self.advance_prefill_with_own_us_inner(done, 0);
    }

    /// Atomically publishes both `done` materialized prefill tokens and
    /// `own_delta_us` microseconds of this turn's own GPU prefill work under
    /// one seqlock generation so concurrent `snapshot()` readers never see a
    /// torn `(prefill_done, prefill_own_ms)` pair.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn advance_prefill_with_own_us(&self, done: u32, own_delta_us: u64) {
        self.advance_prefill_with_own_us_inner(done, own_delta_us);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn advance_prefill_with_own_us(&self, done: u32, own_delta_us: u64) {
        self.advance_prefill_with_own_us_inner(done, own_delta_us);
    }

    fn advance_prefill_with_own_us_inner(&self, done: u32, own_delta_us: u64) {
        if self.phase() != PHASE_PREFILL {
            return;
        }
        let total = self.prefill_total.load(Ordering::Relaxed);
        if total == UNKNOWN {
            return;
        }
        self.write_prefill_seq(|| {
            if own_delta_us > 0 {
                self.own_prefill_us
                    .fetch_add(own_delta_us, Ordering::Relaxed);
            }
            self.prefill_done.store(done.min(total), Ordering::Relaxed);
        });
    }

    /// Adds `us` microseconds of this turn's own scheduled prefill work.
    /// Ignored once decode has started.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn add_own_prefill_us(&self, us: u64) {
        self.add_own_prefill_us_inner(us);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn add_own_prefill_us(&self, us: u64) {
        self.add_own_prefill_us_inner(us);
    }

    fn add_own_prefill_us_inner(&self, us: u64) {
        if us == 0 || self.phase() >= PHASE_DECODE {
            return;
        }
        self.write_prefill_seq(|| {
            self.own_prefill_us.fetch_add(us, Ordering::Relaxed);
        });
    }

    /// Prefill finished and the first token is sampled. Idempotent.
    #[inline]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn first_token(&self) {
        self.first_token_with_own_us_inner(0);
    }

    #[inline]
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn first_token(&self) {
        self.first_token_with_own_us_inner(0);
    }

    /// Atomically credits the final slice's `own_delta_us` microseconds and
    /// transitions to `PHASE_DECODE` (`prefill_done = prefill_total`) under
    /// one seqlock generation. Idempotent once in `PHASE_DECODE`.
    #[inline]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn first_token_with_own_us(&self, own_delta_us: u64) {
        self.first_token_with_own_us_inner(own_delta_us);
    }

    #[inline]
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn first_token_with_own_us(&self, own_delta_us: u64) {
        self.first_token_with_own_us_inner(own_delta_us);
    }

    #[inline]
    fn first_token_with_own_us_inner(&self, own_delta_us: u64) {
        if self.phase() == PHASE_DECODE {
            return;
        }
        self.first_token_slow(own_delta_us);
    }

    #[cold]
    #[inline(never)]
    fn first_token_slow(&self, own_delta_us: u64) {
        self.picked_up();
        let cur_phase = self.phase();
        let now = self.now_us();
        if cur_phase < PHASE_PREFILL {
            self.close_span(now);
        }
        self.write_prefill_seq(|| {
            if own_delta_us > 0 && cur_phase < PHASE_DECODE {
                self.own_prefill_us
                    .fetch_add(own_delta_us, Ordering::Relaxed);
            }
            if self.first_token_us.load(Ordering::Relaxed) == UNSET {
                self.first_token_us.store(now, Ordering::Relaxed);
            }
            let total = self.prefill_total.load(Ordering::Relaxed);
            if total != UNKNOWN {
                self.prefill_done.store(total, Ordering::Relaxed);
            }
            if cur_phase < PHASE_DECODE {
                self.slot_reason.store(SLOT_REASON_NONE, Ordering::Relaxed);
                self.phase.store(PHASE_DECODE, Ordering::Relaxed);
            }
        });
    }

    /// `n` more tokens were kept and streamed.
    #[inline]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn add_generated(&self, n: u32) {
        self.add_generated_inner(n);
    }

    #[inline]
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn add_generated(&self, n: u32) {
        self.add_generated_inner(n);
    }

    #[inline]
    fn add_generated_inner(&self, n: u32) {
        if self.phase() != PHASE_DECODE {
            self.first_token_slow(0);
        }
        self.generated.fetch_add(n, Ordering::Relaxed);
    }

    /// The terminal chunk or error was sent. The elapsed clocks stop here,
    /// so a terminal chunk that waits for its reader adds no time.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn finish(&self) {
        self.finish_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn finish(&self) {
        self.finish_inner();
    }

    fn finish_inner(&self) {
        self.picked_up();
        let now = self.now_us();
        if self.phase() < PHASE_PREFILL {
            self.close_span(now);
        }
        self.write_prefill_seq(|| {
            if self.end_us.load(Ordering::Relaxed) == UNSET {
                self.end_us.store(now, Ordering::Relaxed);
            }
            self.slot_reason.store(SLOT_REASON_NONE, Ordering::Relaxed);
            self.phase.store(PHASE_DONE, Ordering::Relaxed);
        });
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn elapsed_since_created_for_test(&self) -> std::time::Duration {
        self.created.elapsed()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_prefill_done_for_test(&self, done: u32) {
        self.prefill_done.store(done, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> ChatStreamProgress {
        let (
            phase,
            slot_reason_raw,
            last_slot_reason_raw,
            prefill_total_raw,
            prefill_done_raw,
            cached_tokens_raw,
            own_prefill_us,
            prefill_start,
            turn_start,
            first_token,
            end,
        ) = loop {
            let s1 = self.prefill_pair_seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let phase = self.phase.load(Ordering::Relaxed);
            let slot_reason_raw = self.slot_reason.load(Ordering::Relaxed);
            let last_slot_reason_raw = self.last_slot_reason.load(Ordering::Relaxed);
            let prefill_total_raw = self.prefill_total.load(Ordering::Relaxed);
            let prefill_done_raw = self.prefill_done.load(Ordering::Relaxed);
            let cached_tokens_raw = self.cached_tokens.load(Ordering::Relaxed);
            let own_prefill_us = self.own_prefill_us.load(Ordering::Relaxed);
            let prefill_start = self.prefill_start_us.load(Ordering::Relaxed);
            let turn_start = self.turn_start_us.load(Ordering::Relaxed);
            let first_token = self.first_token_us.load(Ordering::Relaxed);
            let end = self.end_us.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let s2 = self.prefill_pair_seq.load(Ordering::Relaxed);
            if s1 == s2 {
                break (
                    phase,
                    slot_reason_raw,
                    last_slot_reason_raw,
                    prefill_total_raw,
                    prefill_done_raw,
                    cached_tokens_raw,
                    own_prefill_us,
                    prefill_start,
                    turn_start,
                    first_token,
                    end,
                );
            }
            std::hint::spin_loop();
        };
        let slot_reason = if phase == PHASE_SLOT {
            slot_reason_name(slot_reason_raw).map(str::to_owned)
        } else {
            None
        };
        let last_slot_reason = slot_reason_name(last_slot_reason_raw).map(str::to_owned);
        let now_us = self.now_us();
        let known = |v: u32| (v != UNKNOWN).then_some(v);
        let clock_us = if end != UNSET { end } else { now_us };
        let ms = |us: u64| us as f64 / 1000.0;
        let picked_up = self.picked_up_us.load(Ordering::Relaxed);
        let wait_ms = ms(if picked_up != UNSET {
            picked_up
        } else {
            now_us
        });
        let waited = |time: &WaitTime| (picked_up != UNSET).then(|| ms(time.read(now_us)));
        let window_start = if prefill_start != UNSET {
            prefill_start
        } else {
            turn_start
        };
        let prefill_elapsed_ms = (window_start != UNSET).then(|| {
            let end = if first_token != UNSET {
                first_token
            } else {
                clock_us
            };
            ms(end.saturating_sub(window_start))
        });
        let setup_ms = (turn_start != UNSET && prefill_start != UNSET)
            .then(|| ms(prefill_start.saturating_sub(turn_start)));
        let decode_elapsed_ms =
            (first_token != UNSET).then(|| ms(clock_us.saturating_sub(first_token)));
        let first_token_ms = (first_token != UNSET).then(|| ms(first_token));
        let since_done_ms = (end != UNSET).then(|| ms(now_us.saturating_sub(end)));
        let prefill_total = known(prefill_total_raw);
        let prefill_done =
            known(prefill_done_raw).map(|done| prefill_total.map_or(done, |total| done.min(total)));
        let prefill_own_ms = (own_prefill_us > 0).then(|| ms(own_prefill_us));
        ChatStreamProgress {
            phase: match phase {
                PHASE_QUEUED => "queued",
                PHASE_SLOT => "slot",
                PHASE_PREPARE => "prepare",
                PHASE_PREFILL => "prefill",
                PHASE_DECODE => "decode",
                _ => "done",
            }
            .to_string(),
            slot_reason,
            last_slot_reason,
            wait_ms,
            slot_ms: waited(&self.slot),
            prepare_ms: waited(&self.prepare),
            prefill_total,
            prefill_done,
            cached_tokens: known(cached_tokens_raw),
            generated_tokens: (phase >= PHASE_DECODE)
                .then(|| self.generated.load(Ordering::Relaxed)),
            prefill_elapsed_ms,
            prefill_own_ms,
            decode_elapsed_ms,
            first_token_ms,
            setup_ms,
            since_done_ms,
        }
    }
}

thread_local! {
    static TURN_PROGRESS: RefCell<Option<Arc<TurnProgress>>> = const { RefCell::new(None) };
}

mod turn_progress_guard_vis {
    use super::*;

    /// Restores the previously installed turn progress on drop.
    #[must_use]
    pub struct TurnProgressGuard {
        pub(super) previous: Option<Arc<TurnProgress>>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use turn_progress_guard_vis::TurnProgressGuard;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use turn_progress_guard_vis::TurnProgressGuard;

impl Drop for TurnProgressGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        TURN_PROGRESS.with(|slot| *slot.borrow_mut() = previous);
    }
}

/// Install `progress` as this thread's whole-turn progress until the guard
/// drops, and mark the turn as picked up.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn install_turn_progress(progress: Option<Arc<TurnProgress>>) -> TurnProgressGuard {
    install_turn_progress_inner(progress)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn install_turn_progress(progress: Option<Arc<TurnProgress>>) -> TurnProgressGuard {
    install_turn_progress_inner(progress)
}

fn install_turn_progress_inner(progress: Option<Arc<TurnProgress>>) -> TurnProgressGuard {
    if let Some(progress) = &progress {
        progress.begin_turn();
    }
    let previous = TURN_PROGRESS.with(|slot| slot.replace(progress));
    TurnProgressGuard { previous }
}

/// Install `progress` as this thread's progress until the guard drops,
/// without starting its turn: the scheduled lane's prefix prepare, whose
/// family code marks what it restores.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn install_prepare_progress(progress: Option<Arc<TurnProgress>>) -> TurnProgressGuard {
    install_prepare_progress_inner(progress)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn install_prepare_progress(progress: Option<Arc<TurnProgress>>) -> TurnProgressGuard {
    install_prepare_progress_inner(progress)
}

fn install_prepare_progress_inner(progress: Option<Arc<TurnProgress>>) -> TurnProgressGuard {
    let previous = TURN_PROGRESS.with(|slot| slot.replace(progress));
    TurnProgressGuard { previous }
}

/// Run `f` on this thread's whole-turn progress, if one is installed.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn with_turn_progress(f: impl FnOnce(&TurnProgress)) {
    with_turn_progress_inner(f);
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn with_turn_progress(f: impl FnOnce(&TurnProgress)) {
    with_turn_progress_inner(f);
}

fn with_turn_progress_inner(f: impl FnOnce(&TurnProgress)) {
    TURN_PROGRESS.with(|slot| {
        if let Some(progress) = slot.borrow().as_deref() {
            f(progress);
        }
    });
}

#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
#[doc(hidden)]
pub fn turn_progress_installed() -> bool {
    TURN_PROGRESS.with(|slot| slot.borrow().is_some())
}
