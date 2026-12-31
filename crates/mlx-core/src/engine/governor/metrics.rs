//! Splash's serving counters: what held each request before its first
//! token (`TtftPart`, `Engine::holds`, `Engine::holderOf`), the cause of
//! each decode gap past the target (`GapCause`, `Engine::decodeGap`) and
//! the gaps' log-2 histogram (`LatencyHistogram`). Times are seconds on the
//! governor's clock.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::time::Instant;

use crate::engine::latency::LatencyHistogram;
use crate::engine::scheduler::DECODE_GAP_MS;
use crate::transformer::paged_kv_cache_adapter::SeqId;

use super::governor::Governor;

/// Splash `TtftPart`, without `Rest`, which is never accumulated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TtftPart {
    OwnPrefill,
    ClaimWait,
    Decode,
    OtherPrefill,
}

pub const TTFT_PARTS: usize = 4;

/// What one drive pass ran: Splash's command in flight.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassWork {
    /// The requests whose prefill rows ran.
    pub prefill: Vec<SeqId>,
    /// Per-lane prefill durations (seconds) for rows that ran in this pass.
    /// When multiple prefill lanes ran serially in one step, [`Self::split_holds`]
    /// and [`Self::prefill_beside`] charge each lane only its own duration as
    /// `OwnPrefill` and attribute sibling prefill time to `OtherPrefill`.
    pub prefill_lane_seconds: Vec<(SeqId, f64)>,
    /// Decode rows ran, or a whole turn.
    pub decode: bool,
    /// The step's prefill-phase wall.
    pub prefill_seconds: f64,
    /// The step's decode-phase wall.
    pub decode_seconds: f64,
}

impl PassWork {
    /// Splash `Engine::holderOf`: the request's own prefill, then its
    /// claim's wait, then the command's kind; `None` is Rest.
    pub fn holder_of(&self, request: Option<SeqId>, claim_waits: bool) -> Option<TtftPart> {
        if request.is_some_and(|id| self.prefill.contains(&id)) {
            return Some(TtftPart::OwnPrefill);
        }
        if claim_waits {
            return Some(TtftPart::ClaimWait);
        }
        if self.decode {
            return Some(TtftPart::Decode);
        }
        (!self.prefill.is_empty()).then_some(TtftPart::OtherPrefill)
    }

    fn split_prefill_phase(
        &self,
        prefill_part_s: f64,
        request: Option<SeqId>,
        claim_waits: bool,
    ) -> [(f64, Option<TtftPart>); 2] {
        let peer_part = if claim_waits {
            Some(TtftPart::ClaimWait)
        } else {
            Some(TtftPart::OtherPrefill)
        };
        let Some(id) = request.filter(|id| self.prefill.contains(id)) else {
            return [(prefill_part_s, peer_part), (0.0, None)];
        };
        let mut own_raw = 0.0;
        let mut other_raw = 0.0;
        for &(seq_id, secs) in &self.prefill_lane_seconds {
            if !secs.is_finite() || secs <= 0.0 {
                continue;
            }
            if seq_id == id {
                own_raw += secs;
            } else {
                other_raw += secs;
            }
        }
        let sum_raw = own_raw + other_raw;
        if other_raw > 0.0 && sum_raw > 0.0 {
            let own_s = prefill_part_s * (own_raw / sum_raw);
            let other_s = (prefill_part_s - own_s).max(0.0);
            let own_entry = if own_s > 0.0 {
                (own_s, Some(TtftPart::OwnPrefill))
            } else {
                (0.0, None)
            };
            let other_entry = if other_s > 0.0 {
                (other_s, peer_part)
            } else {
                (0.0, None)
            };
            return [own_entry, other_entry];
        }
        [(prefill_part_s, Some(TtftPart::OwnPrefill)), (0.0, None)]
    }

    /// Split `seconds` into up to three `(duration, part)` attributions for
    /// `request` (`claim_waits` when the request's ledger claim waited).
    ///
    /// - When a single pass ran both a decode phase and a prefill phase with
    ///   positive measured walls, the pass is attributed in execution order:
    ///   slot 0 is the decode sub-interval, and slots 1..=2 are the prefill
    ///   sub-interval, conserving `seconds` (scaling proportionally if
    ///   `decode_seconds + prefill_seconds > seconds`, and folding any
    ///   overhead remainder into the longer phase).
    /// - When multiple prefill lanes ran serially with per-lane durations in
    ///   [`Self::prefill_lane_seconds`], each participating lane's prefill
    ///   phase splits into its own share (`OwnPrefill`) and its siblings'
    ///   share (`OtherPrefill` or `ClaimWait`).
    /// - Otherwise all `seconds` go to [`Self::holder_of`].
    pub fn split_holds(
        &self,
        seconds: f64,
        request: Option<SeqId>,
        claim_waits: bool,
    ) -> [(f64, Option<TtftPart>); 3] {
        let total = if seconds.is_finite() {
            seconds.max(0.0)
        } else {
            0.0
        };
        let decode_s = if self.decode_seconds.is_finite() {
            self.decode_seconds.max(0.0)
        } else {
            0.0
        };
        let prefill_s = if self.prefill_seconds.is_finite() {
            self.prefill_seconds.max(0.0)
        } else {
            0.0
        };
        if self.decode && !self.prefill.is_empty() && prefill_s > 0.0 && total > 0.0 {
            let measured = decode_s + prefill_s;
            let (decode_part_s, prefill_part_s) = if measured > total {
                let d = total * (decode_s / measured);
                (d, (total - d).max(0.0))
            } else if prefill_s >= decode_s {
                (decode_s, (total - decode_s).max(0.0))
            } else {
                ((total - prefill_s).max(0.0), prefill_s)
            };
            let decode_part = if claim_waits {
                Some(TtftPart::ClaimWait)
            } else {
                Some(TtftPart::Decode)
            };
            let [p0, p1] = self.split_prefill_phase(prefill_part_s, request, claim_waits);
            return [(decode_part_s, decode_part), p0, p1];
        }
        if !self.decode
            && !self.prefill.is_empty()
            && total > 0.0
            && request.is_some_and(|id| self.prefill.contains(&id))
        {
            let [p0, p1] = self.split_prefill_phase(total, request, claim_waits);
            return [p0, p1, (0.0, None)];
        }
        [
            (total, self.holder_of(request, claim_waits)),
            (0.0, None),
            (0.0, None),
        ]
    }

    /// The prefill units' time `lane` waited through without a row in them
    /// (Splash's batch completion adds a prefill command's wall to every
    /// lane outside it; for multi-lane serial prefill, sibling lanes'
    /// portion of `prefill_seconds` counts beside `lane`).
    pub fn prefill_beside(&self, lane: SeqId) -> f64 {
        let prefill_s = if self.prefill_seconds.is_finite() {
            self.prefill_seconds.max(0.0)
        } else {
            0.0
        };
        if !self.prefill.contains(&lane) {
            return prefill_s;
        }
        let mut own_raw = 0.0;
        let mut other_raw = 0.0;
        for &(seq_id, secs) in &self.prefill_lane_seconds {
            if !secs.is_finite() || secs <= 0.0 {
                continue;
            }
            if seq_id == lane {
                own_raw += secs;
            } else {
                other_raw += secs;
            }
        }
        let sum_raw = own_raw + other_raw;
        if other_raw > 0.0 && sum_raw > 0.0 {
            prefill_s * (other_raw / sum_raw)
        } else {
            0.0
        }
    }
}

/// Seconds by [`TtftPart`].
pub type TtftParts = [f64; TTFT_PARTS];

/// A request's time before its first tokens (Splash `Request::held`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TtftClock {
    pub held: TtftParts,
    sent: bool,
}

impl TtftClock {
    /// A clock that starts with what held the request while it queued.
    pub fn queued(held: TtftParts) -> Self {
        Self { held, sent: false }
    }

    pub fn hold(&mut self, seconds: f64, part: Option<TtftPart>) {
        if !self.sent
            && let Some(part) = part
        {
            self.held[part as usize] += seconds.max(0.0);
        }
    }

    /// The first tokens went out (Splash `Engine::firstTokens`): the parts,
    /// once.
    pub fn first_tokens(&mut self) -> Option<TtftParts> {
        (!std::mem::replace(&mut self.sent, true)).then_some(self.held)
    }
}

/// What held the requests that have no claim and no row yet (queued
/// commands: Decode, OtherPrefill or Rest), summed since the model thread
/// started. A queued request's parts are the difference between now and
/// its arrival's mark.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timeline {
    held: TtftParts,
}

impl Timeline {
    pub fn hold(&mut self, seconds: f64, part: Option<TtftPart>) {
        if let Some(part) = part {
            self.held[part as usize] += seconds.max(0.0);
        }
    }

    pub fn since(&self, mark: &Timeline) -> TtftParts {
        std::array::from_fn(|part| (self.held[part] - mark.held[part]).max(0.0))
    }
}

/// Splash `GapCause`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GapCause {
    PrefillUnit,
    ClaimWait,
    SsdRead,
    PoolRelease,
    Replan,
    Other,
}

pub const GAP_CAUSES: usize = 6;

/// A gap between two token events of a lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gap {
    pub seconds: f64,
    /// Past the target: the first cause that held in it.
    pub cause: Option<GapCause>,
    pub prefill_seconds: f64,
}

/// A lane's last token event and what happened since (Splash
/// `Request::gapSince`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GapClock {
    last_token: Option<f64>,
    prefill_seconds: f64,
    claim_waited: bool,
    ssd_read: bool,
    pool_releases: u64,
    replans: u64,
}

impl GapClock {
    /// Prefill units ran for `prefill_seconds`, or the lane's claim waited.
    pub fn worked(&mut self, prefill_seconds: f64, claim_waited: bool) {
        self.prefill_seconds += prefill_seconds.max(0.0);
        self.claim_waited |= claim_waited;
    }

    /// The prefill units' time since the last token event.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn prefill_seconds(&self) -> f64 {
        self.prefill_seconds
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    /// A cold-tier restore poll ran.
    pub fn read_ssd(&mut self) {
        self.ssd_read = true;
    }

    /// Splash `Engine::decodeGap`: a token event at `now`. The gap since the
    /// lane's last one, past the target with the first cause that held in
    /// it, in Splash's order.
    ///
    /// A gap is attributed to [`GapCause::PrefillUnit`] only when prefill
    /// accounted for a meaningful share of the gap (at least half the gap, or
    /// at least a quarter of the gap when subtracting prefill brings the rest
    /// within the `DECODE_GAP_MS` target). This prevents a tiny incidental
    /// prefill (e.g. 36 ms) from absorbing an unrelated GPU/WDDM/graph-capture
    /// stall.
    pub fn token(&mut self, now: f64, pool_releases: u64, replans: u64) -> Option<Gap> {
        let since = *self;
        *self = Self {
            last_token: Some(now),
            pool_releases,
            replans,
            ..Self::default()
        };
        let last = since.last_token?;
        let seconds = (now - last).max(0.0);
        let target_s = DECODE_GAP_MS / 1000.0;
        let prefill_caused = since.prefill_seconds > 0.0
            && (since.prefill_seconds >= seconds * 0.5
                || (since.prefill_seconds >= seconds * 0.25
                    && seconds - since.prefill_seconds <= target_s));
        let first = if prefill_caused {
            GapCause::PrefillUnit
        } else if since.claim_waited {
            GapCause::ClaimWait
        } else if since.ssd_read {
            GapCause::SsdRead
        } else if pool_releases != since.pool_releases {
            GapCause::PoolRelease
        } else if replans != since.replans {
            GapCause::Replan
        } else {
            GapCause::Other
        };
        let cause = (seconds * 1000.0 > DECODE_GAP_MS).then_some(first);
        Some(Gap {
            seconds,
            cause,
            prefill_seconds: if cause == Some(GapCause::PrefillUnit) {
                since.prefill_seconds
            } else {
                0.0
            },
        })
    }
}

/// The process's counters the model threads add to.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metrics {
    pub ttft_parts: TtftParts,
    pub gaps: [u64; GAP_CAUSES],
    pub gap_seconds: [f64; GAP_CAUSES],
    /// Of the gaps a prefill unit caused, those units' time.
    pub gap_prefill_seconds: f64,
    pub gap_histogram: LatencyHistogram,
    pub resource_timeouts: u64,
    pub capacity_exhausted: u64,
}

impl Metrics {
    pub fn first_tokens(&mut self, parts: &TtftParts) {
        for (sum, part) in self.ttft_parts.iter_mut().zip(parts) {
            *sum += part;
        }
    }

    pub fn gap(&mut self, gap: &Gap) {
        self.gap_histogram.add(gap.seconds);
        if let Some(cause) = gap.cause {
            self.gaps[cause as usize] += 1;
            self.gap_seconds[cause as usize] += gap.seconds;
            self.gap_prefill_seconds += gap.prefill_seconds;
        }
    }
}

/// A whole turn the model thread runs: when its command arrived, when its
/// first token went out, and its decode gaps.
pub struct WholeTurn {
    pub enqueued_at: Instant,
    pub first_token: Option<Instant>,
    /// Seconds its claim waited before its first token.
    claim_wait: f64,
    gap: GapClock,
}

thread_local! {
    static WHOLE_TURN: RefCell<Option<WholeTurn>> = const { RefCell::new(None) };
}

/// While one lives, this thread runs one whole turn that arrived at
/// `enqueued_at`.
pub struct WholeTurnScope {
    _thread: PhantomData<*const ()>,
}

impl WholeTurnScope {
    pub fn enter(enqueued_at: Instant) -> Self {
        WHOLE_TURN.with(|turn| {
            *turn.borrow_mut() = Some(WholeTurn {
                enqueued_at,
                first_token: None,
                claim_wait: 0.0,
                gap: GapClock::default(),
            });
        });
        Self {
            _thread: PhantomData,
        }
    }

    /// The turn's first token, when one went out, and the seconds its
    /// claim waited before it.
    pub fn finish(self) -> Option<(Instant, f64)> {
        WHOLE_TURN.with(|turn| {
            turn.borrow_mut()
                .take()
                .and_then(|turn| turn.first_token.map(|first| (first, turn.claim_wait)))
        })
    }
}

impl Drop for WholeTurnScope {
    fn drop(&mut self) {
        WHOLE_TURN.with(|turn| turn.borrow_mut().take());
    }
}

/// The arrival of the whole turn this thread runs: its TTFT starts there.
pub fn whole_turn_enqueued_at() -> Option<Instant> {
    WHOLE_TURN.with(|turn| turn.borrow().as_ref().map(|turn| turn.enqueued_at))
}

pub fn whole_turn_first_token(at: Instant) {
    WHOLE_TURN.with(|turn| {
        if let Some(turn) = turn.borrow_mut().as_mut() {
            turn.first_token.get_or_insert(at);
        }
    });
}

/// The whole turn's claim waited `seconds` for memory.
pub fn whole_turn_claim_waited(seconds: f64) {
    WHOLE_TURN.with(|turn| {
        if let Some(turn) = turn.borrow_mut().as_mut() {
            turn.gap.worked(0.0, true);
            if turn.first_token.is_none() {
                turn.claim_wait += seconds;
            }
        }
    });
}

/// A whole turn's TTFT (Splash `holderOf` over a turn alone on its model):
/// what held it while it queued, then its claim's waits, then its own
/// prefill for the rest of the `run` seconds to its first token.
pub fn whole_turn_ttft(queued: TtftParts, run: f64, claim_wait: f64) -> TtftClock {
    let claim_wait = claim_wait.min(run);
    let mut clock = TtftClock::queued(queued);
    clock.hold(claim_wait, Some(TtftPart::ClaimWait));
    clock.hold(run - claim_wait, Some(TtftPart::OwnPrefill));
    clock
}

/// A decode step of the whole turn this thread runs: a token event.
pub fn whole_turn_token(governor: &Governor) {
    let now = governor.now();
    let releases = governor.pool_releases();
    let gap = WHOLE_TURN.with(|turn| {
        turn.borrow_mut()
            .as_mut()
            .and_then(|turn| turn.gap.token(now, releases, 0))
    });
    if let Some(gap) = gap {
        governor.decode_gap(&gap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gap_clock_does_not_misattribute_tiny_prefill_inside_large_stall() {
        let mut clock = GapClock::default();
        assert_eq!(clock.token(10.0, 0, 0), None);

        // 36 ms prefill inside a 1,500 ms stall must report `Other`, not `PrefillUnit`.
        clock.worked(0.036, false);
        let stall = clock.token(11.5, 0, 0).expect("a 1500 ms gap");
        assert_eq!(stall.cause, Some(GapCause::Other), "{stall:?}");
        assert_eq!(stall.prefill_seconds, 0.0);

        // 36 ms prefill inside a 720 ms CUDA-graph re-capture stall also reports `Other`.
        clock.worked(0.036, false);
        let recapture = clock.token(12.22, 0, 0).expect("a 720 ms gap");
        assert_eq!(recapture.cause, Some(GapCause::Other), "{recapture:?}");
        assert_eq!(recapture.prefill_seconds, 0.0);

        // When another real cause happened alongside a tiny prefill, fall through in Splash's order.
        clock.worked(0.036, false);
        let replan = clock.token(13.72, 0, 1).expect("a 1500 ms replan gap");
        assert_eq!(replan.cause, Some(GapCause::Replan), "{replan:?}");
        assert_eq!(replan.prefill_seconds, 0.0);

        // 600 ms prefill inside an 800 ms gap reports `PrefillUnit` with its prefill wall.
        clock.worked(0.600, false);
        let prefill_dom = clock.token(14.52, 0, 1).expect("an 800 ms gap");
        assert_eq!(
            prefill_dom.cause,
            Some(GapCause::PrefillUnit),
            "{prefill_dom:?}"
        );
        assert!((prefill_dom.prefill_seconds - 0.600).abs() < 1e-12);

        // 200 ms prefill pushing a 600 ms gap past the 500 ms target still reports `PrefillUnit`.
        clock.worked(0.200, false);
        let pushed_over = clock.token(15.12, 0, 2).expect("a 600 ms gap");
        assert_eq!(
            pushed_over.cause,
            Some(GapCause::PrefillUnit),
            "{pushed_over:?}"
        );
        assert!((pushed_over.prefill_seconds - 0.200).abs() < 1e-12);
    }
}
