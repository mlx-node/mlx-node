//! The DFlash2 draft's cycle on one sequence (Splash `DFlashDraft`): the
//! draft proposes its whole block, one row-exact `verify_chunk` runs the
//! anchor and the first `rows - 1` proposals, the engine's rule
//! (`accept_dspark_proposal`) accepts, and the commit keeps the accepted
//! rows in the target and appends their taps to the draft's context.
//! Greedy text equals the target's own: every verify row carries the bits
//! of the one-row step at its position.
use super::*;
use crate::engine::backend::{
    DeviceSparseRows, DsparkProposal, DsparkStepper, DsparkTreeGreedyResult, DsparkVerifyOutput,
};
use crate::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledProposalRequest};
use crate::engine::params::ChatParams;
use crate::engine::verification_budget::choose_verification_lengths;
use crate::models::qwen3_5::dflash2::{
    DFLASH2_DRAFT_PROPOSALS, DFlash2AppendRollback, DFlash2BatchProposalLane, DFlash2ContextCache,
    DFlash2Model, DRAFT_ARCHIVE_CAP, DRAFT_RING_GUARD_SLOTS, DraftKvArchive, SelectorPath,
    load_dflash2, read_dflash2_config,
};
use crate::models::qwen3_5::verify_tree::{
    BudgetLabel, LookupAcceptance, LookupAgreement, LookupIndex, TreeCostModel, VerifyBudget,
    logit_f64,
};
use crate::sampling::{SparseDistribution, is_greedy_temperature};
use crate::transformer::paged_kv_cache_adapter::SeqId;
use std::path::Path;
use std::time::Instant;

pub mod cost_model;
mod tree_cuda;
pub mod tree_metal;
pub mod tree_metal_lanes;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use tree_cuda::plan_solo_chain32;

/// Staged adopted pre-RoPE [`DraftKvArchive`] rescued during
/// `prime_prefix_state_inner` and awaiting attachment in `begin_draft_turn`,
/// `draft_stepper`, or `stream_prefill_taps_to_draft_archive`.
struct StagedAdoptedArchive {
    archive: DraftKvArchive,
    cached_len: usize,
    cache_salt: u64,
    staged_gen: u64,
}

/// Choose which staged adopted archives and idle lane archives to evict to stay
/// within `max_idle_archives`: preserves freshly staged entries awaiting
/// `begin_draft_turn` / `draft_stepper`, caps excess staged entries to the
/// `max_idle_archives` newest (prioritizing open/active turns), and trims idle
/// lane archives to the remaining budget oldest-first.
fn select_idle_archive_evictions(
    staged: &[(SeqId, u64, bool, bool)],
    idle_lanes: &[(SeqId, u64)],
    max_idle_archives: usize,
) -> (Vec<SeqId>, Vec<SeqId>) {
    let mut evict_staged = Vec::new();
    let mut staged_idle_count = 0usize;
    if staged.len() > max_idle_archives {
        let mut ranked: Vec<(bool, u64, SeqId, bool)> = staged
            .iter()
            .map(|&(seq, staged_gen, is_open, is_active)| (is_open, staged_gen, seq, is_active))
            .collect();
        ranked.sort_unstable();
        let drop_staged = ranked.len() - max_idle_archives;
        for &(_, _, victim_seq, _) in &ranked[..drop_staged] {
            evict_staged.push(victim_seq);
        }
        for &(_, _, _, is_active) in &ranked[drop_staged..] {
            if !is_active {
                staged_idle_count += 1;
            }
        }
    } else {
        for &(_, _, _, is_active) in staged {
            if !is_active {
                staged_idle_count += 1;
            }
        }
    }

    let lane_budget = max_idle_archives.saturating_sub(staged_idle_count);
    let mut evict_lanes = Vec::new();
    if idle_lanes.len() > lane_budget {
        let mut ranked: Vec<(u64, SeqId)> = idle_lanes
            .iter()
            .map(|&(seq, last_used_gen)| (last_used_gen, seq))
            .collect();
        ranked.sort_unstable();
        let drop_lanes = ranked.len() - lane_budget;
        for &(_, victim_seq) in &ranked[..drop_lanes] {
            evict_lanes.push(victim_seq);
        }
    }
    (evict_staged, evict_lanes)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn select_idle_archive_evictions_for_test(
    staged: &[(SeqId, u64, bool, bool)],
    idle_lanes: &[(SeqId, u64)],
    max_idle_archives: usize,
) -> (Vec<SeqId>, Vec<SeqId>) {
    select_idle_archive_evictions(staged, idle_lanes, max_idle_archives)
}

use cost_model::{SpeculativeHysteresis, WaveCostModel, WaveLaneSpec};

/// Rows one verify takes: the anchor and up to seven proposals (`M = 8`).
pub const DRAFT_VERIFY_ROWS: usize = 8;

/// Cost of a verify by its rows (index = rows; one row = the plain step) and
/// of a proposal with its commit. Only their ratios enter the rule.
/// `VERIFY_COST[1..=4]` are measured single-lane timings; `[5..=8]` follow the
/// analytical coupon-collector prior and are refined online by `WaveCostModel`.
pub const VERIFY_COST: [f64; DRAFT_VERIFY_ROWS + 1] = [
    0.0, 19.293, 25.046, 30.894, 37.861, 43.534, 49.287, 54.929, 60.461,
];
const PROPOSE_COST: f64 = 4.593 + 0.446;
/// More than one row must give this many times the plain step's tokens per
/// cost (the engine's own margin).
const MINIMUM_SPEEDUP: f64 = 1.05;
/// The kept rate of each proposal position a drafted turn starts from.
pub const KEPT_PRIOR: [f64; DRAFT_VERIFY_ROWS - 1] =
    [0.981, 0.952, 0.941, 0.930, 0.920, 0.910, 0.900];
const KEPT_ALPHA: f64 = 0.12;
const CONFIDENCE_WEIGHT: f64 = 0.25;
/// Number of consecutive unobserved 1-row AR cycles (`offer_count(..., 0)`)
/// before gently relaxing `kept` back toward [`KEPT_PRIOR`] so a lane that
/// legitimately dropped to AR during a high-entropy span probes speculation
/// again once entropy drops.
pub const AR_RECOVERY_STREAK: usize = 8;
/// Upward blend weight toward [`KEPT_PRIOR`] when an AR recovery probe fires.
pub(super) const AR_RECOVERY_BLEND: f64 = 0.45;
/// Minimum SAM suffix match length to unconditionally emit SAM on a greedy
/// `c>=2` lane (and skip `propose_with_batched` when all active lanes qualify).
const SAM_BATCH_GREEDY_STRONG_MATCH: usize = 12;
/// Minimum SAM suffix match length on a greedy `c>=2` lane to override DFlash2
/// when SAM's first continuation token agrees with DFlash2's first draft token.
const SAM_BATCH_GREEDY_AGREE_MATCH: usize = 6;
/// Minimum SAM suffix match length for exact point-mass SAM on a sampled
/// (`!greedy`) `c>=2` lane (`candidate_ids = [t_sam], candidate_probs = [1.0]`).
const SAM_BATCH_SAMPLED_STRONG_MATCH: usize = 16;
/// Minimum continuation tokens strictly after a SAM match to propose via SAM.
const SAM_BATCH_MIN_AVAILABLE: usize = 2;

/// What a drafted cycle offered after `anchor`.
#[derive(Clone, Debug, PartialEq)]
enum OfferPayload {
    /// Host token ids proposed after `anchor` (adaptive & host-walk lanes).
    Block(Vec<u32>),
    /// Count of draft proposals verified lazily on device (fixed-depth device
    /// lanes, labeled from committed `keep = history.len() - row` with zero
    /// GPU readbacks).
    Count(usize),
}

/// The block a drafted cycle proposed: the anchor's row, the anchor, and
/// either the first proposal ids or their offered count.
#[derive(Clone, Debug, PartialEq)]
struct Offer {
    row: usize,
    anchor: u32,
    payload: OfferPayload,
}

/// What a drafted turn's cycles kept: per proposal position, a moving rate
/// of the target keeping that proposal when it kept the ones before.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftRecord {
    kept: [f64; DRAFT_VERIFY_ROWS - 1],
    last: Option<Offer>,
    zero_draft_streak: usize,
}

impl DraftRecord {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            kept: KEPT_PRIOR,
            last: None,
            zero_draft_streak: 0,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn with_kept(kept: [f64; DRAFT_VERIFY_ROWS - 1]) -> Self {
        Self {
            kept,
            last: None,
            zero_draft_streak: 0,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn kept(&self) -> [f64; DRAFT_VERIFY_ROWS - 1] {
        self.kept
    }

    /// The cycle at `row` proposed `block` after `anchor`.
    pub fn offer(&mut self, row: usize, anchor: u32, block: &[u32]) {
        self.zero_draft_streak = 0;
        self.last = Some(Offer {
            row,
            anchor,
            payload: OfferPayload::Block(block.iter().copied().take(self.kept.len()).collect()),
        });
    }

    /// The cycle at `row` offered `offered_drafts` lazy device or sampled
    /// drafts after `anchor` (labeled from committed `keep = history.len() - row`
    /// with zero GPU readbacks and without exact-equality scoring on independent
    /// stochastic bonus/AR draws).
    ///
    /// When `offered_drafts == 0` (1-row AR), leaves `self.last = None` so
    /// `observe()` never records a draft rejection, and tracks consecutive AR
    /// cycles to gently relax depressed `kept` rates toward [`KEPT_PRIOR`]
    /// after [`AR_RECOVERY_STREAK`] cycles so lanes automatically recover
    /// speculation when entropy drops.
    pub fn offer_count(&mut self, row: usize, anchor: u32, offered_drafts: usize) {
        let count = offered_drafts.min(self.kept.len());
        if count > 0 {
            self.zero_draft_streak = 0;
            self.last = Some(Offer {
                row,
                anchor,
                payload: OfferPayload::Count(count),
            });
        } else {
            self.last = None;
            self.zero_draft_streak = self.zero_draft_streak.saturating_add(1);
            if self.zero_draft_streak >= AR_RECOVERY_STREAK {
                self.zero_draft_streak = 0;
                for (rate, &prior) in self.kept.iter_mut().zip(KEPT_PRIOR.iter()) {
                    let relaxed = (1.0 - AR_RECOVERY_BLEND) * *rate + AR_RECOVERY_BLEND * prior;
                    *rate = rate.max(relaxed);
                }
            }
        }
    }

    /// The last offer's labels, read when the next cycle starts: `history`
    /// holds the rows its verify kept and `anchor` is the token the target
    /// picked after them. A proposal equal to the target's pick is kept;
    /// the first one that is not is refused; later ones are unknown.
    pub fn observe(&mut self, history: &[u32], anchor: u32) {
        let Some(offer) = self.last.take() else {
            return;
        };
        if history.get(offer.row) != Some(&offer.anchor)
            || history.len() > offer.row + DRAFT_VERIFY_ROWS
        {
            return;
        }
        match offer.payload {
            OfferPayload::Block(block) => {
                let known = history.len() - offer.row;
                let matched = block
                    .iter()
                    .zip(
                        history[offer.row + 1..]
                            .iter()
                            .chain(std::iter::once(&anchor)),
                    )
                    .take_while(|(proposed, picked)| proposed == picked)
                    .count();
                for (position, rate) in self.kept.iter_mut().enumerate() {
                    let label = if position < matched {
                        1.0
                    } else if position < known {
                        0.0
                    } else {
                        break;
                    };
                    *rate = (1.0 - KEPT_ALPHA) * *rate + KEPT_ALPHA * label;
                    if position >= matched {
                        break;
                    }
                }
            }
            OfferPayload::Count(offered) => {
                let offered = offered.min(self.kept.len());
                let keep = history.len() - offer.row;
                if offered == 0 || keep == 0 || keep > 1 + offered {
                    return;
                }
                let accepted = keep - 1;
                for (position, rate) in self.kept.iter_mut().take(offered).enumerate() {
                    let label = if position < accepted { 1.0 } else { 0.0 };
                    *rate = (1.0 - KEPT_ALPHA) * *rate + KEPT_ALPHA * label;
                    if position >= accepted {
                        break;
                    }
                }
            }
        }
    }
}

/// Previous multi-lane SAM lookup proposal recorded on [`DraftLane`] for online
/// calibration via [`LookupAcceptance::observe`] when the next cycle's committed
/// history arrives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LastLookupOffer {
    pub position: usize,
    pub anchor: u32,
    pub match_len: usize,
    pub sampled: bool,
    pub agreements: Vec<LookupAgreement>,
    pub tokens: Vec<u32>,
}

/// Per-lane SAM lookup hit queried at the start of a multi-lane draft wave.
#[derive(Clone, Debug, Default)]
struct LaneSamHit {
    match_len: usize,
    tokens: Vec<u32>,
}

/// Observe a previous cycle's multi-lane SAM lookup offer against the target's
/// newly committed `(history, anchor)` and fold the exact conditional outcome
/// into `acceptance`.
pub fn observe_lookup_offer(
    acceptance: &mut LookupAcceptance,
    offer: &LastLookupOffer,
    history: &[u32],
    anchor: u32,
) {
    if offer.match_len < LookupIndex::MIN_MATCH
        || offer.tokens.is_empty()
        || offer.agreements.len() != offer.tokens.len()
        || history.get(offer.position) != Some(&offer.anchor)
        || history.len() <= offer.position
        || history.len() > offer.position + DRAFT_VERIFY_ROWS
    {
        return;
    }
    let accepted = if offer.sampled {
        let kept_drafts = (history.len() - offer.position - 1).min(offer.tokens.len());
        offer.tokens[..kept_drafts]
            .iter()
            .zip(&history[offer.position + 1..])
            .take_while(|(proposed, committed)| proposed == committed)
            .count()
    } else {
        offer
            .tokens
            .iter()
            .zip(
                history[offer.position + 1..]
                    .iter()
                    .chain(std::iter::once(&anchor)),
            )
            .take_while(|(proposed, picked)| proposed == picked)
            .count()
    };
    acceptance.observe(offer.sampled, offer.match_len, &offer.agreements, accepted);
}

/// Select the stronger coherent single chain between a lane's DFlash2 `kept`
/// record and its calibrated SAM lookup chain over `0..cap`, never mixing
/// per-depth maxima from two different draft chains.
pub fn boost_kept_with_sam(
    kept: [f64; DRAFT_VERIFY_ROWS - 1],
    match_len: usize,
    sam_tokens_len: usize,
    cap: usize,
    sampled: bool,
    acceptance: &LookupAcceptance,
) -> [f64; DRAFT_VERIFY_ROWS - 1] {
    let eff_cap = cap.min(DRAFT_VERIFY_ROWS - 1);
    if match_len < LookupIndex::MIN_MATCH || sam_tokens_len == 0 || eff_cap == 0 {
        return kept;
    }
    let max_d = sam_tokens_len.min(eff_cap);
    let mut sam_chain = [0.0f64; DRAFT_VERIFY_ROWS - 1];
    for (d, slot) in sam_chain.iter_mut().take(max_d).enumerate() {
        *slot = f64::from(acceptance.rate(sampled, match_len, d, LookupAgreement::Unknown));
    }
    // Sampled Branch A SAM requires `sam_p0 > kept[0]`; never substitute a
    // sampled SAM chain that `branch_a_sam_take` cannot actually execute.
    if sampled && sam_chain[0] <= kept[0] {
        return kept;
    }
    let dflash_expected = expected_chain_tokens(&kept[..eff_cap]);
    let sam_expected = expected_chain_tokens(&sam_chain[..max_d]);
    if sam_expected > dflash_expected {
        sam_chain
    } else {
        kept
    }
}

/// Per-lane inputs for evaluating whether a CPU-only SAM wave beats AR when
/// GPU-charged pre-propose planning (`propose_ms > 0`) returned `[1; n]`.
pub struct CpuSamLanePlan<'a> {
    pub kept: [f64; DRAFT_VERIFY_ROWS - 1],
    pub sam_tokens: &'a [u32],
    pub match_len: usize,
    pub cap: usize,
    pub adaptive: bool,
    pub greedy: bool,
    pub acceptance: &'a LookupAcceptance,
}

/// Plan a pure CPU-only SAM wave (`propose_ms = 0.0`) after GPU-charged
/// planning returned `[1; n]`: each lane is capped at its largest
/// `branch_a_sam_take`-executable draft length while ineligible lanes stay
/// pinned at 1-row AR (`cap = 0`) so one ineligible lane never cancels a
/// profitable peer's CPU-only SAM and DFlash2 is never launched.
///
/// Returns `Some(rows)` only when at least one lane drafts (`r > 1`) AND every
/// drafting lane is guaranteed to be resolved by [`branch_a_sam_take`] on CPU.
pub fn plan_cpu_only_sam_rows(
    cost_model: &WaveCostModel,
    lanes: &[CpuSamLanePlan<'_>],
    max_ctx_len: usize,
    vocab_size: usize,
) -> Option<Vec<usize>> {
    if lanes.is_empty() {
        return None;
    }
    let mut exec_caps: Vec<usize> = lanes
        .iter()
        .map(|lane| {
            let max_k = lane.cap.min(DRAFT_VERIFY_ROWS - 1);
            (1..=max_k)
                .rev()
                .find_map(|k| {
                    branch_a_sam_take(
                        lane.greedy,
                        &lane.kept,
                        lane.sam_tokens,
                        lane.match_len,
                        k,
                        vocab_size,
                        lane.acceptance,
                    )
                })
                .unwrap_or(0)
        })
        .collect();

    loop {
        if exec_caps.iter().all(|&c| c == 0) {
            return None;
        }
        let specs: Vec<WaveLaneSpec<'_>> = lanes
            .iter()
            .zip(&exec_caps)
            .map(|(lane, &cap)| {
                if cap > 0 {
                    let mut sam_chain = [0.0f64; DRAFT_VERIFY_ROWS - 1];
                    for (d, slot) in sam_chain.iter_mut().take(cap).enumerate() {
                        *slot = f64::from(lane.acceptance.rate(
                            !lane.greedy,
                            lane.match_len,
                            d,
                            LookupAgreement::Unknown,
                        ));
                    }
                    WaveLaneSpec {
                        kept: sam_chain,
                        confidence: None,
                        cap,
                        adaptive: lane.adaptive,
                    }
                } else {
                    WaveLaneSpec {
                        kept: [0.0; DRAFT_VERIFY_ROWS - 1],
                        confidence: None,
                        cap: 0,
                        adaptive: lane.adaptive,
                    }
                }
            })
            .collect();
        let rows = cost_model.select_wave_rows_sunk_for_ctx(&specs, max_ctx_len);
        if rows.is_empty() || rows.iter().all(|&r| r <= 1) {
            return None;
        }
        let mut pinned_any = false;
        for (i, (lane, &r)) in lanes.iter().zip(&rows).enumerate() {
            let draft_cap = r.saturating_sub(1).min(lane.cap);
            if draft_cap > 0
                && branch_a_sam_take(
                    lane.greedy,
                    &lane.kept,
                    lane.sam_tokens,
                    lane.match_len,
                    draft_cap,
                    vocab_size,
                    lane.acceptance,
                )
                .is_none()
            {
                exec_caps[i] = (1..draft_cap)
                    .rev()
                    .find(|&k| {
                        branch_a_sam_take(
                            lane.greedy,
                            &lane.kept,
                            lane.sam_tokens,
                            lane.match_len,
                            k,
                            vocab_size,
                            lane.acceptance,
                        )
                        .is_some()
                    })
                    .unwrap_or(0);
                pinned_any = true;
            }
        }
        if !pinned_any {
            return Some(rows);
        }
    }
}

#[inline]
fn expected_chain_tokens(probs: &[f64]) -> f64 {
    let mut prod = 1.0f64;
    let mut sum = 0.0f64;
    for &p in probs {
        prod *= p.clamp(0.0, 1.0);
        sum += prod;
    }
    sum
}

/// Decide whether Branch A (fixed-depth greedy or sampled `temp > 0`) should
/// resolve a lane directly on CPU via SAM (`Some(take)`) instead of invoking
/// DFlash2 on GPU (`None`).
pub fn branch_a_sam_take(
    greedy: bool,
    kept: &[f64; DRAFT_VERIFY_ROWS - 1],
    sam_tokens: &[u32],
    match_len: usize,
    lane_draft_cap: usize,
    vocab_size: usize,
    acceptance: &LookupAcceptance,
) -> Option<usize> {
    if lane_draft_cap == 0 || match_len < LookupIndex::MIN_MATCH || sam_tokens.is_empty() {
        return None;
    }
    let cap = lane_draft_cap.min(DRAFT_VERIFY_ROWS - 1);
    if greedy {
        let take = sam_tokens.len().min(cap);
        if take == 0
            || !sam_tokens[..take]
                .iter()
                .all(|&t| (t as usize) < vocab_size)
        {
            return None;
        }
        let sam_probs: Vec<f64> = (0..take)
            .map(|d| f64::from(acceptance.rate(false, match_len, d, LookupAgreement::Unknown)))
            .collect();
        let sam_expected = expected_chain_tokens(&sam_probs);
        let dflash_expected = expected_chain_tokens(&kept[..cap]);
        let sam_p0 = sam_probs[0];
        if sam_expected > dflash_expected
            || (sam_tokens.len() >= cap && match_len >= 8 && sam_p0 >= 0.80)
        {
            Some(take)
        } else {
            None
        }
    } else {
        if sam_tokens.len() < cap || !sam_tokens[..cap].iter().all(|&t| (t as usize) < vocab_size) {
            return None;
        }
        let sam_p0 = f64::from(acceptance.rate(true, match_len, 0, LookupAgreement::Unknown));
        if sam_p0 > kept[0] { Some(cap) } else { None }
    }
}

/// Outcome of merging a greedy lane's DFlash2 draft + confidence with its
/// online SAM lookup continuation (`match_len >= LookupIndex::MIN_MATCH`).
#[derive(Clone, Debug, PartialEq)]
pub struct SamMergeResult {
    pub ids: Vec<u32>,
    pub confidence: Option<Vec<f32>>,
    pub kept_override: [f64; DRAFT_VERIFY_ROWS - 1],
    pub offer_tokens: Vec<u32>,
    pub offer_agreements: Vec<LookupAgreement>,
    pub substituted: bool,
}

/// Compare a greedy lane's DFlash2 draft chain against its SAM lookup
/// continuation. Boosts agreed prefix positions with `max(conf[d], sam_p[d])`,
/// and whenever the SAM tail past the shared prefix has strictly higher
/// expected accepted tokens than DFlash2, substitutes SAM's coherent
/// continuation + calibrated `sam_p` probabilities cleanly.
pub fn merge_dflash_with_sam(
    dflash_ids: &[u32],
    dflash_conf: Option<&[f32]>,
    kept: [f64; DRAFT_VERIFY_ROWS - 1],
    sam_tokens: &[u32],
    match_len: usize,
    cap: usize,
    acceptance: &LookupAcceptance,
) -> SamMergeResult {
    let cap = cap.min(DRAFT_VERIFY_ROWS - 1);
    let dflash_len = dflash_ids.len().min(cap);
    let sam_len = sam_tokens.len().min(cap);
    if match_len < LookupIndex::MIN_MATCH || sam_len == 0 || cap == 0 {
        return SamMergeResult {
            ids: dflash_ids.to_vec(),
            confidence: dflash_conf.map(<[f32]>::to_vec),
            kept_override: kept,
            offer_tokens: Vec::new(),
            offer_agreements: Vec::new(),
            substituted: false,
        };
    }

    let dflash_p: Vec<f64> = (0..dflash_len)
        .map(|d| {
            dflash_conf
                .and_then(|vals| vals.get(d).copied())
                .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                .map_or_else(|| kept[d].clamp(0.0, 1.0), f64::from)
        })
        .collect();

    let mut agreements = Vec::with_capacity(sam_len);
    let mut sam_p = Vec::with_capacity(sam_len);
    for d in 0..sam_len {
        let agreement = if d < dflash_len {
            if dflash_ids[d] == sam_tokens[d] {
                LookupAgreement::Top
            } else {
                LookupAgreement::Absent
            }
        } else {
            LookupAgreement::Unknown
        };
        agreements.push(agreement);
        sam_p.push(f64::from(acceptance.rate(false, match_len, d, agreement)));
    }

    let shared_prefix = (0..sam_len.min(dflash_len))
        .take_while(|&d| dflash_ids[d] == sam_tokens[d])
        .count();

    let mut kept_override = kept;
    for d in 0..shared_prefix {
        kept_override[d] = kept_override[d].max(sam_p[d]);
    }

    if shared_prefix == sam_len {
        // SAM agrees with DFlash2 across the entire SAM continuation: boost
        // agreed positions and keep DFlash2's full ids (including any tail past sam_len).
        let confidence = dflash_conf.map(|conf| {
            let mut out = conf.to_vec();
            for d in 0..shared_prefix.min(out.len()) {
                out[d] = out[d].max(sam_p[d] as f32);
            }
            out
        });
        return SamMergeResult {
            ids: dflash_ids.to_vec(),
            confidence,
            kept_override,
            offer_tokens: sam_tokens[..sam_len].to_vec(),
            offer_agreements: agreements,
            substituted: false,
        };
    }

    let dflash_tail = expected_chain_tokens(&dflash_p[shared_prefix..]);
    let sam_tail = expected_chain_tokens(&sam_p[shared_prefix..]);

    if sam_tail > dflash_tail {
        let mut merged_conf = Vec::with_capacity(sam_len);
        for d in 0..sam_len {
            if d < shared_prefix {
                merged_conf.push(dflash_p[d].max(sam_p[d]) as f32);
            } else {
                merged_conf.push(sam_p[d] as f32);
                kept_override[d] = sam_p[d];
            }
        }
        SamMergeResult {
            ids: sam_tokens[..sam_len].to_vec(),
            confidence: if dflash_conf.is_some() {
                Some(merged_conf)
            } else {
                None
            },
            kept_override,
            offer_tokens: sam_tokens[..sam_len].to_vec(),
            offer_agreements: agreements,
            substituted: true,
        }
    } else {
        // DFlash2 tail beats SAM past `shared_prefix`: still boost agreed prefix
        // and record the agreed prefix for `LookupAcceptance` calibration.
        let confidence = dflash_conf.map(|conf| {
            let mut out = conf.to_vec();
            for d in 0..shared_prefix.min(out.len()) {
                out[d] = out[d].max(sam_p[d] as f32);
            }
            out
        });
        SamMergeResult {
            ids: dflash_ids.to_vec(),
            confidence,
            kept_override,
            offer_tokens: sam_tokens[..shared_prefix].to_vec(),
            offer_agreements: agreements[..shared_prefix].to_vec(),
            substituted: false,
        }
    }
}

/// The rows of the next verify, 1 to `ceiling` and at most
/// [`DRAFT_VERIFY_ROWS`], from the draft's confidence in its proposals (none
/// on the host walk) and the turn's record only. Each position's kept rate,
/// scaled by the confidence, is the chance the target keeps that proposal
/// after the ones before; the engine's rule picks the rows with the most
/// expected tokens per cost, and more than one row only when it beats the
/// plain step by [`MINIMUM_SPEEDUP`].
pub fn next_verify_rows(confidence: Option<&[f32]>, record: &DraftRecord, ceiling: usize) -> usize {
    let positions = ceiling.min(DRAFT_VERIFY_ROWS).saturating_sub(1);
    let conditional: Vec<f32> = record
        .kept
        .iter()
        .take(positions)
        .enumerate()
        .map(|(position, &kept)| {
            let factor = confidence
                .and_then(|values| values.get(position))
                .filter(|value| (0.0..=1.0).contains(*value))
                .map_or(1.0, |&value| {
                    (1.0 + CONFIDENCE_WEIGHT * (2.0 * f64::from(value) - 1.0)).clamp(0.5, 1.5)
                });
            (kept * factor).clamp(0.0, 1.0) as f32
        })
        .collect();
    let costs: Vec<Option<f64>> = VERIFY_COST
        .iter()
        .map(|&cost| (cost > 0.0).then_some(cost))
        .collect();
    choose_verification_lengths(
        &[conditional.as_slice()],
        &costs,
        PROPOSE_COST,
        VERIFY_COST[1],
        MINIMUM_SPEEDUP,
    )
    .and_then(|lengths| lengths.first().copied())
    .map_or(1, |proposals| proposals + 1)
}

/// The draft's whole block: host ids, on a sampled turn either host sparse rows
/// or GPU-resident `DeviceSparseRows`, and the draft's confidence in each when
/// it was asked for and the device walk gave it.
pub struct Proposed {
    pub ids: Vec<u32>,
    pub(in super::super) sparse: Vec<SparseDistribution>,
    pub(in super::super) device_sparse: Option<DeviceSparseRows>,
    pub(in super::super) confidence: Option<Vec<f32>>,
}

impl Proposed {
    /// The engine's proposal: the block's first `proposals`.
    fn proposal(self, proposals: usize) -> DsparkProposal {
        if proposals == 0 {
            return empty_proposal();
        }
        let mut proposal = DsparkProposal {
            draft_ids: self.ids.iter().map(|&id| id as i32).collect(),
            device_draft_ids: None,
            device_draft_sparse: self.device_sparse,
            draft_dists: Vec::new(),
            draft_sparse_dists: self.sparse,
            keep_probabilities: None,
        };
        proposal.truncate(proposals);
        proposal
    }
}

/// The rows of the draft's K/V ring: its sliding window less the query row.
pub(in super::super) fn ring_rows(draft: &DFlash2Model) -> usize {
    draft.config.sliding_window.saturating_sub(1)
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_FAIL_FOLLOW_BATCH: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct FollowBatchFailGuard(Option<&'static str>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for FollowBatchFailGuard {
    fn drop(&mut self) {
        TEST_FAIL_FOLLOW_BATCH.with(|cell| cell.set(self.0));
    }
}

/// Test-only guard: fails the next `append_batched` / `follow_batch` step in
/// `propose_draft_batch` so peer-isolation rollback + solo recovery can be
/// exercised deterministically on every backend (including Metal fused CB).
#[cfg(any(test, feature = "test-hooks"))]
pub fn fail_follow_batch_once(reason: &'static str) -> FollowBatchFailGuard {
    let prev = TEST_FAIL_FOLLOW_BATCH.with(|cell| cell.replace(Some(reason)));
    FollowBatchFailGuard(prev)
}

#[cfg(any(test, feature = "test-hooks"))]
fn check_fail_follow_batch() -> Result<()> {
    if let Some(reason) = TEST_FAIL_FOLLOW_BATCH.with(|cell| cell.take()) {
        return Err(Error::from_reason(reason));
    }
    Ok(())
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_FAIL_DEFERRED_REPLAY_SEQ: std::cell::Cell<Option<(SeqId, &'static str)>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct DeferredReplayFailGuard(Option<(SeqId, &'static str)>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for DeferredReplayFailGuard {
    fn drop(&mut self) {
        TEST_FAIL_DEFERRED_REPLAY_SEQ.with(|cell| cell.set(self.0));
    }
}

/// Test-only guard: fails the next isolated deferred `follow_history` replay
/// for `seq` so partial-failure peer isolation in deferred flush recovery can
/// be verified deterministically.
#[cfg(any(test, feature = "test-hooks"))]
pub fn fail_deferred_replay_for_seq_once(
    seq: SeqId,
    reason: &'static str,
) -> DeferredReplayFailGuard {
    let prev = TEST_FAIL_DEFERRED_REPLAY_SEQ.with(|cell| cell.replace(Some((seq, reason))));
    DeferredReplayFailGuard(prev)
}

#[cfg(any(test, feature = "test-hooks"))]
fn check_fail_deferred_replay_for_seq(seq: SeqId) -> Result<()> {
    let matched = TEST_FAIL_DEFERRED_REPLAY_SEQ.with(|cell| {
        if let Some((target, reason)) = cell.get()
            && target == seq
        {
            cell.set(None);
            Some(reason)
        } else {
            None
        }
    });
    if let Some(reason) = matched {
        return Err(Error::from_reason(reason));
    }
    Ok(())
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_FAIL_DEFERRED_FLUSH: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct DeferredFlushFailGuard(Option<&'static str>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for DeferredFlushFailGuard {
    fn drop(&mut self) {
        TEST_FAIL_DEFERRED_FLUSH.with(|cell| cell.set(self.0));
    }
}

/// Test-only guard: fails the next batched flush inside
/// `flush_deferred_draft_contexts` so tests can combine it with a native
/// failure hook on `"qwen4::draft::follow_recovery"` during isolated replay.
#[cfg(any(test, feature = "test-hooks"))]
pub fn fail_deferred_flush_once(reason: &'static str) -> DeferredFlushFailGuard {
    let prev = TEST_FAIL_DEFERRED_FLUSH.with(|cell| cell.replace(Some(reason)));
    DeferredFlushFailGuard(prev)
}

#[cfg(any(test, feature = "test-hooks"))]
fn check_fail_deferred_flush() -> Result<()> {
    if let Some(reason) = TEST_FAIL_DEFERRED_FLUSH.with(|cell| cell.take()) {
        return Err(Error::from_reason(reason));
    }
    Ok(())
}

/// Flush a slice of draft context arrays asynchronously via `async_eval` on
/// CUDA and checked barrier on Metal (avoiding a blocking `context.eval()`
/// stall).
fn flush_draft_context_arrays(arrays: &[&MxArray], label: &str) -> Result<()> {
    if arrays.is_empty() {
        return Ok(());
    }
    if !crate::accelerator::host_has_metal() && crate::accelerator::cuda_ops_available() {
        MxArray::async_eval_arrays_with_context(arrays, label)
    } else {
        MxArray::flush_graph_barrier_with_context(arrays, label)
    }
}

/// Flush a draft context's arrays asynchronously via `async_eval` on CUDA and
/// checked barrier on Metal (avoiding a blocking `context.eval()` stall right
/// before `propose_with`).
pub(super) fn flush_draft_context(context: &DFlash2ContextCache, label: &str) -> Result<()> {
    let mut arrays = Vec::new();
    context.collect_arrays(&mut arrays);
    flush_draft_context_arrays(&arrays, label)
}

/// Roll back a single deferred `append_batched` lane to its pre-append snapshot
/// and replay `follow_history_lazy` + checked synchronous GPU completion in
/// isolation so a batched `"qwen4::draft::follow_batch"` failure (or one
/// lane's replay failure) never terminates healthy peer lanes or misattributes
/// async GPU errors to a subsequent lane.
fn replay_deferred_lane_isolated(
    slot: &mut DraftSlot,
    active_seq: Option<SeqId>,
    decoder_history: &[u32],
    rows: &std::collections::HashMap<SeqId, DecoderState>,
    seq: SeqId,
) -> Result<()> {
    let model = Arc::clone(&slot.model);
    let lane = slot
        .lanes
        .get_mut(&seq)
        .ok_or_else(|| Error::from_reason("Qwen4 draft lane missing"))?;
    if let Err(rb_err) = lane.restore_rollback() {
        crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
            "qwen4::draft::follow_recovery_drain",
        );
        tracing::warn!(
            "Qwen4Exp draft: skipped-lane rollback restore failed for seq {seq}: {rb_err}; clearing lane"
        );
        lane.last_lookup_offer = None;
        lane.active_turn = false;
        lane.context.clear_pre_propose_handles();
        return Err(rb_err);
    }
    let Some(history) = seq_history_ref(active_seq, decoder_history, rows, seq) else {
        lane.pre_propose_rollback = None;
        lane.context.clear_pre_propose_handles();
        lane.last_lookup_offer = None;
        lane.active_turn = false;
        return Err(Error::from_reason(format!(
            "Qwen4 draft proposal: unknown sequence {seq}"
        )));
    };
    let passes = std::mem::take(&mut lane.pending_taps);
    if !passes.is_empty() || usize::try_from(lane.context.logical_len()).ok() != Some(history.len())
    {
        let replay_res = (|| -> Result<()> {
            #[cfg(any(test, feature = "test-hooks"))]
            check_fail_deferred_replay_for_seq(seq)?;
            follow_history_lazy(&model, &mut lane.context, &passes, history)?;
            let mut arrays = Vec::new();
            lane.context.collect_arrays(&mut arrays);
            MxArray::eval_arrays_with_context(&arrays, "qwen4::draft::follow_recovery")?;
            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                "qwen4::draft::follow_recovery",
            )
        })();
        if let Err(follow_err) = replay_res {
            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                "qwen4::draft::follow_recovery_drain",
            );
            lane.context.reset();
            lane.pending_taps.clear();
            lane.pre_propose_rollback = None;
            lane.context.clear_pre_propose_handles();
            lane.last_lookup_offer = None;
            lane.active_turn = false;
            return Err(follow_err);
        }
    }
    lane.pre_propose_rollback = None;
    lane.context.clear_pre_propose_handles();
    Ok(())
}

/// Flush deferred `append_batched` context arrays for lanes skipped on CPU or
/// reduced to zero drafts. On batched flush failure, drain GPU streams, roll
/// back each deferred lane, and replay its context synchronously in isolation
/// so healthy peers keep their proposals and only lanes whose own rollback or
/// isolated completion fails are terminated.
fn flush_deferred_draft_contexts(
    draft: Option<&mut DraftSlot>,
    active_seq: Option<SeqId>,
    decoder_history: &[u32],
    rows: &std::collections::HashMap<SeqId, DecoderState>,
    deferred: &[(usize, SeqId)],
    results: &mut [Option<Result<DsparkProposal>>],
) {
    if deferred.is_empty() {
        return;
    }
    let Some(slot) = draft else {
        return;
    };
    let flush_res = {
        let mut arrays = Vec::new();
        for &(_, seq) in deferred {
            if let Some(lane) = slot.lanes.get(&seq) {
                lane.context.collect_arrays(&mut arrays);
            }
        }
        #[cfg(any(test, feature = "test-hooks"))]
        let hook_res = check_fail_deferred_flush();
        #[cfg(not(any(test, feature = "test-hooks")))]
        let hook_res: Result<()> = Ok(());
        hook_res.and_then(|()| flush_draft_context_arrays(&arrays, "qwen4::draft::follow_batch"))
    };
    match flush_res {
        Ok(()) => {
            for &(_, seq) in deferred {
                if let Some(lane) = slot.lanes.get_mut(&seq) {
                    lane.pre_propose_rollback = None;
                    lane.context.clear_pre_propose_handles();
                }
            }
        }
        Err(_flush_err) => {
            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                "qwen4::draft::follow_batch_drain",
            );
            for &(idx, seq) in deferred {
                if matches!(results[idx], Some(Err(_))) {
                    if let Some(lane) = slot.lanes.get_mut(&seq) {
                        if let Err(rb_err) = lane.restore_rollback() {
                            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                                "qwen4::draft::follow_recovery_drain",
                            );
                            tracing::warn!(
                                "Qwen4Exp draft: skipped-lane rollback restore failed for seq {seq}: {rb_err}; clearing lane"
                            );
                            lane.last_lookup_offer = None;
                            lane.active_turn = false;
                        }
                        lane.context.clear_pre_propose_handles();
                    }
                    continue;
                }
                if let Err(err) =
                    replay_deferred_lane_isolated(slot, active_seq, decoder_history, rows, seq)
                {
                    results[idx] = Some(Err(Error::from_reason(format!(
                        "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                        err.reason
                    ))));
                }
            }
        }
    }
}

/// Lazy variant of [`follow_history`] that appends fused tap K/V rows into
/// `context` without flushing so callers (e.g. Metal solo verify tree) can
/// evaluate `context` + `propose_tree_lattice` + deferred `tree_commit` in one
/// fused GPU eval.
pub(super) fn follow_history_lazy(
    draft: &DFlash2Model,
    context: &mut DFlash2ContextCache,
    passes: &[TappedRows],
    history: &[u32],
) -> Result<()> {
    let end = history.len();
    let mut start = usize::try_from(context.logical_len()).unwrap_or(usize::MAX);
    if start > end || context.token_history() != &history[..start] {
        context.reset();
        start = 0;
    }
    let mut covered = end;
    for pass in passes.iter().rev() {
        let pass_end = pass.first + pass.rows()?;
        if pass.first < covered && pass_end >= covered {
            covered = pass.first;
        } else if pass_end < covered {
            break;
        }
    }
    let keep_rows = context.archive_cap().max(ring_rows(draft));
    let kv = end.saturating_sub(keep_rows).max(start).max(covered);
    context.record_only(&history[start..kv])?;
    const MAX_FOLLOW_SUBCHUNK: usize = 2048;
    let mut next = kv;
    for pass in passes {
        let pass_end = (pass.first + pass.rows()?).min(end);
        if pass_end <= next {
            continue;
        }
        while next < pass_end {
            let chunk_end = (next + MAX_FOLLOW_SUBCHUNK).min(pass_end);
            let rows = tapped_rows(std::slice::from_ref(pass), next, chunk_end)?;
            let fused = draft.fuse_context(&rows)?;
            context.append(draft, &fused, next as i32, &history[next..chunk_end])?;
            next = chunk_end;
        }
    }
    if next != end {
        return Err(Error::from_reason(format!(
            "Qwen4 draft context: the taps end at row {next} of {end}"
        )));
    }
    context.clear_pre_propose_handles();
    Ok(())
}

/// Brings `context` to `history` from the taps of `passes` (Qwen3.5
/// `DraftTapSink::chunk`): rows the taps cover inside the ring's reach are
/// fused once per pass and appended; the rows before them only advance the
/// context's length. A context whose rows are not `history`'s first rows
/// starts again from none. Flushes lazily on Metal via checked barrier instead
/// of blocking CPU on `context.eval()`.
pub fn follow_history(
    draft: &DFlash2Model,
    context: &mut DFlash2ContextCache,
    passes: &[TappedRows],
    history: &[u32],
) -> Result<()> {
    follow_history_lazy(draft, context, passes, history)?;
    flush_draft_context(context, "qwen4::draft::follow")
}

impl Decoder {
    /// Taps the draft's layers on every pass from here on, the finished
    /// passes bounded to the draft's ring.
    pub fn draft_taps_on(&mut self, draft: &DFlash2Model) -> Result<()> {
        let mode = hidden_taps::TapMode::for_config(&self.config);
        if self.hidden_tap_layers() == Some(draft.config.target_layers.as_slice())
            && self.hidden_tap_mode() == Some(mode)
        {
            self.bound_hidden_taps(Some(ring_rows(draft)));
            return Ok(());
        }
        self.set_hidden_taps_with_mode(Some(&draft.config.target_layers), mode)?;
        self.bound_hidden_taps(Some(ring_rows(draft)));
        Ok(())
    }

    /// No pass is tapped from here on.
    pub(in super::super) fn draft_taps_off(&mut self) {
        self.hidden_taps = None;
    }

    /// [`follow_history`] over the passes finished since the last take.
    pub fn draft_follow(
        &mut self,
        draft: &DFlash2Model,
        context: &mut DFlash2ContextCache,
    ) -> Result<()> {
        let passes = self.take_hidden_taps();
        follow_history(draft, context, &passes, &self.history)
    }

    /// Kick off non-blocking `madvise(MADV_WILLNEED)` + background SSD/page-cache
    /// prefetch for every lane's anchor embedding row and PLE n-gram rows before
    /// dispatching the 5-layer DFlash2 GPU forward so disk I/O overlaps with draft
    /// compute (zero GPU syncs, zero full-history clones).
    ///
    /// Issues embedding rows first, then PLE rows, so anchor embeddings needed
    /// at the start of `propose_with_batched` never queue behind PLE rows needed
    /// during the subsequent target verify pass.
    fn prefetch_draft_anchors(&mut self, lanes: &[(super::ple::HistoryTail, u32)]) {
        if lanes.is_empty() {
            return;
        }
        let embedding = self.key("embed_tokens.weight", "token_embd.weight");
        let mut embed_rows = Vec::with_capacity(lanes.len());
        for &(_, anchor) in lanes {
            if (anchor as usize) < self.config.vocab_size {
                embed_rows.push(anchor as usize);
            }
        }
        if !embed_rows.is_empty() {
            self.weights.advise_mmap_rows(&embedding, &embed_rows);
            if !self.weights.skips_row_prefetch(&embedding) {
                let _ = self.weights.prefetch_table_rows(&embedding, &embed_rows);
            }
        }
        if self.config.ple_layer_ids.is_empty() {
            return;
        }
        if self.gguf() {
            let per_tok = self.config.ngram_size.saturating_sub(1) * self.config.heads_per_ngram;
            let mut ple_rows = Vec::with_capacity(
                lanes
                    .len()
                    .saturating_mul(per_tok)
                    .saturating_mul(self.config.ple_layer_ids.len()),
            );
            for &layer in &self.config.ple_layer_ids {
                let Some(i) = layer.checked_sub(1) else {
                    continue;
                };
                for (tail, anchor) in lanes {
                    if (*anchor as usize) < self.config.vocab_size {
                        let _ = self.emit_ple_hash_ids_after(
                            i,
                            tail.as_slice(),
                            std::slice::from_ref(anchor),
                            |id| ple_rows.push(id as usize),
                        );
                    }
                }
            }
            if !ple_rows.is_empty() {
                if self.weights.can_direct_inline(super::ple::GGUF_PLE_KEY) {
                    self.weights
                        .prefetch_ple_async(super::ple::GGUF_PLE_KEY, &ple_rows);
                } else {
                    self.weights
                        .advise_mmap_rows(super::ple::GGUF_PLE_KEY, &ple_rows);
                    if !self.weights.skips_row_prefetch(super::ple::GGUF_PLE_KEY) {
                        let _ = self
                            .weights
                            .prefetch_table_rows(super::ple::GGUF_PLE_KEY, &ple_rows);
                    }
                }
            }
        } else {
            let mut ple_keys = Vec::with_capacity(lanes.len() * self.config.ple_layer_ids.len());
            for (tail, anchor) in lanes {
                if (*anchor as usize) < self.config.vocab_size
                    && let Ok(keys) =
                        self.ple_row_keys_after(tail.as_slice(), std::slice::from_ref(anchor))
                {
                    ple_keys.extend(keys);
                }
            }
            if !ple_keys.is_empty() {
                let _ = self.weights.prefetch_rows(&ple_keys);
            }
        }
    }
}

/// The verify a commit closes.
enum Verified {
    States {
        position: usize,
        tokens: Vec<u32>,
        states: Vec<DecoderState>,
        logits: MxArray,
        /// Optional pre-verify snapshot captured by the 1-row SSD anchor
        /// fallback so an abort (`commit_tree(&[], false)`) or uncommitted
        /// `Drop` rolls `Decoder` + `SsdKvPool` back to `position` cleanly.
        pre_state: Option<Box<DecoderState>>,
    },
    Deferred {
        position: usize,
        tokens: Vec<u32>,
        ticket: DeferredVerifyTicket,
    },
    TreeDeferred {
        position: usize,
        is_chain: bool,
        ticket: TreeVerifyTicket,
    },
    TreeMetal {
        position: usize,
        tree_len: usize,
        ticket: tree_metal::MetalTreeVerifyTicket,
    },
}

/// Clear completed 3D MRoPE media positions once `history.len()` reaches the
/// aligned index-block boundary past the last image token, mirroring
/// `paged.rs`'s post-image clearing rule so Metal solo verify tree can engage
/// mid-turn after `< 4` post-image decode tokens.
fn clear_completed_media_positions(decoder: &mut Decoder) {
    let ratio = decoder.config.indexer_compress_ratio.max(1);
    if !decoder.positions.is_empty()
        && decoder.media_prompt_len > 0
        && decoder.history.len() >= decoder.media_prompt_len.next_multiple_of(ratio)
    {
        decoder.positions.clear();
    }
}

/// Append newly captured target hidden taps onto `pending`, trimming overlaps
/// and dropping passes that have fallen behind the draft's `keep`-row ring.
pub(super) fn push_bounded_taps(
    pending: &mut Vec<TappedRows>,
    passes: Vec<TappedRows>,
    keep: usize,
) {
    for pass in passes {
        while pending.last().is_some_and(|old| old.first >= pass.first) {
            pending.pop();
        }
        if let Some(last) = pending.last_mut()
            && let Ok(rows) = last.rows()
        {
            let overlap = pass.first.saturating_sub(last.first);
            if rows > overlap {
                let mut sliced = Vec::with_capacity(last.hidden.len());
                let mut ok = true;
                for tap in &last.hidden {
                    match tap.slice_axis(1, 0, overlap as i64) {
                        Ok(s) => sliced.push(s),
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    last.hidden = sliced;
                }
            }
        }
        pending.push(pass);
    }
    if let Some(last) = pending.last()
        && let Ok(rows) = last.rows()
    {
        let end = last.first + rows;
        let floor = end.saturating_sub(keep);
        let mut drop_count = 0;
        for pass in pending.iter() {
            if pass.rows().is_ok_and(|r| pass.first + r > floor) {
                break;
            }
            drop_count += 1;
        }
        pending.drain(..drop_count);
        // Mirror `HiddenTaps::finish`: tail-slice the oldest surviving pass only
        // when retained rows exceed `keep + MAX_PREFILL_CHUNK` (matching
        // `DraftPrice::of`'s `kept_taps` overhang cap), detaching oversized
        // backing buffers via `deep_copy` without adding copy overhead to normal
        // `<= MAX_PREFILL_CHUNK` chunks or decode passes.
        let max_retained = keep.saturating_add(super::super::MAX_PREFILL_CHUNK);
        if let Some(oldest) = pending.first_mut()
            && oldest.first < floor
            && end.saturating_sub(oldest.first) > max_retained
            && let Ok(oldest_rows) = oldest.rows()
        {
            let trim = floor - oldest.first;
            if trim > 0 && trim < oldest_rows {
                let sources_ready = oldest.hidden.iter().all(MxArray::is_available);
                let mut sliced = Vec::with_capacity(oldest.hidden.len());
                let mut ok = true;
                for tap in &oldest.hidden {
                    match tap
                        .slice_axis(1, trim as i64, oldest_rows as i64)
                        .and_then(|s| s.deep_copy())
                    {
                        Ok(s) => sliced.push(s),
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    oldest.hidden = sliced;
                    oldest.first += trim;
                    if sources_ready {
                        let refs: Vec<&MxArray> = oldest.hidden.iter().collect();
                        let _ = MxArray::async_eval_arrays_with_context(
                            &refs,
                            "qwen4::draft::trim_pending_taps",
                        );
                    }
                }
            }
        }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn push_bounded_taps_for_test(
    pending: &mut Vec<TappedRows>,
    passes: Vec<TappedRows>,
    keep: usize,
) {
    push_bounded_taps(pending, passes, keep);
}

/// Calibration state either borrowed from [`DraftSlot`] (persisting across
/// turns) or owned by a standalone test [`DraftStepper`].
pub(super) enum CalibSlot<'a, T> {
    #[cfg(any(test, feature = "test-hooks"))]
    Owned(T),
    Borrowed(&'a mut T),
}

impl<T> std::ops::Deref for CalibSlot<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        match self {
            #[cfg(any(test, feature = "test-hooks"))]
            Self::Owned(v) => v,
            Self::Borrowed(v) => v,
        }
    }
}

impl<T> std::ops::DerefMut for CalibSlot<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            #[cfg(any(test, feature = "test-hooks"))]
            Self::Owned(v) => v,
            Self::Borrowed(v) => v,
        }
    }
}

/// One sequence's draft cycle over the decoder's active sequence; the
/// engine's speculative loop drives it in the order propose, verify,
/// commit.
pub struct DraftStepper<'a> {
    decoder: &'a mut Decoder,
    draft: &'a DFlash2Model,
    context: &'a mut DFlash2ContextCache,
    rows: usize,
    seq: SeqId,
    effective_context: usize,
    verified: Option<Verified>,
    /// Optional exclusive-barrier KV reclaimer installed by
    /// `Inner::draft_stepper` when `in_chat_barrier && decoder.paged.is_some()`.
    pub(in super::super) barrier: Option<super::super::paged::BarrierKvReclaimer<'a>>,
    /// Optional rolling Design B decode checkpoint slot for exclusive paged
    /// BF16 CUDA speculative turns (flushed into `prefix_states` when
    /// `run_paged_speculative_decode` finishes).
    pub(super) exclusive_decode_checkpoint: Option<(
        SeqId,
        &'a mut Option<(SeqId, usize, super::super::prefix_state::Cell)>,
    )>,
    /// Enable Wave B MoE-cost-aware `M <= 16` tree verification + SAM prompt
    /// lookup on flat CUDA fast mode (`MLX_QWEN4_TREE`, default `true`).
    tree_enabled: bool,
    /// Enable Apple Silicon Metal solo paged verify tree (`T <= 16`, greedy
    /// and 4-child sampled Plackett-Luce) once `decoder.positions` is empty.
    metal_tree_enabled: bool,
    /// Whether this stepper executed at least one Metal solo verify-tree cycle
    /// (so `Drop` only settles `metal_pending_gdn` when this stepper touched
    /// Metal tree state, avoiding settling scheduled 1D `metal_pending_gdn`
    /// when `propose_draft` creates a short-lived stepper).
    metal_tree_used: bool,
    /// Deferred accepted hidden taps from Metal solo verify-tree commits,
    /// fused into the next cycle's CB #1 via `follow_history_lazy`.
    pending_metal_taps: Vec<TappedRows>,
    /// Enable suffix-automaton prompt lookup (`MLX_QWEN4_LOOKUP`, default `true`).
    lookup_enabled: bool,
    /// Optional fixed tree width (`MLX_QWEN4_TREE_MAX_NODES=N`); `None` uses
    /// MoE-cost-aware adaptive `T* in 2..=16`.
    tree_fixed_max_nodes: Option<usize>,
    /// Use GPU `select_tree_cuda` when fixed width is pinned (`MLX_QWEN4_GPU_TREE=1`).
    gpu_tree_enabled: bool,
    tree_cost_model: TreeCostModel,
    lookup_index: CalibSlot<'a, LookupIndex>,
    lookup_prompt_synced: bool,
    lookup_acceptance: CalibSlot<'a, LookupAcceptance>,
    verify_budget: CalibSlot<'a, VerifyBudget>,
    wave_cost_model: CalibSlot<'a, WaveCostModel>,
    tree_cycles: usize,
    tree_nodes_sum: usize,
    tree_accepted_sum: usize,
    tree_noncontig_commits: usize,
    tree_lookup_accepted: usize,
    tree_propose_us: u64,
    tree_verify_us: u64,
    tree_archive_refreshes: u64,
    tree_archive_retrieved_blocks_sum: u64,
    /// Tests put their proposals in place of the draft's: (the anchor's
    /// row, the draft's proposals) -> the proposals.
    #[cfg(any(test, feature = "test-hooks"))]
    pub forced: Option<Box<dyn FnMut(usize, &[u32]) -> Vec<u32> + 'a>>,
    /// Tests put their drawn proposals and the rows they drew them from in
    /// place of the draft's on a sampled turn.
    #[cfg(any(test, feature = "test-hooks"))]
    pub drawn: Option<Box<dyn FnMut(u32) -> (Vec<u32>, Vec<SparseDistribution>) + 'a>>,
    /// When true, run and materialize `draft.propose_with` before applying
    /// `drawn` so in-place proposal scratch writes still exercise the context.
    #[cfg(any(test, feature = "test-hooks"))]
    pub(in super::super) run_propose_before_drawn: bool,
}

impl Drop for DraftStepper<'_> {
    fn drop(&mut self) {
        self.decoder.abort_ssd_kv_prefetch();
        let mut aborted_metal_tree = false;
        match self.verified.take() {
            Some(Verified::TreeDeferred { ticket, .. }) => {
                self.decoder.abort_tree_deferred(ticket);
            }
            Some(Verified::TreeMetal {
                tree_len, ticket, ..
            }) => {
                aborted_metal_tree = true;
                self.decoder.abort_tree_metal_checked(
                    self.seq,
                    tree_len,
                    ticket.gdn_in_place_mutated,
                    Some(ticket.start_fault_epoch),
                    None,
                );
            }
            Some(Verified::States {
                position,
                tokens,
                pre_state: Some(pre),
                ..
            }) => {
                crate::array::synchronize();
                let _ = self.decoder.take_hidden_taps();
                if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                    let _ = ssd_kv.rollback_to_len(position);
                } else if let Some(adapter) = self.decoder.paged.as_mut() {
                    let _ = adapter.rollback_last_tokens(tokens.len() as u32);
                }
                self.decoder.restore_state(*pre);
                self.decoder.clear_ssd_kv_prefetch_history();
            }
            _ => {}
        }
        let had_pending_tree_commit = self.decoder.has_pending_tree_commit();
        if !aborted_metal_tree && had_pending_tree_commit {
            let _ = self
                .decoder
                .eval_and_quarantine_pending_tree_commit(self.seq, "qwen4::draft::drop");
        }
        let _ = self.decoder.settle_cuda_pending_gdn();
        if self.metal_tree_used || aborted_metal_tree || had_pending_tree_commit {
            let _ = self.decoder.settle_metal_pending_gdn();
        }
        if !aborted_metal_tree
            && !self.pending_metal_taps.is_empty()
            && self.decoder.check_tree_commit_failed(self.seq).is_ok()
        {
            let passes = std::mem::take(&mut self.pending_metal_taps);
            let _ = follow_history(self.draft, self.context, &passes, &self.decoder.history);
        }
        if super::super::cuda_qwen4_fast_enabled() {
            let _ = self.decoder.sync_cuda_pending_states();
            let _ = self.context.eval();
        }
    }
}

/// Shared CUDA VerifyTree kernel eligibility check used by both exclusive
/// (`DraftStepper`) and scheduled (`scheduled_solo_tree_eligible`) solo trees.
pub fn cuda_tree_capable(decoder: &Decoder) -> bool {
    let c = &decoder.config;
    if !super::super::cuda_qwen4_fast_enabled()
        || !c.activation_bf16
        || (decoder.yarn.is_some() && decoder.cuda_yarn_params.is_none())
        || !matches!((c.hidden_size, c.hc_lowrank), (2048, 256) | (2560, 320))
        || c.hc_count != 4
        || c.head_dim != 256
        || c.num_key_value_heads == 0
        || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
        || (c.num_attention_heads / c.num_key_value_heads) > 16
        || c.linear_num_key_heads == 0
        || c.linear_num_value_heads == 0
        || !c
            .linear_num_value_heads
            .is_multiple_of(c.linear_num_key_heads)
        || c.linear_key_head_dim != 128
        || c.linear_value_head_dim != 128
        || c.linear_conv_kernel_dim != 4
        || c.indexer_compress_ratio != 4
        || c.indexer_n_heads != 4
        || c.indexer_head_dim != 128
        || (!c.ple_layer_ids.is_empty() && !(c.ple_conv_kernel_size == 4 && c.ngram_size == 3))
    {
        return false;
    }
    if let Some(adapter) = decoder.paged.as_ref() {
        matches!(
            c.kv_format,
            crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
        ) && adapter.block_size() == 32
            && (1..=512).contains(&(c.indexer_budget / c.indexer_compress_ratio))
    } else {
        c.indexer_budget == 2048
    }
}

/// Live-memory preflight before allocating a ~115 MiB Design B rolling decode
/// `Cell` inside exclusive `DraftStepper` (accounts for any prior rolling
/// checkpoint still held live during `cell()` construction).
pub(super) fn exclusive_checkpoint_fits_live(decoder: &Decoder, depth: usize) -> bool {
    use crate::models::qwen3_5::dflash2_state::store::lineage_bytes;
    let blocks = depth / super::super::prefix_state::BLOCK_ROWS;
    let grid = decoder.prefill_slice_size();
    let need = super::super::memory::state_bytes(&decoder.config, depth as u64, grid as u64, false)
        .saturating_add(lineage_bytes(depth, blocks));
    let active = crate::array::memory::anonymous_active_memory();
    let limit = decoder
        .weights
        .active_limit(crate::cache_limit::coordinator().registered_pool_bytes());
    if super::super::memory::ignores_other_apps_host_memory() {
        return limit.is_none_or(|lim| active + need as f64 <= lim as f64);
    }
    super::super::memory::host_memory().is_ok_and(|host| {
        super::super::memory::state_fits_live(
            &host,
            active,
            limit,
            need,
            decoder.weights.plan.use_direct_turn_floor(),
        )
    })
}

impl<'a> DraftStepper<'a> {
    /// The stepper over the decoder's history, `rows` rows a verify; the
    /// context first follows the passes finished since the last take.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn new(
        decoder: &'a mut Decoder,
        draft: &'a DFlash2Model,
        context: &'a mut DFlash2ContextCache,
        rows: usize,
    ) -> Result<Self> {
        let seq = decoder
            .paged
            .as_ref()
            .and_then(|adapter| adapter.active_seq_id())
            .unwrap_or(0);
        let wave_cost_model = WaveCostModel::for_config(&decoder.config);
        Self::new_inner(
            decoder,
            draft,
            context,
            rows,
            seq,
            CalibSlot::Owned(LookupIndex::new()),
            CalibSlot::Owned(LookupAcceptance::new()),
            CalibSlot::Owned(VerifyBudget::new()),
            CalibSlot::Owned(wave_cost_model),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn new_with_calibration(
        decoder: &'a mut Decoder,
        draft: &'a DFlash2Model,
        context: &'a mut DFlash2ContextCache,
        rows: usize,
        seq: SeqId,
        lookup_index: &'a mut LookupIndex,
        lookup_acceptance: &'a mut LookupAcceptance,
        verify_budget: &'a mut VerifyBudget,
        wave_cost_model: &'a mut WaveCostModel,
    ) -> Result<Self> {
        Self::new_inner(
            decoder,
            draft,
            context,
            rows,
            seq,
            CalibSlot::Borrowed(lookup_index),
            CalibSlot::Borrowed(lookup_acceptance),
            CalibSlot::Borrowed(verify_budget),
            CalibSlot::Borrowed(wave_cost_model),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        decoder: &'a mut Decoder,
        draft: &'a DFlash2Model,
        context: &'a mut DFlash2ContextCache,
        rows: usize,
        seq: SeqId,
        lookup_index: CalibSlot<'a, LookupIndex>,
        lookup_acceptance: CalibSlot<'a, LookupAcceptance>,
        verify_budget: CalibSlot<'a, VerifyBudget>,
        wave_cost_model: CalibSlot<'a, WaveCostModel>,
    ) -> Result<Self> {
        if !(1..=DRAFT_VERIFY_ROWS).contains(&rows) {
            return Err(Error::from_reason(format!(
                "Qwen4 draft verifies 1-{DRAFT_VERIFY_ROWS} rows, not {rows}"
            )));
        }
        let expected_mode = hidden_taps::TapMode::for_config(&decoder.config);
        if decoder.hidden_tap_layers() != Some(draft.config.target_layers.as_slice())
            || decoder.hidden_tap_mode() != Some(expected_mode)
        {
            return Err(Error::from_reason(
                "Qwen4 draft: the target does not tap the draft's layers",
            ));
        }
        decoder.draft_follow(draft, context)?;
        clear_completed_media_positions(decoder);
        let tree_enabled = !decoder.has_media_rope()
            && decoder.ssd_kv.is_none()
            && cuda_tree_capable(decoder)
            && tree_cuda::env_flag_default("MLX_QWEN4_TREE", true);
        let metal_tree_enabled = decoder.ssd_kv.is_none() && decoder.metal_tree_capable();
        let effective_context = decoder.context_window;
        let lookup_enabled = tree_cuda::env_flag_default("MLX_QWEN4_LOOKUP", true);
        let tree_fixed_max_nodes = tree_cuda::env_qwen4_tree_fixed_max_nodes();
        let gpu_tree_enabled = tree_cuda::env_flag_default("MLX_QWEN4_GPU_TREE", false);
        let tree_cost_model = wave_cost_model.tree_cost_model_for_lanes_ctx(1, 0);
        Ok(Self {
            decoder,
            draft,
            context,
            rows,
            seq,
            effective_context,
            verified: None,
            barrier: None,
            exclusive_decode_checkpoint: None,
            tree_enabled,
            metal_tree_enabled,
            metal_tree_used: false,
            pending_metal_taps: Vec::new(),
            lookup_enabled,
            tree_fixed_max_nodes,
            gpu_tree_enabled,
            tree_cost_model,
            lookup_index,
            lookup_prompt_synced: false,
            lookup_acceptance,
            verify_budget,
            wave_cost_model,
            tree_cycles: 0,
            tree_nodes_sum: 0,
            tree_accepted_sum: 0,
            tree_noncontig_commits: 0,
            tree_lookup_accepted: 0,
            tree_propose_us: 0,
            tree_verify_us: 0,
            tree_archive_refreshes: 0,
            tree_archive_retrieved_blocks_sum: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            forced: None,
            #[cfg(any(test, feature = "test-hooks"))]
            drawn: None,
            #[cfg(any(test, feature = "test-hooks"))]
            run_propose_before_drawn: false,
        })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn decoder(&self) -> &Decoder {
        self.decoder
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn decoder_mut(&mut self) -> &mut Decoder {
        self.decoder
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_verified_logits_lazy_for_test(&mut self, lazy: MxArray) {
        if let Some(Verified::States { logits, .. }) = self.verified.as_mut() {
            *logits = lazy;
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_tree_enabled_for_test(&mut self, enabled: bool) {
        self.tree_enabled = enabled;
        if !enabled {
            self.metal_tree_enabled = false;
        }
    }

    fn tree_active(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if self.forced.is_some() || self.drawn.is_some() {
            return false;
        }
        if self.tree_verify_blocked_by_ssd_kv() {
            return false;
        }
        self.tree_enabled || (self.metal_tree_enabled && self.decoder.positions.is_empty())
    }

    /// Drain deferred Metal solo verify-tree commit writes (with checked sync
    /// and owner quarantine) and pending taps before executing any linear
    /// `propose`, `verify`, or `verify_greedy` step on a mid-turn fallback
    /// (e.g. final 1-token AR step or SSD-KV boundary).
    fn flush_pending_metal_state(&mut self, ctx: &str) -> Result<()> {
        self.decoder.check_tree_commit_failed(self.seq)?;
        self.decoder
            .eval_and_quarantine_pending_tree_commit(self.seq, ctx)?;
        if !self.pending_metal_taps.is_empty() {
            let passes = std::mem::take(&mut self.pending_metal_taps);
            follow_history(self.draft, self.context, &passes, &self.decoder.history)?;
        }
        Ok(())
    }

    /// Returns `true` when multi-node tree verification must stay disabled
    /// because the turn is backed by `SsdKvPool` (linear verify only) or is
    /// within one 16-node tree window of `LayerKVPool`'s physical ceiling with
    /// an active `SsdKvPlan` (so the boundary cycle uses linear verify and
    /// migrates cleanly to `SsdKvPool`).
    fn tree_verify_blocked_by_ssd_kv(&self) -> bool {
        if self.decoder.ssd_kv.is_some() {
            return true;
        }
        if let (Some(barrier), Some(adapter)) = (self.barrier.as_ref(), self.decoder.paged.as_ref())
            && barrier.ssd_kv_plan.is_some()
        {
            let physical_limit = barrier
                .physical_limit
                .min(adapter.max_capacity_tokens() as usize);
            if self.decoder.history.len().saturating_add(16) > physical_limit {
                return true;
            }
        }
        false
    }

    /// The draft's whole block after `anchor`, the token at the history's
    /// end; its confidence only when `confident` asks for it.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn propose_block(
        &mut self,
        anchor: u32,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confident: bool,
    ) -> Result<Proposed> {
        self.propose_block_limited(anchor, params, rng, confident, None, false)
    }

    fn propose_block_limited(
        &mut self,
        anchor: u32,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confident: bool,
        head_limit: Option<usize>,
        keep_device_sparse: bool,
    ) -> Result<Proposed> {
        if self.verified.is_some() {
            return Err(Error::from_reason(
                "Qwen4 draft: the last verify was not committed",
            ));
        }
        self.flush_pending_metal_state("qwen4::draft::linear_fallback")?;
        let position = self.decoder.history.len();
        if usize::try_from(self.context.logical_len()).ok() != Some(position) {
            return Err(Error::from_reason(format!(
                "Qwen4 draft: the draft context ends at {}, the target at {position}",
                self.context.logical_len()
            )));
        }
        let temperature = params
            .sampling_config
            .unwrap_or_default()
            .temperature
            .unwrap_or(1.0);
        let greedy = is_greedy_temperature(temperature);
        #[cfg(any(test, feature = "test-hooks"))]
        if !greedy
            && !confident
            && !self.run_propose_before_drawn
            && self.forced.is_none()
            && let Some(drawn) = self.drawn.as_mut()
        {
            let (ids, rows) = drawn(anchor);
            return Ok(Proposed {
                ids,
                sparse: rows,
                device_sparse: None,
                confidence: None,
            });
        }
        let device_path = params.repetition_penalty == 1.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        let mut confidence = None;
        // Start background SSD/page-cache prefetch for the anchor embedding +
        // PLE n-gram rows before dispatching the 5-layer DFlash2 GPU forward.
        if (anchor as usize) < self.decoder.config.vocab_size {
            let _ = self.decoder.prefetch_window_rows(&[anchor], &[], true);
        }
        // Project only the needed proposal rows on BOTH Metal and CUDA (3 rows
        // instead of 8 -> 2.67x less LM-head compute on output.weight).
        let limit = head_limit;
        let (path, mut rows) = self.draft.propose_with(
            &mut self.decoder.draft_view_with_limit(limit),
            self.context,
            anchor,
            DFLASH2_DRAFT_PROPOSALS,
            temperature,
            device_path,
            if confident {
                Some(&mut confidence)
            } else {
                None
            },
            rng,
        )?;
        let mut device_sparse = None;
        let ids: Vec<u32> = match path {
            SelectorPath::Device(ids) => {
                if let Some(values) = confidence.as_ref() {
                    MxArray::eval_arrays(&[&ids, values])?;
                }
                ids.to_uint32()?.to_vec()
            }
            SelectorPath::Host(ids) => ids.into_iter().map(|id| id as u32).collect(),
            SelectorPath::Sampled { ids, rows: drawn } => {
                if keep_device_sparse {
                    // Keep `DeviceSparseRows` GPU-resident for `submit_sampled_rows`:
                    // evaluate `ids` + optional `confidence` + sparse tensors in one sync
                    // and avoid `drawn.host()` readback + re-upload.
                    let mut to_eval: Vec<&MxArray> = vec![&ids, &drawn.ids, &drawn.probs];
                    if let Some(values) = confidence.as_ref() {
                        to_eval.push(values);
                    }
                    MxArray::eval_arrays(&to_eval)?;
                    device_sparse = Some(drawn);
                    ids.to_uint32()?.to_vec()
                } else {
                    if let Some(values) = confidence.as_ref() {
                        MxArray::eval_arrays(&[&ids, values, &drawn.ids, &drawn.probs])?;
                    }
                    rows = drawn.host()?;
                    ids.to_uint32()?.to_vec()
                }
            }
        };
        let confidence = match confidence {
            Some(values) => Some(values.to_float32()?.to_vec()),
            None => None,
        };
        #[cfg(any(test, feature = "test-hooks"))]
        let ids = match self.forced.as_mut() {
            Some(forced) => forced(position, &ids),
            None => ids,
        };
        #[cfg(any(test, feature = "test-hooks"))]
        let (ids, rows, device_sparse) = match self.drawn.as_mut().filter(|_| !greedy) {
            Some(drawn) => {
                let (d_ids, d_rows) = drawn(anchor);
                (d_ids, d_rows, None)
            }
            None => (ids, rows, device_sparse),
        };
        Ok(Proposed {
            ids,
            sparse: if greedy { Vec::new() } else { rows },
            device_sparse: if greedy { None } else { device_sparse },
            confidence,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_verified_states(
        &mut self,
        position: usize,
        tokens: Vec<u32>,
        states: Vec<DecoderState>,
        logits: MxArray,
        keep: usize,
        total_written: usize,
    ) -> Result<()> {
        if keep == 0 || keep > total_written || total_written != tokens.len() {
            return Err(Error::from_reason(format!(
                "Qwen4 draft commit keeps {keep} of {total_written} rows of a {}-row verify",
                tokens.len()
            )));
        }
        if !unsafe { mlx_sys::mlx_array_is_available(logits.as_raw_ptr()) } {
            if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                ssd_kv.sync_all_layers_for_commit("qwen4::draft::commit_verified_states")?;
            } else {
                crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                    "qwen4::draft::commit_verified_states",
                )?;
            }
        }
        let passes = self.decoder.take_hidden_taps();
        let rows = tapped_rows(&passes, position, position + keep)?;
        drop(passes);
        let end_len = position + keep;
        let stride = super::super::Inner::bf16_decode_checkpoint_stride();
        let mut boundary_capture: Option<(usize, super::super::prefix_state::Cell)> = None;
        if self.decoder.paged.is_some()
            && self.exclusive_decode_checkpoint.is_some()
            && position / stride < end_len / stride
            && !end_len.is_multiple_of(stride)
        {
            let boundary = (end_len / stride) * stride;
            let keep_b = boundary - position;
            if let Some(boundary_state) = keep_b.checked_sub(1).and_then(|idx| states.get(idx))
                && exclusive_checkpoint_fits_live(self.decoder, boundary)
            {
                let grid = self.decoder.prefill_slice_size();
                if let Ok(Some(cell)) = Decoder::cell_from_caches(
                    &boundary_state.caches,
                    grid,
                    false,
                    0,
                    Vec::new(),
                    0,
                    false,
                ) {
                    boundary_capture = Some((boundary, cell));
                }
            }
        }
        let state = states
            .into_iter()
            .nth(keep - 1)
            .ok_or_else(|| Error::from_reason("Qwen4 draft verify returned too few states"))?;
        if let Some(adapter) = self.decoder.paged.as_mut() {
            adapter
                .rollback_last_tokens((total_written - keep) as u32)
                .map_err(Error::from_reason)?;
        } else if self.decoder.ssd_kv.is_some() {
            self.decoder.abort_ssd_kv_prefetch();
            if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                if keep == total_written && ssd_kv.request_tokens().len() == position + keep {
                    ssd_kv.ensure_all_layers_gpu_quiescent_checked(
                        "qwen4::draft::commit_verified_states",
                    )?;
                    ssd_kv.check_writer_health()?;
                    ssd_kv.refresh_evicted_any_for_len(position + keep);
                } else {
                    let _ = ssd_kv.confirm_submitted_gpu_completed_checked(
                        "qwen4::draft::commit_verified_states",
                    )?;
                    ssd_kv.rollback_to_len(position + keep)?;
                }
            }
        }
        self.decoder.restore_state(state);
        self.decoder.note_ssd_kv_accepted_rows(keep);
        clear_completed_media_positions(self.decoder);
        let fused = self.draft.fuse_context(&rows)?;
        self.context
            .append(self.draft, &fused, position as i32, &tokens[..keep])?;
        flush_draft_context(self.context, "qwen4::draft::commit")?;
        if self.decoder.paged.is_some()
            && let Some((cp_seq, cp_slot)) = self.exclusive_decode_checkpoint.as_mut()
        {
            if let Some((boundary, cell)) = boundary_capture {
                if cp_slot.as_ref().is_none_or(|(_, prev, _)| boundary > *prev) {
                    **cp_slot = Some((*cp_seq, boundary, cell));
                }
            } else if end_len > 0
                && end_len.is_multiple_of(stride)
                && cp_slot.as_ref().is_none_or(|(_, prev, _)| end_len > *prev)
                && exclusive_checkpoint_fits_live(self.decoder, end_len)
            {
                let grid = self.decoder.prefill_slice_size();
                if let Ok(Some(cell)) = self.decoder.cell(grid) {
                    **cp_slot = Some((*cp_seq, end_len, cell));
                }
            }
        }
        Ok(())
    }

    fn commit_tree_states_impl(&mut self, accepted_nodes: &[usize]) -> Result<()> {
        let verified = self
            .verified
            .take()
            .ok_or_else(|| Error::from_reason("Qwen4 draft tree commit has no verify"))?;
        let Verified::States {
            position,
            tokens,
            states,
            logits,
            pre_state,
        } = verified
        else {
            return Err(Error::from_reason(
                "Qwen4 draft states tree commit called on a non-states verify",
            ));
        };
        let rollback = |decoder: &mut Decoder,
                        position: usize,
                        token_len: usize,
                        pre_state: Option<Box<DecoderState>>|
         -> Result<()> {
            decoder.abort_ssd_kv_prefetch();
            crate::array::synchronize();
            let _ = decoder.take_hidden_taps();
            if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                ssd_kv.rollback_to_len(position)?;
            } else if let Some(adapter) = decoder.paged.as_mut() {
                adapter
                    .rollback_last_tokens(token_len as u32)
                    .map_err(Error::from_reason)?;
            }
            if let Some(pre) = pre_state {
                decoder.restore_state(*pre);
            }
            decoder.clear_ssd_kv_prefetch_history();
            Ok(())
        };
        if accepted_nodes.is_empty() {
            return rollback(self.decoder, position, tokens.len(), pre_state);
        }
        if tokens.len() != 1 || accepted_nodes != [0] {
            let _ = rollback(self.decoder, position, tokens.len(), pre_state);
            return Err(Error::from_reason(format!(
                "Qwen4 draft SSD fallback tree commit invalid accepted_nodes {accepted_nodes:?} for T={}",
                tokens.len()
            )));
        }
        drop(pre_state);
        self.commit_verified_states(position, tokens, states, logits, 1, 1)
    }
}

impl DsparkStepper for DraftStepper<'_> {
    fn device_sampled_rows(&self) -> bool {
        let supported = unsafe { mlx_sys::mlx_dflash2_sampled_rows_supported() };
        #[cfg(any(test, feature = "test-hooks"))]
        {
            supported && self.drawn.is_none()
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            supported
        }
    }

    fn supports_fused_greedy_verify(&self) -> bool {
        self.decoder.supports_lm_head_greedy()
            && !(!self.decoder.has_kv_pool() && super::super::cuda_qwen4_fast_enabled())
    }

    /// The draft's whole block; the engine gets at most `rows - 1` of it.
    fn propose(
        &mut self,
        anchor_id: u32,
        max_len: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
    ) -> Result<DsparkProposal> {
        let want = max_len.min(self.rows - 1);
        let limit = (want > 0 && want < DFLASH2_DRAFT_PROPOSALS).then_some(want);
        let keep_device_sparse = self.device_sampled_rows()
            && self.decoder.config.vocab_size <= (1 << 24)
            && crate::engine::dspark_turn::sampled_rows_take(params);
        self.decoder
            .maybe_begin_ssd_kv_step_ahead_before_propose(want + 1)?;
        let block = match self.propose_block_limited(
            anchor_id,
            params,
            rng,
            false,
            limit,
            keep_device_sparse,
        ) {
            Ok(block) => block,
            Err(err) => {
                self.decoder.abort_ssd_kv_prefetch();
                return Err(err);
            }
        };
        Ok(block.proposal(want))
    }

    fn verify_greedy(&mut self, verify_ids: &[u32]) -> Result<MxArray> {
        if self.verified.is_some() {
            return Err(Error::from_reason(
                "Qwen4 draft: the last verify was not committed",
            ));
        }
        if verify_ids.is_empty() || verify_ids.len() > self.rows {
            return Err(Error::from_reason(format!(
                "Qwen4 draft verifies 1-{} rows, not {}",
                self.rows,
                verify_ids.len()
            )));
        }
        self.flush_pending_metal_state("qwen4::draft::linear_fallback")?;
        let position = self.decoder.history.len();
        if let Some(barrier) = self.barrier.as_mut() {
            barrier.ensure_kv_headroom(self.decoder, position.saturating_add(verify_ids.len()))?;
        }
        let (argmax, states) = self.decoder.verify_chunk_greedy(verify_ids)?;
        self.verified = Some(Verified::States {
            position,
            tokens: verify_ids.to_vec(),
            states,
            logits: argmax.clone(),
            pre_state: None,
        });
        if argmax.dtype()? == DType::Int32 {
            Ok(argmax)
        } else {
            argmax.astype(DType::Int32)
        }
    }

    fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
        if self.verified.is_some() {
            return Err(Error::from_reason(
                "Qwen4 draft: the last verify was not committed",
            ));
        }
        if verify_ids.is_empty() || verify_ids.len() > self.rows {
            return Err(Error::from_reason(format!(
                "Qwen4 draft verifies 1-{} rows, not {}",
                self.rows,
                verify_ids.len()
            )));
        }
        self.flush_pending_metal_state("qwen4::draft::linear_fallback")?;
        let position = self.decoder.history.len();
        if let Some(barrier) = self.barrier.as_mut() {
            barrier.ensure_kv_headroom(self.decoder, position.saturating_add(verify_ids.len()))?;
        }
        let logits = if !self.decoder.has_kv_pool() && super::super::cuda_qwen4_fast_enabled() {
            let (logits, ticket) = self.decoder.verify_chunk_deferred(verify_ids)?;
            self.verified = Some(Verified::Deferred {
                position,
                tokens: verify_ids.to_vec(),
                ticket,
            });
            logits
        } else {
            let (logits, states) = self.decoder.verify_chunk(verify_ids)?;
            self.verified = Some(Verified::States {
                position,
                tokens: verify_ids.to_vec(),
                states,
                logits: logits.clone(),
                pre_state: None,
            });
            logits
        };
        Ok(DsparkVerifyOutput {
            logits: logits.expand_dims(0)?,
        })
    }

    /// The target keeps the first `keep` verify rows (their state, the
    /// page cursor rolled back over the rest); their taps join the draft's
    /// context; the rejected rows' taps are dropped.
    fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
        let verified = self
            .verified
            .take()
            .ok_or_else(|| Error::from_reason("Qwen4 draft commit has no verify"))?;
        match verified {
            Verified::Deferred {
                position,
                tokens,
                ticket,
            } => {
                if keep == 0 || keep > total_written || total_written != tokens.len() {
                    return Err(Error::from_reason(format!(
                        "Qwen4 draft commit keeps {keep} of {total_written} rows of a {}-row verify",
                        tokens.len()
                    )));
                }
                let passes = self.decoder.take_hidden_taps();
                let rows = tapped_rows(&passes, position, position + keep)?;
                drop(passes);
                self.decoder
                    .commit_deferred_verify(ticket, keep, total_written)?;
                clear_completed_media_positions(self.decoder);
                let fused = self.draft.fuse_context(&rows)?;
                self.context
                    .append(self.draft, &fused, position as i32, &tokens[..keep])?;
                // Leave context append lazy on CUDA: `eval_boundary` flushes
                // caches + context + boundary token asynchronously via
                // `cuda_async_eval`, overlapping commit with next `propose`.
                Ok(())
            }
            Verified::States {
                position,
                tokens,
                states,
                logits,
                pre_state: _,
            } => self.commit_verified_states(position, tokens, states, logits, keep, total_written),
            Verified::TreeDeferred { .. } => Err(Error::from_reason(
                "Qwen4 draft linear commit called on a pending tree verify",
            )),
            Verified::TreeMetal {
                tree_len, ticket, ..
            } => {
                self.decoder.abort_tree_metal_checked(
                    self.seq,
                    tree_len,
                    ticket.gdn_in_place_mutated,
                    Some(ticket.start_fault_epoch),
                    None,
                );
                Err(Error::from_reason(
                    "Qwen4 draft linear commit called on a pending tree verify",
                ))
            }
        }
    }

    fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
        let target_tokens = self.decoder.history.len().saturating_add(rows);
        if target_tokens > self.decoder.context_window || target_tokens > self.effective_context {
            return Ok(false);
        }
        if let Some(barrier) = self.barrier.as_mut() {
            barrier.ensure_kv_headroom(self.decoder, target_tokens)?;
        }
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
            return Ok(target_tokens <= ssd_kv.max_tokens() as usize);
        }
        let Some(adapter) = self.decoder.paged.as_mut() else {
            return Ok(true);
        };
        Ok(adapter.reserve_rows(rows as u32).is_ok())
    }

    fn finish(mut self) -> Result<()> {
        self.decoder.abort_ssd_kv_prefetch();
        self.print_tree_stats();
        self.decoder.check_tree_commit_failed(self.seq)?;
        self.decoder
            .eval_and_quarantine_pending_tree_commit(self.seq, "qwen4::draft::finish")?;
        if !self.pending_metal_taps.is_empty() {
            let passes = std::mem::take(&mut self.pending_metal_taps);
            follow_history(self.draft, self.context, &passes, &self.decoder.history)?;
        }
        self.decoder.settle_cuda_pending_gdn()?;
        self.decoder.settle_metal_pending_gdn()?;
        if super::super::cuda_qwen4_fast_enabled() {
            self.decoder.sync_cuda_pending_states()?;
        }
        self.context.eval()?;
        Ok(())
    }

    fn eval_boundary(&self, token: &MxArray) {
        if self.decoder.has_pending_tree_commit() {
            return;
        }
        let mut arrays: Vec<&MxArray> = self
            .decoder
            .caches
            .iter()
            .flat_map(LayerCache::arrays)
            .collect();
        self.context.collect_arrays(&mut arrays);
        arrays.push(token);
        if super::super::cuda_qwen4_fast_enabled() {
            Decoder::cuda_async_eval(&arrays);
        } else {
            MxArray::async_eval_arrays(&arrays);
        }
    }

    fn supports_tree_verify(&self) -> bool {
        self.tree_active()
    }

    fn supports_sampled_tree_verify(&self) -> bool {
        self.tree_active() && crate::models::qwen3_5::verify_tree::sampled::sampled_tree_active()
    }

    fn observe_emitted_tokens(&mut self, tokens: &[u32]) {
        if (self.tree_enabled || self.metal_tree_enabled)
            && self.lookup_enabled
            && !tokens.is_empty()
        {
            if !self.lookup_prompt_synced
                && self.tree_cycles == 0
                && tokens == self.decoder.history.as_slice()
            {
                self.lookup_prompt_synced = true;
                self.lookup_index.sync_history(tokens);
            } else {
                self.lookup_prompt_synced = true;
                self.lookup_index.append(tokens);
            }
        }
    }

    fn verify_tree_greedy(
        &mut self,
        anchor: u32,
        max_nodes: usize,
        max_depth: usize,
    ) -> Result<DsparkTreeGreedyResult> {
        if self.metal_tree_enabled && self.decoder.positions.is_empty() {
            return self.verify_tree_metal_impl(anchor, max_nodes, max_depth);
        }
        self.verify_tree_greedy_impl(anchor, max_nodes, max_depth)
    }

    fn commit_tree(&mut self, accepted_nodes: &[usize], is_contiguous_prefix: bool) -> Result<()> {
        if matches!(self.verified, Some(Verified::TreeMetal { .. })) {
            return self.commit_tree_metal_impl(accepted_nodes, is_contiguous_prefix);
        }
        if matches!(self.verified, Some(Verified::States { .. })) {
            return self.commit_tree_states_impl(accepted_nodes);
        }
        self.commit_tree_impl(accepted_nodes, is_contiguous_prefix)
    }
}

/// Whether a turn that starts now runs the draft's cycle within `max_lanes`:
/// a draft is attached, the store holds every expert, its banks are filled,
/// and the concurrent turn count fits within `max_lanes`.
pub fn draft_turn_within(
    attached: bool,
    direct: bool,
    fill_done: bool,
    open_turns: usize,
    max_lanes: usize,
) -> bool {
    attached && direct && fill_done && open_turns <= max_lanes.clamp(1, super::super::MAX_LANES)
}

/// Whether a turn that starts now runs the draft's cycle: a draft is
/// attached, the store holds every expert, its banks are filled, and the
/// concurrent turn count fits within `MAX_LANES` (8). Per-`SeqId` draft
/// contexts and batched `verify_lanes` / `propose_draft_batch` let up to
/// `MAX_LANES` concurrent turns draft together without disabling speculation.
pub fn draft_turn(attached: bool, direct: bool, fill_done: bool, open_turns: usize) -> bool {
    draft_turn_within(
        attached,
        direct,
        fill_done,
        open_turns,
        super::super::MAX_LANES,
    )
}

/// Loads the DFlash2 draft in `dir` for a target of config `c`: its config
/// is checked against the target before any tensor is read, and the loaded
/// model again.
pub fn load_draft(dir: &Path, c: &Config) -> Result<Arc<DFlash2Model>> {
    let refused = |reason: String| {
        Error::from_reason(format!(
            "Qwen4Exp load: the DFlash2 draft at {} does not serve this model: {reason}",
            dir.display()
        ))
    };
    let shape = draft_target_shape_of(c);
    let config = read_dflash2_config(dir).map_err(|error| refused(error.reason))?;
    config
        .validate_target(shape)
        .map_err(|error| refused(error.reason))?;
    if hidden_taps::draft_reads_next_mix(c)
        && config
            .target_layers
            .iter()
            .any(|&layer| layer + 1 >= c.num_hidden_layers)
    {
        return Err(refused(format!(
            "target_layer_ids {:?} requires layer + 1 < {} for NextAttnMix taps",
            config.target_layers, c.num_hidden_layers
        )));
    }
    let (mut model, _) = load_dflash2(dir).map_err(|error| refused(error.reason))?;
    model
        .validate_target(shape)
        .map_err(|error| refused(error.reason))?;
    model.configure_dense_execution();
    if (crate::accelerator::metal_ops_available() || crate::accelerator::cuda_ops_available())
        && c.vocab_size == 248_320
    {
        model.configure_qwen4_flash_next_draft_head();
    }
    Ok(Arc::new(model))
}

#[cfg(any(test, feature = "test-hooks"))]
pub type ChosenRows = (
    SeqId,
    Option<Vec<f32>>,
    [f64; DRAFT_VERIFY_ROWS - 1],
    usize,
    usize,
);

pub(super) fn seq_history_ref<'a>(
    active_seq: Option<SeqId>,
    decoder_history: &'a [u32],
    rows: &'a std::collections::HashMap<SeqId, DecoderState>,
    seq: SeqId,
) -> Option<&'a [u32]> {
    if active_seq == Some(seq) {
        Some(decoder_history)
    } else {
        rows.get(&seq).map(DecoderState::history)
    }
}

/// Previous 1D DFlash2 `q_max` confidence offer awaiting next-cycle outcome
/// observation into pooled [`VerifyBudget`].
struct LastQMaxOffer {
    position: usize,
    anchor: u32,
    sampled: bool,
    q_max: Vec<f32>,
}

fn observe_q_max_offer(budget: &mut VerifyBudget, offer: &LastQMaxOffer, history: &[u32]) {
    if offer.q_max.is_empty()
        || offer.position >= history.len()
        || history[offer.position] != offer.anchor
    {
        return;
    }
    let accepted = history
        .len()
        .saturating_sub(offer.position + 1)
        .min(offer.q_max.len());
    let mut labels = Vec::with_capacity((accepted + 1).min(offer.q_max.len()));
    for (pos, &q) in offer.q_max.iter().enumerate() {
        if pos < accepted {
            labels.push(BudgetLabel {
                position: pos,
                feature: logit_f64(f64::from(q)) as f32,
                accepted: true,
                cap: 1.0,
            });
        } else {
            labels.push(BudgetLabel {
                position: pos,
                feature: logit_f64(f64::from(q)) as f32,
                accepted: false,
                cap: 1.0,
            });
            break;
        }
    }
    if !labels.is_empty() {
        budget.observe(offer.sampled, &labels);
    }
}

/// Build cumulative 1D survival chances (`len <= cap`) from a [`WaveLaneSpec`]
/// so [`WaveCostModel::choose_joint_tree_allocation`] can evaluate 1D
/// `spec_rate / ar_rate` for [`SpeculativeHysteresis`].
fn chain_survival_chances(spec: &WaveLaneSpec<'_>) -> Vec<f32> {
    let cap = spec.cap.min(DRAFT_VERIFY_ROWS - 1);
    let mut out = Vec::with_capacity(cap);
    let mut surv = 1.0f64;
    for pos in 0..cap {
        let mut p = spec.kept[pos].clamp(0.0, 1.0);
        if let Some(conf) = spec.confidence.and_then(|c| c.get(pos).copied())
            && conf.is_finite()
        {
            let factor = (1.0 + CONFIDENCE_WEIGHT * (2.0 * f64::from(conf) - 1.0)).clamp(0.5, 1.5);
            p = (p * factor).clamp(0.0, 1.0);
        }
        surv *= p;
        if surv <= 0.0 {
            break;
        }
        out.push(surv as f32);
    }
    out
}

/// Maximum number of inactive (`!active_turn`) draft lanes permitted to retain
/// a warm `LookupIndex` (SAM) across turn boundaries so multi-turn conversations
/// reuse the 128K SAM incrementally while bounding idle CPU memory.
const MAX_WARM_IDLE_SAMS: usize = 2;

/// Maximum number of inactive (`!active_turn`) draft lanes permitted to retain
/// allocated 16K pre-RoPE [`DraftKvArchive`] GPU ring buffers (~80 MiB each).
const MAX_IDLE_ARCHIVES: usize = 4;

/// Minimum hard GPU memory budget (40 GiB) to enable the 16K Draft KV Archive
/// by default on CUDA fast hosts (`MLX_QWEN4_DRAFT_ARCHIVE` overrides).
const DRAFT_ARCHIVE_MIN_BUDGET_BYTES: u64 = 40 * 1024 * 1024 * 1024;

/// Speculative next-cycle 5-layer DFlash2 transition lattice (and on Metal,
/// deferred target tree commit) kicked asynchronously in ONE merged wave at
/// the end of solo/multi-lane tree commit so GPU execution overlaps CPU
/// detokenization, streaming emit, and scheduler planning.
pub struct TreeDecodeAhead {
    pub(super) anchor: u32,
    pub(super) committed: usize,
    pub(super) draft_slots: usize,
    pub(super) cands: MxArray,
    pub(super) scores: MxArray,
    /// `true` on Metal when `pending_tree_commit_flush` + dirty `pool_writes`
    /// were submitted asynchronously alongside `[cands, scores]` in the single
    /// merged CB and remain armed for checked GPU stream confirmation.
    pub(super) fused_pending_commit: bool,
    /// Cache-salt domain bound to `lookup_index` when this entry was committed.
    pub(super) cache_salt: u64,
    /// Exact `lookup_index.total_len()` immediately after commit appended
    /// `emitted_tokens` (`None` when lookup was disabled or empty).
    pub(super) lookup_synced_len: Option<usize>,
    /// Number of newly appended tokens to verify in O(1) at the tail of
    /// `req.token_history` before skipping full-history SAM `memcmp`.
    pub(super) lookup_tail_len: usize,
    /// `true` when commit inductively preserved `adapter.request_tokens() == history`.
    pub(super) frontier_verified: bool,
    /// `true` when eager append inductively preserved
    /// `lane.context.token_history() == history[..committed]`.
    pub(super) context_history_verified: bool,
    /// Host build + async-submit time of `propose_tree_lattice` paid inside
    /// commit, added to post-emit wait on consumption so `WaveCostModel`
    /// observes the true effective propose overhead without distortion.
    /// Refunded back to `live.record_{solo,multi}_tree_commit` on `Drop` if
    /// this entry is ever discarded unused.
    pub(super) build_elapsed: std::time::Duration,
    pub(super) live: Arc<super::super::live::Live>,
    pub(super) from_multi_lane: bool,
    pub(super) consumed: bool,
}

impl TreeDecodeAhead {
    pub(super) fn bytes_held(&self) -> u64 {
        (self.cands.nbytes() as u64).saturating_add(self.scores.nbytes() as u64)
    }
}

impl Drop for TreeDecodeAhead {
    fn drop(&mut self) {
        if !self.consumed && !self.build_elapsed.is_zero() {
            if self.from_multi_lane {
                self.live
                    .record_multi_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
            } else {
                self.live
                    .record_solo_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
            }
        }
    }
}

/// Keeps `build_elapsed` conserved between consuming a solo [`TreeDecodeAhead`]
/// and `live.record_solo_tree` without holding GPU tensor handles alive; if the
/// cycle exits early before `record_solo_tree`, refunds `build_elapsed` back to
/// the originating commit counter (`record_solo_tree_commit` or
/// `record_multi_tree_commit`).
pub(super) struct SoloDecodeAheadMetricsGuard {
    pub(super) live: Arc<super::super::live::Live>,
    pub(super) build_elapsed: std::time::Duration,
    pub(super) from_multi_lane: bool,
    pub(super) recorded: bool,
}

impl SoloDecodeAheadMetricsGuard {
    pub(super) fn new(
        live: Arc<super::super::live::Live>,
        build_elapsed: std::time::Duration,
        from_multi_lane: bool,
    ) -> Self {
        Self {
            live,
            build_elapsed,
            from_multi_lane,
            recorded: false,
        }
    }

    pub(super) fn disarm(&mut self) {
        self.recorded = true;
    }
}

impl Drop for SoloDecodeAheadMetricsGuard {
    fn drop(&mut self) {
        if !self.recorded && !self.build_elapsed.is_zero() {
            if self.from_multi_lane {
                self.live
                    .record_multi_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
            } else {
                self.live
                    .record_solo_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
            }
        }
    }
}

/// Per-lane prefetched DFlash2 lattice entry inside [`MultiLaneTreeDecodeAhead`].
pub(super) struct MultiLaneTreeDecodeAheadEntry {
    pub(super) anchor: u32,
    pub(super) committed: usize,
    pub(super) cands: MxArray,
    pub(super) scores: MxArray,
    /// Cache-salt domain bound to `lookup_index` when this entry was committed.
    pub(super) cache_salt: u64,
    /// Exact `lookup_index.total_len()` immediately after commit appended
    /// `emitted_tokens` (`None` when lookup was disabled or empty).
    pub(super) lookup_synced_len: Option<usize>,
    /// Number of newly appended tokens to verify in O(1) at the tail of
    /// `req.token_history` before skipping full-history SAM `memcmp`.
    pub(super) lookup_tail_len: usize,
    /// `true` when commit inductively preserved `adapter.request_tokens() == history`.
    pub(super) frontier_verified: bool,
    /// `true` when eager append inductively preserved
    /// `lane.context.token_history() == history[..committed]`.
    pub(super) context_history_verified: bool,
}

/// Speculative next-cycle batched 5-layer DFlash2 transition lattices kicked
/// asynchronously alongside target commit + eager draft context append in ONE
/// merged wave at the end of multi-lane tree commit (Metal and CUDA).
pub(in super::super) struct MultiLaneTreeDecodeAhead {
    pub(super) draft_slots: usize,
    /// Host build + async-submit time of `propose_tree_lattice_arrays_batched`
    /// paid inside multi-lane commit, added to post-emit wait on consumption so
    /// `WaveCostModel` observes the true effective propose overhead without
    /// distortion. Refunded back to `live.record_multi_tree_commit` on `Drop`
    /// if ever discarded unused.
    pub(super) build_elapsed: std::time::Duration,
    pub(super) live: Arc<super::super::live::Live>,
    pub(super) consumed: bool,
    pub(super) entries: std::collections::HashMap<SeqId, MultiLaneTreeDecodeAheadEntry>,
}

impl MultiLaneTreeDecodeAhead {
    pub(super) fn remove_seq(&mut self, seq: SeqId) {
        self.entries.remove(&seq);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn bytes_held(&self) -> u64 {
        self.entries.values().fold(0u64, |acc, entry| {
            acc.saturating_add(entry.cands.nbytes() as u64)
                .saturating_add(entry.scores.nbytes() as u64)
        })
    }
}

impl Drop for MultiLaneTreeDecodeAhead {
    fn drop(&mut self) {
        if !self.consumed && !self.build_elapsed.is_zero() {
            self.live
                .record_multi_tree_commit(self.build_elapsed.as_secs_f64() * 1e3);
        }
    }
}

/// Per-sequence DFlash2 speculative state (bounded by `max_lanes <= MAX_LANES = 8`).
pub(in super::super) struct DraftLane {
    pub(in super::super) context: DFlash2ContextCache,
    /// True while this sequence's open turn is actively drafting.
    pub(in super::super) active_turn: bool,
    /// Monotonic generation stamped on turn start/end and stepper activation
    /// for LRU retention of warm idle SAM lookup indices.
    pub(in super::super) last_used_gen: u64,
    /// Per-turn adaptive verify-length record.
    pub(in super::super) record: DraftRecord,
    /// Unread target hidden taps captured for this sequence (prefill slices or
    /// parked passes), bounded to the draft ring.
    pub(in super::super) pending_taps: Vec<TappedRows>,
    /// Pre-append rollback snapshot and pending taps saved across an async
    /// `follow_batch` so `restore_draft_handles` can still recover if Metal
    /// reports an error later during `eval_scheduled_draft_arrays`.
    pub(in super::super) pre_propose_rollback: Option<(DFlash2AppendRollback, Vec<TappedRows>)>,
    /// Online Suffix Automaton (SAM) prompt/generation n-gram lookup index for
    /// scheduled solo verify trees and multi-lane waves (`MIN_MATCH = 3..64`).
    pub(in super::super) lookup_index: LookupIndex,
    /// Cache-isolation domain (`cache_salt`) bound to `lookup_index`.
    pub(in super::super) lookup_cache_salt: u64,
    /// Cache-isolation domain (`cache_salt`) bound to `context.archive` for
    /// cross-turn `ram_state` archive adoption.
    pub(in super::super) archive_cache_salt: u64,
    /// Online calibration of SAM lookup vs DFlash2 draft acceptance.
    pub(in super::super) lookup_acceptance: LookupAcceptance,
    /// Previous multi-lane SAM lookup offer awaiting next-cycle calibration.
    pub(in super::super) last_lookup_offer: Option<LastLookupOffer>,
    /// Previous 1D DFlash2 `q_max` confidence offer awaiting pooled `VerifyBudget` observation.
    last_q_max: Option<LastQMaxOffer>,
    /// Online per-depth verify tree acceptance calibration.
    pub(in super::super) verify_budget: VerifyBudget,
    /// True when the previous solo verify cycle accepted every offered draft
    /// token (Condition 1 of the zero-training Chain-32 gate).
    pub(in super::super) last_full_accept: bool,
    /// Open uncommitted Metal solo verify-tree cycle for this sequence.
    pub(in super::super) open_tree: Option<tree_metal::OpenMetalSoloTree>,
    /// Speculative next-cycle 5-layer DFlash2 lattice prefetched asynchronously
    /// at the end of solo/multi-lane tree commit (Metal and CUDA).
    pub(in super::super) tree_decode_ahead: Option<TreeDecodeAhead>,
}

impl DraftLane {
    fn new_for_config(config: &crate::models::qwen3_5::dflash2::DFlash2Config) -> Self {
        Self {
            context: DFlash2ContextCache::new_with_guard_slots(config, DRAFT_RING_GUARD_SLOTS),
            active_turn: false,
            last_used_gen: 0,
            record: DraftRecord::new(),
            pending_taps: Vec::new(),
            pre_propose_rollback: None,
            lookup_index: LookupIndex::new(),
            lookup_cache_salt: 0,
            archive_cache_salt: 0,
            lookup_acceptance: LookupAcceptance::new(),
            last_lookup_offer: None,
            last_q_max: None,
            verify_budget: VerifyBudget::new(),
            last_full_accept: false,
            open_tree: None,
            tree_decode_ahead: None,
        }
    }

    fn new_with_archive(model: &DFlash2Model, archive_cap: Option<usize>) -> Self {
        let mut lane = Self::new_for_config(&model.config);
        if let Some(cap) = archive_cap {
            lane.context.enable_archive(cap);
        }
        lane
    }

    fn restore_rollback(&mut self) -> Result<()> {
        self.tree_decode_ahead = None;
        if let Some((rollback, mut prev_taps)) = self.pre_propose_rollback.take() {
            if let Err(err) = self.context.restore_append_rollback(rollback) {
                self.context.reset();
                self.pending_taps.clear();
                return Err(err);
            }
            if !prev_taps.is_empty() {
                prev_taps.append(&mut self.pending_taps);
                self.pending_taps = prev_taps;
            }
        } else {
            self.context.restore_pre_propose_handles();
        }
        Ok(())
    }

    pub(super) fn push_taps(&mut self, passes: Vec<TappedRows>, keep: usize) {
        push_bounded_taps(&mut self.pending_taps, passes, keep);
    }

    fn bytes_held(&self) -> u64 {
        let mut arrays = Vec::new();
        self.context.collect_arrays(&mut arrays);
        let ctx_bytes: u64 = arrays.iter().map(|a| a.nbytes() as u64).sum();
        let tap_bytes: u64 = self
            .pending_taps
            .iter()
            .flat_map(|p| &p.hidden)
            .map(|a| a.nbytes() as u64)
            .sum();
        let ahead_bytes = self
            .tree_decode_ahead
            .as_ref()
            .map_or(0, TreeDecodeAhead::bytes_held);
        ctx_bytes
            .saturating_add(tap_bytes)
            .saturating_add(ahead_bytes)
    }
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

/// Per-lane suffix-automaton (SAM) prompt-lookup hit for `c>=2` `propose_draft_batch`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SamBatchHit {
    match_len: usize,
    tokens: Vec<u32>,
    /// True when this lane qualifies to emit SAM directly without DFlash2:
    /// - Greedy: `match_len >= 12 && available_after_match >= 2`
    /// - Sampled: `match_len >= 16 && available_after_match >= 2`
    direct_override: bool,
    /// True when a greedy lane has `match_len >= 6 && available_after_match >= 2`
    /// and can substitute SAM after DFlash2 if `sam[0] == dflash[0]`.
    greedy_agree_candidate: bool,
}

fn query_sam_batch_hit(
    lookup_index: &LookupIndex,
    cap: usize,
    greedy: bool,
    vocab_size: usize,
) -> Option<SamBatchHit> {
    let cap = cap.min(DRAFT_VERIFY_ROWS - 1);
    if cap < SAM_BATCH_MIN_AVAILABLE || vocab_size == 0 {
        return None;
    }
    let info = lookup_index.match_info();
    if info.available_after_match < SAM_BATCH_MIN_AVAILABLE {
        return None;
    }
    let direct_override = if greedy {
        info.match_len >= SAM_BATCH_GREEDY_STRONG_MATCH
    } else {
        info.match_len >= SAM_BATCH_SAMPLED_STRONG_MATCH
    };
    let greedy_agree_candidate = greedy && info.match_len >= SAM_BATCH_GREEDY_AGREE_MATCH;
    if !direct_override && !greedy_agree_candidate {
        return None;
    }
    let slice = lookup_index.proposal_slice(cap);
    if slice.len() < SAM_BATCH_MIN_AVAILABLE
        || !slice
            .iter()
            .all(|&tok| (tok as usize) < vocab_size && i32::try_from(tok).is_ok())
    {
        return None;
    }
    Some(SamBatchHit {
        match_len: info.match_len,
        tokens: slice.to_vec(),
        direct_override,
        greedy_agree_candidate,
    })
}

fn sam_should_override_after_dflash(
    hit: &SamBatchHit,
    greedy: bool,
    dflash_first: Option<u32>,
) -> Option<LookupAgreement> {
    if greedy {
        let agrees = dflash_first.is_some() && dflash_first == hit.tokens.first().copied();
        if hit.direct_override || (hit.greedy_agree_candidate && agrees) {
            Some(if agrees {
                LookupAgreement::Top
            } else {
                LookupAgreement::Unknown
            })
        } else {
            None
        }
    } else if hit.direct_override {
        Some(LookupAgreement::Unknown)
    } else {
        None
    }
}

fn sam_kept_rates(
    acceptance: &LookupAcceptance,
    samples: bool,
    match_len: usize,
    agreement: LookupAgreement,
    sam_len: usize,
) -> [f64; DRAFT_VERIFY_ROWS - 1] {
    let mut kept = [0.0f64; DRAFT_VERIFY_ROWS - 1];
    let len = sam_len.min(DRAFT_VERIFY_ROWS - 1);
    for (depth, slot) in kept.iter_mut().take(len).enumerate() {
        *slot = f64::from(acceptance.rate(samples, match_len, depth, agreement)).clamp(0.0, 1.0);
    }
    kept
}

fn build_sam_sparse_dists(tokens: &[u32], vocab_size: usize) -> Result<Vec<SparseDistribution>> {
    let mut dists = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        dists.push(SparseDistribution::from_parts(
            vec![tok as i32],
            vec![1.0],
            vocab_size,
        )?);
    }
    Ok(dists)
}

fn build_sam_proposal(
    tokens: &[u32],
    eff_cap: usize,
    greedy: bool,
    vocab_size: usize,
) -> Result<DsparkProposal> {
    let take = eff_cap.min(tokens.len());
    if take == 0 {
        return Ok(empty_proposal());
    }
    let slice = &tokens[..take];
    let draft_ids: Vec<i32> = slice.iter().map(|&tok| tok as i32).collect();
    let draft_sparse_dists = if greedy {
        Vec::new()
    } else {
        build_sam_sparse_dists(slice, vocab_size)?
    };
    Ok(DsparkProposal {
        draft_ids,
        device_draft_ids: None,
        device_draft_sparse: None,
        draft_dists: Vec::new(),
        draft_sparse_dists,
        keep_probabilities: None,
    })
}

/// The draft beside the model's sequences: the model and per-`SeqId` contexts
/// (bounded by `max_lanes <= MAX_LANES = 8`), plus a solo context for direct
/// non-scheduled runs.
pub struct DraftSlot {
    pub(in super::super) model: Arc<DFlash2Model>,
    lanes: std::collections::HashMap<SeqId, DraftLane>,
    last_seq: Option<SeqId>,
    /// Fallback context for non-scheduled / flat turns (`active_seq == None`).
    solo_context: DFlash2ContextCache,
    /// Persistent SAM lookup index for non-scheduled / flat turns (`active_seq == None`).
    solo_lookup_index: LookupIndex,
    /// Cache-isolation domain (`cache_salt`) bound to `solo_lookup_index`.
    solo_lookup_cache_salt: u64,
    solo_seq: Option<SeqId>,
    /// Monotonic counter stamped onto `DraftLane::last_used_gen` for LRU idle SAM capping.
    sam_use_gen: u64,
    /// Most recent `speculative` admission flag observed in
    /// `scheduled_state_candidate_bytes` per candidate `SeqId`, consumed when
    /// `scheduled_turn_opened(seq)` runs so pure autoregressive turns never
    /// occupy a draft lane slot in `open_draft_turns`.
    pending_candidate_speculative: std::sync::Mutex<std::collections::HashMap<SeqId, bool>>,
    /// Open scheduled turns admitted as speculative/draft-eligible (excluding
    /// pure autoregressive turns), so an open AR peer never forces the first
    /// speculative request to pay for a 2nd draft lane while the reserved lane
    /// is free.
    open_draft_turns: std::collections::HashSet<SeqId>,
    /// Per-`L` (`L in 1..=MAX_LANES`) concurrency-aware MoE verify/propose cost
    /// model for joint ragged wave row selection.
    cost_model: WaveCostModel,
    /// Per-`(lanes, ctx_bucket)` speculative-vs-AR hysteresis controller.
    pub(in super::super) hysteresis: SpeculativeHysteresis,
    /// One-shot passthrough set when multi-lane VerifyTree skipped proposal via
    /// [`Self::hysteresis`] (or `[1; L]` AR decision) so the same scheduler
    /// wave's fallback `propose_draft_batch` returns 0-draft AR directly without
    /// double-decrementing cooldown or re-running DFlash2.
    pub(in super::super) hysteresis_ar_passthrough: bool,
    /// Persistent online acceptance calibration for VerifyTree + SAM lookup
    /// across turns.
    lookup_acceptance: LookupAcceptance,
    verify_budget: VerifyBudget,
    /// Open uncommitted scheduled solo CUDA VerifyTree cycle (if any).
    pub(in super::super) pending_solo_tree: Option<tree_cuda::PendingScheduledSoloTree>,
    /// Open uncommitted scheduled multi-lane CUDA VerifyTree wave (if any).
    pub(in super::super) pending_multi_lane_tree: Option<tree_cuda::PendingScheduledMultiLaneTree>,
    /// Open uncommitted scheduled multi-lane Metal VerifyTree wave (if any).
    pub(in super::super) pending_multi_lane_tree_metal:
        Option<tree_metal_lanes::PendingScheduledMultiLaneTreeMetal>,
    /// Speculative next-cycle batched DFlash2 transition lattices prefetched
    /// asynchronously at the end of multi-lane tree commit (Metal and CUDA).
    pub(in super::super) multi_lane_tree_decode_ahead: Option<MultiLaneTreeDecodeAhead>,
    /// Per-turn scheduled solo CUDA VerifyTree phase timings & acceptance stats.
    pub(in super::super) solo_tree_stats: tree_cuda::SoloTreeStats,
    /// Per-lane-count scheduled multi-lane CUDA VerifyTree phase timings & acceptance stats.
    pub(in super::super) multi_tree_stats: tree_cuda::MultiTreeStats,
    /// Latest periodic Design B BF16 decode checkpoint captured during an
    /// exclusive paged speculative turn (stored into `prefix_states` when
    /// `run_paged_speculative_decode` finishes).
    pub(in super::super) exclusive_decode_checkpoint:
        Option<(SeqId, usize, super::super::prefix_state::Cell)>,
    pub(in super::super) tree_enabled: bool,
    pub(in super::super) lookup_enabled: bool,
    pub(in super::super) chain32_enabled: bool,
    pub(in super::super) draft_archive_enabled: bool,
    pub(in super::super) draft_archive_multi_lane: bool,
    pub(in super::super) draft_archive_cap: usize,
    /// Staged adopted pre-RoPE archive rescued during `prime_prefix_state_inner`
    /// (before `reset_draft_lane_context` wipes a reused `seq` or adopted from
    /// an inactive peer) and attached onto `lane.context` AFTER
    /// `restore_dflash2_context` in `begin_draft_turn` / `draft_stepper`.
    staged_adopted_archives: std::collections::HashMap<SeqId, StagedAdoptedArchive>,
    pub(in super::super) tree_fixed_max_nodes: Option<usize>,
    pub(in super::super) tree_cost_model: TreeCostModel,
    /// Tests put this confidence in place of the draft's.
    #[cfg(any(test, feature = "test-hooks"))]
    pub confidence: Option<Vec<f32>>,
    /// Per rows rule call: (sequence, confidence, kept rates, ceiling, rows).
    #[cfg(any(test, feature = "test-hooks"))]
    pub chosen: Vec<ChosenRows>,
    /// Tests put their proposals in place of the draft's, as
    /// [`DraftStepper::forced`].
    #[cfg(any(test, feature = "test-hooks"))]
    pub forced: Option<Box<dyn FnMut(usize, &[u32]) -> Vec<u32>>>,
    /// Per turn start: (sequence, the switch's answer).
    #[cfg(any(test, feature = "test-hooks"))]
    pub starts: Vec<(SeqId, bool)>,
    /// Per scheduled proposal: (sequence, anchor row, drafted).
    #[cfg(any(test, feature = "test-hooks"))]
    pub proposals: Vec<(SeqId, usize, bool)>,
    /// Per proposal the draft made: (sequence, anchor row, proposals
    /// handed to the engine).
    #[cfg(any(test, feature = "test-hooks"))]
    pub offered: Vec<(SeqId, usize, usize)>,
    /// Tests put their drawn proposals and rows in place of the draft's on
    /// a sampled turn, as [`DraftStepper::drawn`], from the anchor.
    #[cfg(any(test, feature = "test-hooks"))]
    pub drawn: Option<Box<dyn FnMut(u32) -> (Vec<u32>, Vec<SparseDistribution>)>>,
    /// One-shot variant of [`Self::drawn`]: consumed on the first proposal so
    /// subsequent cycles run the real draft model on the recovered context.
    #[cfg(any(test, feature = "test-hooks"))]
    pub drawn_once: Option<Box<dyn FnOnce(u32) -> (Vec<u32>, Vec<SparseDistribution>)>>,
    /// When set, each scheduled proposal records a clone of the synced draft
    /// context right before the proposal runs.
    #[cfg(any(test, feature = "test-hooks"))]
    pub capture_context: bool,
    /// Synced draft contexts captured when [`Self::capture_context`] is true.
    #[cfg(any(test, feature = "test-hooks"))]
    pub captured_contexts: Vec<DFlash2ContextCache>,
    /// Tests make the proposal at this many proposals made fail.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fail_at: Option<usize>,
    /// Number of batched multi-lane `propose_with_batched` waves executed.
    #[cfg(any(test, feature = "test-hooks"))]
    pub batched_propose_waves: u64,
    /// One-shot test fault injection: fail `submit_sampled_tree_rows` for this
    /// sequence during Step 7 of a scheduled multi-lane CUDA VerifyTree wave.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fail_sampled_tree_submit_seq: Option<SeqId>,
}

impl DraftSlot {
    fn has_active_turn(&self) -> bool {
        self.lanes.values().any(|lane| lane.active_turn)
    }

    pub fn is_drafting(&self, seq: SeqId) -> bool {
        self.lanes.get(&seq).is_some_and(|lane| lane.active_turn)
    }

    /// Record the start of an actual executed verify wave (`verify_mtp`) with
    /// its true lane count (including anchor-only peers), total verified rows,
    /// and maximum lane context length (`max_ctx_len`).
    pub(in super::super) fn note_verify_wave_start(
        &mut self,
        actual_lanes: usize,
        actual_total_rows: usize,
        max_ctx_len: usize,
    ) {
        self.cost_model.start_verify_wave_ctx(
            actual_lanes,
            actual_total_rows,
            max_ctx_len,
            Instant::now(),
        );
    }

    /// Record completion of the in-flight verify wave at the `commit_mtp` host
    /// boundary (regardless of how many lanes committed `keep > 0` taps).
    pub(in super::super) fn note_verify_wave_complete(&mut self) {
        self.cost_model.complete_verify_wave(Instant::now());
    }

    /// Record completion of an in-flight lazy batched proposal wave once the
    /// scheduler's `eval_scheduled_draft_arrays` succeeds.
    pub(in super::super) fn note_propose_wave_complete(&mut self) {
        self.cost_model.complete_propose_wave(Instant::now());
    }

    /// Clear any pending lazy proposal timer on eval failure, retry, or release.
    pub(in super::super) fn clear_pending_propose(&mut self) {
        self.cost_model.clear_pending_propose();
    }

    /// Clear any pending verify and proposal timers (e.g. on verify failure or invalid commit).
    pub(in super::super) fn clear_pending_verify(&mut self) {
        self.cost_model.clear_pending_verify();
    }

    /// Mark that `commit_mtp` queued async checkpoint GPU work so the next
    /// proposal timing sample skips updating `propose_ms[L]`.
    pub(in super::super) fn mark_skip_next_propose_timing(&mut self) {
        self.cost_model.mark_skip_next_propose_timing();
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn propose_cost_for_test(&self, lanes: usize) -> f64 {
        self.cost_model.propose_cost(lanes)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn lane_has_pre_propose_rollback(&self, seq: SeqId) -> bool {
        self.lanes
            .get(&seq)
            .is_some_and(|lane| lane.pre_propose_rollback.is_some())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_lane_kept_for_test(&mut self, seq: SeqId, kept: [f64; DRAFT_VERIFY_ROWS - 1]) {
        if let Some(lane) = self.lanes.get_mut(&seq) {
            lane.record = DraftRecord::with_kept(kept);
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_lookup_enabled_for_test(&mut self, enabled: bool) {
        self.lookup_enabled = enabled;
    }

    fn next_sam_gen(&mut self) -> u64 {
        self.sam_use_gen = self.sam_use_gen.saturating_add(1);
        self.sam_use_gen
    }

    /// If `seq`'s lane does not already hold a SAM in `cache_salt` matching a
    /// prefix of `history`, reset on salt change and move (`std::mem::take`) the
    /// longest matching warm SAM from an inactive peer lane in the SAME
    /// `cache_salt` domain into `seq` (0 clones, 0 extra RAM).
    pub(super) fn adopt_matching_idle_lookup(
        &mut self,
        seq: SeqId,
        history: &[u32],
        cache_salt: u64,
    ) {
        adopt_matching_idle_lookup_in_lanes(&mut self.lanes, seq, history, cache_salt);
    }

    /// Keep at most [`MAX_WARM_IDLE_SAMS`] inactive lanes with non-zero SAM heap,
    /// releasing older inactive lanes via `LookupIndex::new()` (0 heap bytes).
    fn trim_idle_lookup_indices(&mut self) {
        trim_idle_lookup_indices_in_lanes(&mut self.lanes);
    }

    /// Keep at most [`MAX_IDLE_ARCHIVES`] inactive lanes + staged adopted
    /// archives with allocated 16K pre-RoPE [`DraftKvArchive`] GPU buffers,
    /// preserving freshly staged entries awaiting `begin_draft_turn` /
    /// `draft_stepper` while capping stale staged entries and releasing older
    /// idle lane archives (leaving their tiny `lookup_index` intact).
    fn trim_idle_archives(&mut self) {
        let staged: Vec<(SeqId, u64, bool, bool)> = self
            .staged_adopted_archives
            .iter()
            .map(|(&seq, entry)| {
                let is_active = self.lanes.get(&seq).is_some_and(|lane| lane.active_turn);
                let is_open = is_active || self.open_draft_turns.contains(&seq);
                (seq, entry.staged_gen, is_open, is_active)
            })
            .collect();
        let idle_lanes: Vec<(SeqId, u64)> = self
            .lanes
            .iter()
            .filter(|(_, lane)| !lane.active_turn && lane.context.archive_buffer_bytes() > 0)
            .map(|(&seq, lane)| (seq, lane.last_used_gen))
            .collect();
        let (evict_staged, evict_lanes) =
            select_idle_archive_evictions(&staged, &idle_lanes, MAX_IDLE_ARCHIVES);
        for victim_seq in evict_staged {
            self.staged_adopted_archives.remove(&victim_seq);
        }
        for victim_seq in evict_lanes {
            if let Some(lane) = self.lanes.get_mut(&victim_seq) {
                lane.context.clear_archive_buffers();
            }
        }
    }

    fn archive_cap_opt(&self) -> Option<usize> {
        self.draft_archive_enabled.then_some(self.draft_archive_cap)
    }

    /// Adopt the widest matching pre-RoPE [`DraftKvArchive`] from an inactive
    /// peer lane in the same `cache_salt` domain covering `history`, truncating
    /// it in O(1) to `history.len()` (0 GPU work) and attaching it onto `seq`.
    pub(super) fn adopt_matching_idle_archive(
        &mut self,
        seq: SeqId,
        history: &[u32],
        cache_salt: u64,
    ) {
        if !self.draft_archive_enabled || history.is_empty() {
            return;
        }
        let cached_len = history.len();
        let cached_i64 = cached_len as i64;
        let current_cov = self
            .lanes
            .get(&seq)
            .and_then(|l| l.context.archive_range())
            .filter(|&(s, e)| s < cached_i64 && cached_i64 <= e)
            .map_or(0, |(s, _)| cached_i64 - s);
        let donor = self
            .lanes
            .iter()
            .filter(|&(&peer, lane)| {
                peer != seq
                    && !lane.active_turn
                    && lane.archive_cache_salt == cache_salt
                    && lane.context.token_history().len() >= cached_len
                    && lane.context.token_history()[..cached_len] == history[..cached_len]
                    && lane.context.archive_covers(cached_i64)
            })
            .filter_map(|(&peer, lane)| {
                let (s, _) = lane.context.archive_range()?;
                let cov = cached_i64 - s;
                (cov > current_cov).then_some((cov, lane.last_used_gen, peer))
            })
            .max()
            .map(|(_, _, peer)| peer);
        if let Some(donor_seq) = donor
            && let Some(mut adopted) = self
                .lanes
                .get_mut(&donor_seq)
                .and_then(|d| d.context.take_archive())
        {
            adopted.truncate_to(cached_i64);
            if let Some(target_lane) = self.lanes.get_mut(&seq) {
                target_lane.context.attach_archive(adopted);
                target_lane.archive_cache_salt = cache_salt;
            }
        }
    }

    /// Attach a previously staged adopted archive (rescued during
    /// `prime_prefix_state_inner`) onto `seq`'s lane after
    /// `restore_dflash2_context`, or fall back to adopting from an inactive
    /// peer lane.
    fn attach_or_adopt_archive(&mut self, seq: SeqId, history: &[u32], cache_salt: u64) {
        if !self.draft_archive_enabled {
            self.staged_adopted_archives.remove(&seq);
            return;
        }
        if let Some(lane) = self.lanes.get_mut(&seq)
            && lane.archive_cache_salt != cache_salt
            && lane.context.archive_has_rows()
        {
            lane.context.clear_archive_buffers();
        }
        if let Some(StagedAdoptedArchive {
            mut archive,
            cached_len,
            cache_salt: salt,
            ..
        }) = self.staged_adopted_archives.remove(&seq)
            && salt == cache_salt
            && cached_len > 0
            && history.len() >= cached_len
            && let Some(target_lane) = self.lanes.get_mut(&seq)
        {
            let ctx_len = target_lane.context.logical_len().max(0) as usize;
            if ctx_len <= cached_len {
                let cached_i64 = cached_len as i64;
                let current_cov = target_lane
                    .context
                    .archive_range()
                    .filter(|&(s, e)| s < cached_i64 && cached_i64 <= e)
                    .map_or(0, |(s, _)| cached_i64 - s);
                let staged_cov = if archive.covers(cached_i64) {
                    cached_i64 - archive.start
                } else {
                    0
                };
                if staged_cov > current_cov {
                    archive.truncate_to(cached_i64);
                    target_lane.context.attach_archive(archive);
                    target_lane.archive_cache_salt = cache_salt;
                    return;
                }
            }
        }
        if let Some(lane) = self.lanes.get_mut(&seq) {
            lane.archive_cache_salt = cache_salt;
        }
        if !history.is_empty() {
            self.adopt_matching_idle_archive(seq, history, cache_salt);
        }
    }

    /// Bound `self.lanes` to `lane_cap` by evicting the oldest inactive lane
    /// before inserting `seq`.
    fn evict_inactive_lane_if_full(&mut self, seq: SeqId, lane_cap: usize) {
        let cap = lane_cap.clamp(1, super::super::MAX_LANES);
        if !self.lanes.contains_key(&seq) && self.lanes.len() >= cap {
            let victim = self
                .lanes
                .iter()
                .filter(|(id, lane)| !lane.active_turn && self.last_seq != Some(**id))
                .min_by_key(|&(&id, lane)| (lane.last_used_gen, id))
                .or_else(|| {
                    self.lanes
                        .iter()
                        .filter(|(_, lane)| !lane.active_turn)
                        .min_by_key(|&(&id, lane)| (lane.last_used_gen, id))
                })
                .map(|(id, _)| *id);
            if let Some(id) = victim {
                self.clear_multi_lane_decode_ahead_for(id);
                self.lanes.remove(&id);
            }
        }
    }

    pub(super) fn clear_multi_lane_decode_ahead_for(&mut self, seq: SeqId) {
        if let Some(ahead) = self.multi_lane_tree_decode_ahead.as_mut() {
            ahead.remove_seq(seq);
            if ahead.is_empty() {
                self.multi_lane_tree_decode_ahead = None;
            }
        }
    }
}

fn adopt_matching_idle_lookup_in_lanes(
    lanes: &mut std::collections::HashMap<SeqId, DraftLane>,
    seq: SeqId,
    history: &[u32],
    cache_salt: u64,
) {
    let Some(target) = lanes.get_mut(&seq) else {
        return;
    };
    if target.lookup_cache_salt != cache_salt {
        target.lookup_index = LookupIndex::new();
        target.lookup_cache_salt = cache_salt;
    }
    if history.is_empty() || target.lookup_index.matches_prefix(history) {
        return;
    }
    let donor = lanes
        .iter()
        .filter(|&(&peer, lane)| {
            peer != seq
                && !lane.active_turn
                && lane.lookup_cache_salt == cache_salt
                && lane.lookup_index.matches_prefix(history)
        })
        .max_by_key(|&(&peer, lane)| (lane.lookup_index.total_len(), lane.last_used_gen, peer))
        .map(|(&peer, _)| peer);
    if let Some(donor_seq) = donor {
        let adopted = if let Some(donor_lane) = lanes.get_mut(&donor_seq) {
            std::mem::take(&mut donor_lane.lookup_index)
        } else {
            return;
        };
        if let Some(target_lane) = lanes.get_mut(&seq) {
            target_lane.lookup_index = adopted;
            target_lane.lookup_cache_salt = cache_salt;
        }
    }
}

fn trim_idle_lookup_indices_in_lanes(lanes: &mut std::collections::HashMap<SeqId, DraftLane>) {
    let mut idle_warm: Vec<(u64, SeqId)> = lanes
        .iter()
        .filter(|(_, lane)| !lane.active_turn && lane.lookup_index.heap_bytes() > 0)
        .map(|(&seq, lane)| (lane.last_used_gen, seq))
        .collect();
    if idle_warm.len() <= MAX_WARM_IDLE_SAMS {
        return;
    }
    idle_warm.sort_unstable();
    let drop_count = idle_warm.len() - MAX_WARM_IDLE_SAMS;
    for &(_, victim_seq) in &idle_warm[..drop_count] {
        if let Some(lane) = lanes.get_mut(&victim_seq) {
            lane.lookup_index = LookupIndex::new();
        }
    }
}

impl super::super::Inner {
    /// Attaches the draft or takes it off. A scheduled turn runs its cycle
    /// only when [`draft_turn`] says so at the turn's start.
    pub fn set_draft(&mut self, draft: Option<Arc<DFlash2Model>>) -> Result<()> {
        let Some(model) = draft else {
            self.draft = None;
            self.prefix_states.clear_active_draft_windows();
            return self.decoder.set_hidden_taps(None);
        };
        model.validate_target(self.decoder.draft_target_shape())?;
        let cost_model = WaveCostModel::for_config(&self.decoder.config);
        let tree_cost_model = cost_model.tree_cost_model_for_lanes_ctx(1, 0);
        let default_archive = super::super::cuda_qwen4_fast_enabled()
            && self.memory_plan.hard_budget_bytes >= DRAFT_ARCHIVE_MIN_BUDGET_BYTES;
        let raw_archive_env = std::env::var("MLX_QWEN4_DRAFT_ARCHIVE").ok();
        let (draft_archive_enabled, draft_archive_multi_lane) =
            if !super::super::cuda_qwen4_fast_enabled() {
                (false, false)
            } else {
                match raw_archive_env.as_deref().map(str::trim) {
                    Some(v) if v.eq_ignore_ascii_case("solo") => (true, false),
                    Some(v) if v.eq_ignore_ascii_case("all") => (true, true),
                    _ => {
                        let enabled =
                            tree_cuda::env_flag_default("MLX_QWEN4_DRAFT_ARCHIVE", default_archive);
                        (enabled, enabled)
                    }
                }
            };
        let draft_archive_cap = DRAFT_ARCHIVE_CAP;
        let mut solo_context =
            DFlash2ContextCache::new_with_guard_slots(&model.config, DRAFT_RING_GUARD_SLOTS);
        if draft_archive_enabled {
            solo_context.enable_archive(draft_archive_cap);
        }
        self.prefix_states.clear_active_draft_windows();
        self.draft = Some(DraftSlot {
            solo_context,
            solo_lookup_index: LookupIndex::new(),
            solo_lookup_cache_salt: 0,
            lanes: std::collections::HashMap::new(),
            last_seq: None,
            solo_seq: None,
            sam_use_gen: 0,
            pending_candidate_speculative: std::sync::Mutex::new(std::collections::HashMap::new()),
            open_draft_turns: std::collections::HashSet::new(),
            cost_model,
            hysteresis: SpeculativeHysteresis::new(),
            hysteresis_ar_passthrough: false,
            lookup_acceptance: LookupAcceptance::new(),
            verify_budget: VerifyBudget::new(),
            pending_solo_tree: None,
            pending_multi_lane_tree: None,
            pending_multi_lane_tree_metal: None,
            multi_lane_tree_decode_ahead: None,
            solo_tree_stats: tree_cuda::SoloTreeStats::default(),
            multi_tree_stats: tree_cuda::MultiTreeStats::default(),
            exclusive_decode_checkpoint: None,
            tree_enabled: tree_cuda::env_flag_default("MLX_QWEN4_TREE", true),
            lookup_enabled: tree_cuda::env_flag_default("MLX_QWEN4_LOOKUP", true),
            chain32_enabled: tree_cuda::env_flag_default("MLX_QWEN4_CHAIN32", true),
            draft_archive_enabled,
            draft_archive_multi_lane,
            draft_archive_cap,
            staged_adopted_archives: std::collections::HashMap::new(),
            tree_fixed_max_nodes: tree_cuda::env_qwen4_tree_fixed_max_nodes(),
            tree_cost_model,
            model,
            #[cfg(any(test, feature = "test-hooks"))]
            confidence: None,
            #[cfg(any(test, feature = "test-hooks"))]
            chosen: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            forced: None,
            #[cfg(any(test, feature = "test-hooks"))]
            starts: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            proposals: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            offered: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            drawn: None,
            #[cfg(any(test, feature = "test-hooks"))]
            drawn_once: None,
            #[cfg(any(test, feature = "test-hooks"))]
            capture_context: false,
            #[cfg(any(test, feature = "test-hooks"))]
            captured_contexts: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            fail_at: None,
            #[cfg(any(test, feature = "test-hooks"))]
            batched_propose_waves: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            fail_sampled_tree_submit_seq: None,
        });
        Ok(())
    }

    /// The bytes the draft holds beside its weights now: every lane's context
    /// ring and pending taps plus the decoder's unread taps.
    pub fn draft_bytes_held(&self) -> u64 {
        let Some(slot) = self.draft.as_ref() else {
            return 0;
        };
        let mut arrays = Vec::new();
        slot.solo_context.collect_arrays(&mut arrays);
        let solo_bytes: u64 = arrays.iter().map(|a| a.nbytes() as u64).sum();
        let lane_bytes: u64 = slot.lanes.values().map(DraftLane::bytes_held).sum();
        let staged_archive_bytes: u64 = slot
            .staged_adopted_archives
            .values()
            .map(|entry| entry.archive.buffer_bytes())
            .sum();
        let multi_ahead_bytes = slot
            .multi_lane_tree_decode_ahead
            .as_ref()
            .map_or(0, MultiLaneTreeDecodeAhead::bytes_held);
        solo_bytes
            .saturating_add(lane_bytes)
            .saturating_add(staged_archive_bytes)
            .saturating_add(multi_ahead_bytes)
            .saturating_add(self.decoder.hidden_tap_bytes())
    }

    /// Live ring + pending tap bytes held for `seq` (including unread finished
    /// passes in `self.decoder.hidden_taps` while `seq` is active, excluding
    /// in-flight `running` taps covered by `pass_taps`).
    fn draft_lane_live_bytes(&self, seq: SeqId, lane: &DraftLane) -> u64 {
        let active_taps = if self.active_seq == Some(seq) {
            self.decoder
                .hidden_taps
                .as_ref()
                .map_or(0, hidden_taps::HiddenTaps::passes_bytes)
        } else {
            0
        };
        lane.bytes_held().saturating_add(active_taps)
    }

    /// Byte budget reserved for the single DFlash2 draft lane priced by
    /// `load_plan::lane_state` (`ring + pass_taps + kept_taps`). `MemoryPlan`
    /// deducts this only when sizing the KV pool, not from `dynamic_budget_bytes`,
    /// so `scheduled_state_capacity` and `state_room` deduct it directly.
    pub fn reserved_draft_lane_bytes(&self) -> u64 {
        let Some(slot) = self.draft.as_ref() else {
            return 0;
        };
        super::super::load_plan::DraftPrice::of(&self.decoder.config, &slot.model.config, 0).lane()
    }

    /// Per-lane ring + kept-taps budget charged for each concurrent drafted
    /// lane beyond the single lane reserved by [`Self::reserved_draft_lane_bytes`].
    pub fn extra_draft_lane_budget_bytes(&self) -> u64 {
        let Some(slot) = self.draft.as_ref() else {
            return 0;
        };
        let price =
            super::super::load_plan::DraftPrice::of(&self.decoder.config, &slot.model.config, 0);
        price.ring.saturating_add(price.kept_taps)
    }

    /// The single live draft lane covered by [`Self::reserved_draft_lane_bytes`]
    /// (deterministic: smallest `SeqId` among live `slot.lanes`, matching the
    /// first-admitted lane that received `0` extra candidate charge).
    fn reserved_draft_lane_seq(&self) -> Option<SeqId> {
        let slot = self.draft.as_ref()?;
        slot.lanes.keys().min().copied()
    }

    /// Live byte footprint of held draft rings and pending taps beyond the
    /// single DFlash2 lane reserved by [`Self::reserved_draft_lane_bytes`].
    pub fn extra_draft_state_bytes(&self) -> u64 {
        self.extra_draft_state_bytes_excluding(&[])
    }

    /// Projected [`Self::extra_draft_state_bytes`] after evicting `excluded`
    /// sequences, without mutating live draft lanes.
    pub(in super::super) fn extra_draft_state_bytes_excluding(&self, excluded: &[SeqId]) -> u64 {
        let Some(slot) = self.draft.as_ref() else {
            return 0;
        };
        let remaining_count = slot
            .lanes
            .keys()
            .filter(|seq| !excluded.contains(seq))
            .count();
        if remaining_count <= 1 {
            return 0;
        }
        let reserved = slot
            .lanes
            .keys()
            .copied()
            .filter(|seq| !excluded.contains(seq))
            .min();
        slot.lanes
            .iter()
            .filter(|&(&seq, _)| !excluded.contains(&seq) && Some(seq) != reserved)
            .fold(0u64, |acc, (&seq, lane)| {
                acc.saturating_add(self.draft_lane_live_bytes(seq, lane))
            })
    }

    /// Per-sequence share of [`Self::extra_draft_state_bytes`], so the sum
    /// across all sequences equals `extra_draft_state_bytes()` without double-counting.
    pub fn extra_draft_lane_held_bytes(&self, seq: SeqId) -> u64 {
        let Some(slot) = self.draft.as_ref() else {
            return 0;
        };
        if slot.lanes.len() <= 1 || self.reserved_draft_lane_seq() == Some(seq) {
            return 0;
        }
        slot.lanes
            .get(&seq)
            .map_or(0, |lane| self.draft_lane_live_bytes(seq, lane))
    }

    /// Record whether candidate `seq` requested speculation during scheduler
    /// memory admission so `draft_peer_opened` only tracks speculative turns in
    /// `open_draft_turns` (excluding pure autoregressive turns).
    pub(in super::super) fn note_draft_candidate_speculative(&self, seq: SeqId, speculative: bool) {
        let Some(slot) = self.draft.as_ref() else {
            return;
        };
        let mut pending = slot
            .pending_candidate_speculative
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if pending.len() >= 64 && !pending.contains_key(&seq) {
            pending.retain(|id, _| self.open_turns.contains(id));
        }
        pending.insert(seq, speculative);
    }

    /// Additional DFlash2 lane state budget charged when admitting a 2nd..4th
    /// concurrent drafted turn beyond the 1 lane reserved by
    /// [`Self::reserved_draft_lane_bytes`]. Accounts for both live `slot.lanes`
    /// and already-admitted speculative `open_draft_turns` (before their first
    /// prefill creates a `DraftLane`), while excluding pure autoregressive
    /// turns so an open AR peer never charges the first speculative request for
    /// a 2nd draft lane while the reserved lane is free.
    pub(in super::super) fn extra_draft_candidate_bytes(&self, seq: SeqId) -> u64 {
        let Some(slot) = self.draft.as_ref() else {
            return 0;
        };
        if self.reserved_draft_lane_seq() == Some(seq) {
            return 0;
        }
        let other_present = slot.lanes.keys().any(|&id| id != seq)
            || slot.open_draft_turns.iter().any(|&id| id != seq);
        if !other_present {
            return 0;
        }
        self.extra_draft_lane_budget_bytes()
            .saturating_sub(self.extra_draft_lane_held_bytes(seq))
    }

    /// Whether prefill chunks for `seq` should stream target hidden taps
    /// directly into the 16K pre-RoPE Draft KV Archive (keeping raw tap VRAM
    /// bounded to a single prefill chunk instead of accumulating 16K taps).
    pub(in super::super) fn draft_archive_streaming_enabled(&self, seq: SeqId) -> bool {
        self.draft.as_ref().is_some_and(|slot| {
            slot.draft_archive_enabled
                && (slot.is_drafting(seq)
                    || (self.exclusive_draft_armed && self.active_seq == Some(seq)))
        })
    }

    /// Stream one prefill chunk's finished target hidden `passes` directly into
    /// `seq`'s `DraftLane::context` (updating both the 16K pre-RoPE archive and
    /// the 2K sliding ring) and flush asynchronously on CUDA so `passes` can be
    /// dropped immediately after this chunk.
    ///
    /// Returns `true` when `passes` were consumed into `lane.context`.
    pub(in super::super) fn stream_prefill_taps_to_draft_archive(
        &mut self,
        seq: SeqId,
        passes: &[TappedRows],
    ) -> bool {
        if passes.is_empty() || !self.draft_archive_streaming_enabled(seq) {
            return false;
        }
        let Some(pass_end) = passes
            .last()
            .and_then(|p| p.rows().ok().map(|r| p.first + r))
        else {
            return false;
        };
        let seq_salt = self.resolved_seq_cache_salt(seq, None);
        let lane_cap = self.max_lanes;
        let exclusive_armed = self.exclusive_draft_armed;
        let active_seq = self.active_seq;
        let decoder_history = self.decoder.history.as_slice();
        let rows_map = &self.rows;
        let history = match seq_history_ref(active_seq, decoder_history, rows_map, seq) {
            Some(h) if pass_end <= h.len() => &h[..pass_end],
            _ => return false,
        };
        let Some(slot) = self.draft.as_mut() else {
            return false;
        };
        let archive_cap = slot.archive_cap_opt();
        if !slot.lanes.contains_key(&seq) {
            if !exclusive_armed {
                return false;
            }
            slot.evict_inactive_lane_if_full(seq, lane_cap);
            let mut lane = DraftLane::new_with_archive(&slot.model, archive_cap);
            lane.archive_cache_salt = seq_salt;
            slot.lanes.insert(seq, lane);
        }
        // Rehydrate any staged restored draft window BEFORE attaching an adopted
        // archive or streaming suffix taps so `restore_dflash2_context` does not
        // later wipe the streamed archive + context in `draft_stepper()`.
        if let Some(restored_window) = self.prefix_states.take_restored_draft_window(seq)
            && let Some(lane) = slot.lanes.get_mut(&seq)
        {
            let end = restored_window.end() as usize;
            if end > 0 && end <= history.len() && (lane.context.logical_len().max(0) as usize) < end
            {
                let mut fresh = DFlash2ContextCache::new_with_guard_slots(
                    &slot.model.config,
                    DRAFT_RING_GUARD_SLOTS,
                );
                if let Some(cap) = archive_cap {
                    fresh.enable_archive(cap);
                }
                let ring = std::mem::replace(&mut lane.context, fresh);
                match restored_window.restore_dflash2_context(ring, &slot.model, &history[..end]) {
                    Ok(restored) => {
                        lane.context = restored;
                        lane.pending_taps
                            .retain(|tap| tap.rows().ok().is_some_and(|r| tap.first + r > end));
                    }
                    Err(err) => {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp::prefix",
                            seq,
                            error = %err,
                            "failed to rehydrate DFlash2ContextCache from restored draft window in stream_prefill_taps_to_draft_archive; falling back to empty context"
                        );
                    }
                }
            }
        }
        // Attach any staged cross-turn adopted archive before streaming suffix
        // chunks on top of `cached_len`.
        let cached_prefix_len = passes.first().map_or(0, |p| p.first).min(history.len());
        if cached_prefix_len > 0 && slot.staged_adopted_archives.contains_key(&seq) {
            slot.attach_or_adopt_archive(seq, &history[..cached_prefix_len], seq_salt);
        }
        let model = Arc::clone(&slot.model);
        let Some(lane) = slot.lanes.get_mut(&seq) else {
            return false;
        };
        if let Some(cap) = archive_cap {
            lane.context.enable_archive(cap);
        }
        if lane.archive_cache_salt != seq_salt && lane.context.archive_has_rows() {
            lane.context.clear_archive_buffers();
        }
        lane.archive_cache_salt = seq_salt;
        let mut combined = std::mem::take(&mut lane.pending_taps);
        let prev_len = combined.len();
        combined.extend(passes.iter().cloned());
        if let Err(err) = follow_history_lazy(&model, &mut lane.context, &combined, history) {
            tracing::warn!(
                target: "mlx_core::qwen4_exp::draft_archive",
                seq,
                error = %err,
                "failed to stream prefill taps into DraftKvArchive; keeping pending taps"
            );
            combined.truncate(prev_len);
            lane.pending_taps = combined;
            return false;
        }
        if let Err(err) = flush_draft_context(&lane.context, "qwen4::draft::stream_archive") {
            tracing::warn!(
                target: "mlx_core::qwen4_exp::draft_archive",
                seq,
                error = %err,
                "failed to flush streamed DraftKvArchive; resetting context"
            );
            lane.context.reset();
            combined.truncate(prev_len);
            lane.pending_taps = combined;
            return false;
        }
        true
    }

    /// Rescue `seq`'s own live [`DraftKvArchive`] (and its `(token_history,
    /// archive_cache_salt)`) BEFORE `reset_draft_lane_context(seq)` wipes it on
    /// a `warm == false` `ram_state` resume reusing the same `seq`.
    pub(in super::super) fn rescue_same_seq_archive_for_reset(
        &mut self,
        seq: SeqId,
    ) -> Option<(DraftKvArchive, Vec<u32>, u64)> {
        let slot = self.draft.as_mut()?;
        if !slot.draft_archive_enabled {
            return None;
        }
        let lane = slot.lanes.get_mut(&seq)?;
        if lane.active_turn || !lane.context.archive_has_rows() {
            return None;
        }
        let history = lane.context.token_history().to_vec();
        let salt = lane.archive_cache_salt;
        let archive = lane.context.take_archive()?;
        Some((archive, history, salt))
    }

    /// Stage the widest matching pre-RoPE [`DraftKvArchive`] for `seq` at exact
    /// resumed prefix `tokens[..cached]` (`salt`), preferring a rescued
    /// same-`seq` archive when valid and otherwise adopting from an inactive
    /// peer lane. The staged archive is attached AFTER `restore_dflash2_context`
    /// in `begin_draft_turn` / `draft_stepper`.
    pub(in super::super) fn finalize_adopted_draft_archive(
        &mut self,
        seq: SeqId,
        cached_tokens: &[u32],
        cache_salt: u64,
        rescued_same_seq: Option<(DraftKvArchive, Vec<u32>, u64)>,
    ) {
        let Some(slot) = self.draft.as_mut() else {
            return;
        };
        slot.staged_adopted_archives.remove(&seq);
        if !slot.draft_archive_enabled || cached_tokens.is_empty() {
            return;
        }
        let cached_len = cached_tokens.len();
        let cached_i64 = cached_len as i64;
        let mut best: Option<(i64, DraftKvArchive)> = None;
        if let Some((archive, hist, salt)) = rescued_same_seq
            && salt == cache_salt
            && hist.len() >= cached_len
            && hist[..cached_len] == cached_tokens[..cached_len]
            && archive.covers(cached_i64)
        {
            best = Some((cached_i64 - archive.start, archive));
        }
        let best_cov = best.as_ref().map_or(0, |(cov, _)| *cov);
        let peer_donor = slot
            .lanes
            .iter()
            .filter(|&(&peer, lane)| {
                peer != seq
                    && !lane.active_turn
                    && lane.archive_cache_salt == cache_salt
                    && lane.context.token_history().len() >= cached_len
                    && lane.context.token_history()[..cached_len] == cached_tokens[..cached_len]
                    && lane.context.archive_covers(cached_i64)
            })
            .filter_map(|(&peer, lane)| {
                let (s, _) = lane.context.archive_range()?;
                let cov = cached_i64 - s;
                (cov > best_cov).then_some((cov, lane.last_used_gen, peer))
            })
            .max()
            .map(|(_, _, peer)| peer);
        if let Some(donor_seq) = peer_donor
            && let Some(adopted) = slot
                .lanes
                .get_mut(&donor_seq)
                .and_then(|d| d.context.take_archive())
        {
            best = Some((cached_i64 - adopted.start, adopted));
        }
        if let Some((_, mut archive)) = best {
            archive.truncate_to(cached_i64);
            let staged_gen = slot.next_sam_gen();
            slot.staged_adopted_archives.insert(
                seq,
                StagedAdoptedArchive {
                    archive,
                    cached_len,
                    cache_salt,
                    staged_gen,
                },
            );
        }
    }

    /// Drop any staged adopted archive for `seq` (e.g. when a turn closes or
    /// aborts without running `end_draft_turn`).
    pub(in super::super) fn clear_staged_adopted_archive(&mut self, seq: SeqId) {
        if let Some(slot) = self.draft.as_mut() {
            slot.staged_adopted_archives.remove(&seq);
        }
    }

    /// Move unread target taps from `self.decoder` onto `seq`'s `DraftLane` so
    /// switching sequences during interleaved prefills never mixes taps.
    pub(in super::super) fn drain_active_taps_to_lane(&mut self, seq: SeqId) {
        let passes = self.decoder.take_hidden_taps();
        if passes.is_empty() {
            return;
        }
        let Some(slot) = self.draft.as_mut() else {
            return;
        };
        let keep = slot
            .archive_cap_opt()
            .unwrap_or(0)
            .max(ring_rows(&slot.model));
        if let Some(lane) = slot.lanes.get_mut(&seq) {
            lane.push_taps(passes, keep);
        }
    }

    /// Resolve the active cache-isolation domain (`cache_salt`) for `seq`,
    /// preferring the live paged request binding, then SSD-KV owner binding,
    /// then request `params.cache_salt`, then `pending_turn_salt`, else `0`.
    pub(super) fn resolved_seq_cache_salt(&self, seq: SeqId, param_salt: Option<u64>) -> u64 {
        self.decoder
            .paged
            .as_ref()
            .and_then(|adapter| adapter.request_cache_salt_for(seq))
            .or_else(|| {
                self.ssd_kv_owner
                    .and_then(|(owner, salt)| (owner == seq).then_some(salt))
            })
            .or(param_salt)
            .or_else(|| self.pending_turn_salt.get())
            .unwrap_or(0)
    }

    /// Reset `seq`'s draft context and pending taps on a cold prefill or
    /// prefix-mismatch reset while keeping `active_turn` and target taps intact.
    pub(in super::super) fn reset_draft_lane_context(&mut self, seq: SeqId) {
        self.abort_scheduled_solo_verify_tree_impl(seq);
        self.abort_scheduled_solo_verify_tree_metal(seq);
        self.abort_scheduled_multi_lane_verify_tree_impl(&[seq]);
        self.abort_scheduled_multi_lane_verify_tree_metal(&[seq]);
        if let Some(slot) = self.draft.as_mut() {
            slot.clear_multi_lane_decode_ahead_for(seq);
            slot.staged_adopted_archives.remove(&seq);
            if let Some(lane) = slot.lanes.get_mut(&seq) {
                lane.context.reset();
                lane.pending_taps.clear();
                lane.pre_propose_rollback = None;
                lane.lookup_index = LookupIndex::new();
                lane.lookup_cache_salt = 0;
                lane.archive_cache_salt = 0;
                lane.last_lookup_offer = None;
                lane.last_q_max = None;
                lane.last_full_accept = false;
                lane.tree_decode_ahead = None;
            }
        }
    }

    /// Remove `seq`'s draft lane on turn release, preemption, or cold reset.
    pub(in super::super) fn reset_draft_lane(&mut self, seq: SeqId) {
        self.abort_scheduled_solo_verify_tree_impl(seq);
        self.abort_scheduled_solo_verify_tree_metal(seq);
        self.abort_scheduled_multi_lane_verify_tree_impl(&[seq]);
        self.abort_scheduled_multi_lane_verify_tree_metal(&[seq]);
        let turn_off = if let Some(slot) = self.draft.as_mut() {
            slot.clear_multi_lane_decode_ahead_for(seq);
            slot.lanes.remove(&seq);
            slot.staged_adopted_archives.remove(&seq);
            slot.open_draft_turns.remove(&seq);
            slot.pending_candidate_speculative
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&seq);
            if slot.last_seq == Some(seq) {
                slot.last_seq = slot.lanes.keys().next().copied();
            }
            if slot
                .exclusive_decode_checkpoint
                .as_ref()
                .is_some_and(|(cp_seq, _, _)| *cp_seq == seq)
            {
                slot.exclusive_decode_checkpoint = None;
            }
            !slot.has_active_turn()
        } else {
            false
        };
        if turn_off && !self.exclusive_draft_armed {
            self.decoder.draft_taps_off();
        }
    }

    /// Reset all per-sequence and solo draft contexts (on `ResetScope::Command`).
    pub(in super::super) fn reset_all_draft_lanes(&mut self) {
        if let Some(pending_seq) = self
            .draft
            .as_ref()
            .and_then(|s| s.pending_solo_tree.as_ref().map(|p| p.seq_id))
        {
            self.abort_scheduled_solo_verify_tree_impl(pending_seq);
        }
        let open_multi_seqs: Vec<SeqId> = self
            .draft
            .as_ref()
            .and_then(|s| s.pending_multi_lane_tree.as_ref())
            .map(|p| p.seq_ids())
            .unwrap_or_default();
        if !open_multi_seqs.is_empty() {
            self.abort_scheduled_multi_lane_verify_tree_impl(&open_multi_seqs);
        }
        let open_multi_metal_seqs: Vec<SeqId> = self
            .draft
            .as_ref()
            .and_then(|s| s.pending_multi_lane_tree_metal.as_ref())
            .map(|p| p.seq_ids())
            .unwrap_or_default();
        if !open_multi_metal_seqs.is_empty() {
            self.abort_scheduled_multi_lane_verify_tree_metal(&open_multi_metal_seqs);
        }
        let open_metal_seqs: Vec<SeqId> = self
            .draft
            .as_ref()
            .map(|slot| {
                slot.lanes
                    .iter()
                    .filter(|(_, lane)| lane.open_tree.is_some())
                    .map(|(&seq, _)| seq)
                    .collect()
            })
            .unwrap_or_default();
        for seq in open_metal_seqs {
            self.abort_scheduled_solo_verify_tree_metal(seq);
        }
        if let Some(slot) = self.draft.as_mut() {
            slot.multi_lane_tree_decode_ahead = None;
            slot.lanes.clear();
            slot.staged_adopted_archives.clear();
            slot.open_draft_turns.clear();
            slot.pending_candidate_speculative
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            slot.last_seq = None;
            slot.solo_context.reset();
            slot.solo_lookup_index = LookupIndex::new();
            slot.solo_lookup_cache_salt = 0;
            slot.solo_seq = None;
            slot.exclusive_decode_checkpoint = None;
            slot.cost_model.clear_pending_verify();
            slot.hysteresis.reset();
            slot.hysteresis_ar_passthrough = false;
        }
        self.decoder.draft_taps_off();
    }

    /// Restore saved pre-proposal ring handles (and any pre-append context +
    /// pending taps from an async `follow_batch`) for `seq` after a failed
    /// batched proposal before retrying solo.
    pub(in super::super) fn restore_draft_handles(&mut self, seq: SeqId) {
        let failed = if let Some(slot) = self.draft.as_mut() {
            slot.clear_pending_propose();
            slot.clear_multi_lane_decode_ahead_for(seq);
            if let Some(lane) = slot.lanes.get_mut(&seq) {
                lane.restore_rollback().err()
            } else {
                None
            }
        } else {
            None
        };
        if let Some(err) = failed {
            tracing::warn!(
                "Qwen4Exp draft: failed to restore rollback for seq {seq}: {err}; clearing draft lane"
            );
            self.reset_draft_lane(seq);
        }
    }

    /// Synchronously evaluate the draft context arrays for `seq_ids`.
    pub(in super::super) fn complete_draft_state(&self, seq_ids: &[SeqId]) -> Result<()> {
        let Some(slot) = self.draft.as_ref() else {
            return Ok(());
        };
        let mut arrays = Vec::new();
        for seq in seq_ids {
            if let Some(lane) = slot.lanes.get(seq) {
                lane.context.collect_arrays(&mut arrays);
            }
        }
        if !arrays.is_empty() {
            MxArray::eval_arrays(&arrays)?;
        }
        Ok(())
    }

    /// The live token history of `seq` (whether active in `decoder` or parked in `rows`).
    fn seq_history(&self, seq: SeqId) -> Option<&[u32]> {
        if self.active_seq == Some(seq) {
            Some(&self.decoder.history)
        } else {
            self.rows.get(&seq).map(DecoderState::history)
        }
    }

    /// The draft's stepper over the active sequence, `rows` rows a verify;
    /// `None` without a draft.
    pub fn draft_stepper(&mut self, rows: usize) -> Result<Option<DraftStepper<'_>>> {
        let effective_context = self.effective_context_limit();
        let physical_limit = self.physical_context_limit();
        let ssd_kv_plan = self.ssd_kv_plan;
        let turn_salt = self.pending_turn_salt.get().unwrap_or(0);
        let in_chat_barrier = self.in_chat_barrier;
        let active_seq = self.active_seq;
        let seq_salt = active_seq.map_or(turn_salt, |seq| self.resolved_seq_cache_salt(seq, None));
        let has_paged = self.decoder.paged.is_some();
        let exclusive_cp_seq = active_seq.filter(|&seq| {
            has_paged
                && self.design_b_bf16_enabled()
                && self
                    .prefix_states
                    .decode_tracks
                    .get(&seq)
                    .is_some_and(|t| t.reuse && !t.is_media)
        });
        let lane_cap = self.max_lanes;
        let Some(slot) = self.draft.as_mut() else {
            return Ok(None);
        };
        slot.exclusive_decode_checkpoint = None;
        let (context, lookup_index): (&mut DFlash2ContextCache, &mut LookupIndex) = if let Some(
            seq,
        ) =
            active_seq
        {
            slot.evict_inactive_lane_if_full(seq, lane_cap);
            slot.last_seq = Some(seq);
            let use_gen = slot.next_sam_gen();
            let archive_cap = slot.archive_cap_opt();
            if !slot.lanes.contains_key(&seq) {
                slot.lanes
                    .insert(seq, DraftLane::new_with_archive(&slot.model, archive_cap));
            }
            slot.adopt_matching_idle_lookup(seq, &self.decoder.history, seq_salt);
            slot.clear_multi_lane_decode_ahead_for(seq);
            let lane = slot
                .lanes
                .entry(seq)
                .or_insert_with(|| DraftLane::new_with_archive(&slot.model, archive_cap));
            lane.last_used_gen = use_gen;
            lane.tree_decode_ahead = None;
            if let Some(cap) = archive_cap {
                lane.context.enable_archive(cap);
            }
            let active_passes = self.decoder.take_hidden_taps();
            if !active_passes.is_empty() {
                let keep = archive_cap.unwrap_or(0).max(ring_rows(&slot.model));
                lane.push_taps(active_passes, keep);
            }
            if let Some(restored_window) = self.prefix_states.take_restored_draft_window(seq) {
                let end = restored_window.end() as usize;
                let history = self.decoder.history.as_slice();
                let already_covered = (lane.context.logical_len().max(0) as usize) >= end
                    && lane.context.token_history().get(..end) == history.get(..end);
                if !already_covered && end > 0 && end <= history.len() {
                    let mut fresh = DFlash2ContextCache::new_with_guard_slots(
                        &slot.model.config,
                        DRAFT_RING_GUARD_SLOTS,
                    );
                    if let Some(cap) = archive_cap {
                        fresh.enable_archive(cap);
                    }
                    let ring = std::mem::replace(&mut lane.context, fresh);
                    match restored_window.restore_dflash2_context(
                        ring,
                        &slot.model,
                        &history[..end],
                    ) {
                        Ok(restored) => {
                            lane.context = restored;
                            lane.pending_taps
                                .retain(|tap| tap.rows().ok().is_some_and(|r| tap.first + r > end));
                        }
                        Err(err) => {
                            tracing::warn!(
                                target: "mlx_core::qwen4_exp::prefix",
                                seq,
                                error = %err,
                                "failed to rehydrate DFlash2ContextCache from restored draft window in draft_stepper; falling back to empty context"
                            );
                        }
                    }
                }
            }
            slot.attach_or_adopt_archive(seq, &self.decoder.history, seq_salt);
            let lane = slot
                .lanes
                .entry(seq)
                .or_insert_with(|| DraftLane::new_with_archive(&slot.model, archive_cap));
            let passes = std::mem::take(&mut lane.pending_taps);
            if !passes.is_empty()
                || usize::try_from(lane.context.logical_len()).ok()
                    != Some(self.decoder.history.len())
            {
                follow_history(
                    &slot.model,
                    &mut lane.context,
                    &passes,
                    &self.decoder.history,
                )?;
            }
            (&mut lane.context, &mut lane.lookup_index)
        } else {
            if slot.solo_seq != active_seq || slot.solo_lookup_cache_salt != seq_salt {
                slot.solo_context.reset();
                slot.solo_lookup_index = LookupIndex::new();
                slot.solo_lookup_cache_salt = seq_salt;
                slot.solo_seq = active_seq;
            }
            (&mut slot.solo_context, &mut slot.solo_lookup_index)
        };
        let mut stepper = DraftStepper::new_with_calibration(
            &mut self.decoder,
            &slot.model,
            context,
            rows,
            active_seq.unwrap_or(0),
            lookup_index,
            &mut slot.lookup_acceptance,
            &mut slot.verify_budget,
            &mut slot.cost_model,
        )?;
        stepper.effective_context = effective_context;
        if let Some(seq) = exclusive_cp_seq {
            stepper.exclusive_decode_checkpoint =
                Some((seq, &mut slot.exclusive_decode_checkpoint));
        }
        if in_chat_barrier && has_paged {
            stepper.barrier = Some(super::super::paged::BarrierKvReclaimer {
                keep_seq: active_seq.unwrap_or(0),
                effective_context,
                physical_limit,
                ssd_kv_plan,
                turn_salt,
                open_turns: &self.open_turns,
                rows: &mut self.rows,
                row_last_used: &mut self.row_last_used,
                mtp: &mut self.mtp,
                prefix_states: &mut self.prefix_states,
                disk: &mut self.disk,
                telemetry: &self.telemetry,
                evicted_barrier_seqs: &mut self.evicted_barrier_seqs,
                ssd_kv_owner: &mut self.ssd_kv_owner,
                paged_restore_pending: &mut self.paged_restore_pending,
                memory_plan: &self.memory_plan,
                pool_guard: &self._pool_guard,
                saved_history: &mut self.saved_history,
                media_specs: &mut self.media_specs,
                prefill_runs: &mut self.prefill_runs,
            });
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(forced) = slot.forced.as_mut() {
            stepper.forced = Some(Box::new(move |position, ids: &[u32]| forced(position, ids)));
        }
        #[cfg(any(test, feature = "test-hooks"))]
        #[allow(clippy::unwrap_used)]
        if let Some(drawn) = slot.drawn_once.take() {
            let mut once = Some(drawn);
            stepper.run_propose_before_drawn = true;
            stepper.drawn = Some(Box::new(move |anchor| once.take().unwrap()(anchor)));
        } else if let Some(drawn) = slot.drawn.as_mut() {
            stepper.drawn = Some(Box::new(drawn));
        }
        Ok(Some(stepper))
    }

    /// A scheduled turn on `seq` starts: with [`draft_turn`]'s yes its
    /// decode runs the cycle and every pass from here on is tapped.
    pub fn begin_draft_turn(&mut self, seq: SeqId) -> Result<bool> {
        let fill_done = self.decoder.weights.refresh_direct_fill_ready();
        let open = self.draft.as_ref().map_or(1, |slot| {
            1 + slot
                .open_draft_turns
                .iter()
                .filter(|&&open| open != seq)
                .count()
        });
        let lane_cap = self.max_lanes.clamp(1, super::super::MAX_LANES);
        let on = !self.exclusive_turn
            && draft_turn_within(
                self.draft.is_some(),
                self.decoder.weights.plan.direct,
                fill_done,
                open,
                lane_cap,
            );
        let seq_salt = self.resolved_seq_cache_salt(seq, None);
        let Some(slot) = self.draft.as_mut() else {
            return Ok(false);
        };
        #[cfg(any(test, feature = "test-hooks"))]
        slot.starts.push((seq, on));
        if !on {
            slot.open_draft_turns.remove(&seq);
            slot.staged_adopted_archives.remove(&seq);
            return Ok(false);
        }
        slot.open_draft_turns.insert(seq);
        self.decoder.draft_taps_on(&slot.model)?;
        slot.evict_inactive_lane_if_full(seq, lane_cap);
        let use_gen = slot.next_sam_gen();
        let archive_cap = slot.archive_cap_opt();
        slot.clear_multi_lane_decode_ahead_for(seq);
        let lane = slot
            .lanes
            .entry(seq)
            .or_insert_with(|| DraftLane::new_with_archive(&slot.model, archive_cap));
        if lane.archive_cache_salt != seq_salt && lane.context.archive_has_rows() {
            lane.context.clear_archive_buffers();
        }
        lane.active_turn = true;
        lane.last_used_gen = use_gen;
        lane.archive_cache_salt = seq_salt;
        if let Some(cap) = archive_cap {
            lane.context.enable_archive(cap);
        }
        lane.record = DraftRecord::new();
        lane.lookup_acceptance = LookupAcceptance::new();
        lane.last_lookup_offer = None;
        lane.verify_budget = VerifyBudget::new();
        lane.last_full_accept = false;
        lane.open_tree = None;
        lane.tree_decode_ahead = None;
        let cached_history: Option<&[u32]> = if self.active_seq == Some(seq) {
            Some(self.decoder.history.as_slice())
        } else {
            self.rows.get(&seq).map(|row| row.history.as_slice())
        };
        if let Some(restored_window) = self.prefix_states.take_restored_draft_window(seq)
            && let Some(history) = cached_history
        {
            let end = restored_window.end() as usize;
            if end > 0 && end <= history.len() {
                let mut fresh = DFlash2ContextCache::new_with_guard_slots(
                    &slot.model.config,
                    DRAFT_RING_GUARD_SLOTS,
                );
                if let Some(cap) = archive_cap {
                    fresh.enable_archive(cap);
                }
                let ring = std::mem::replace(&mut lane.context, fresh);
                match restored_window.restore_dflash2_context(ring, &slot.model, &history[..end]) {
                    Ok(restored) => {
                        lane.context = restored;
                        lane.pending_taps
                            .retain(|tap| tap.rows().ok().is_some_and(|r| tap.first + r > end));
                    }
                    Err(err) => {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp::prefix",
                            seq,
                            error = %err,
                            "failed to rehydrate DFlash2ContextCache from restored draft window in begin_draft_turn; falling back to empty context"
                        );
                    }
                }
            }
        }
        slot.attach_or_adopt_archive(seq, cached_history.unwrap_or(&[]), seq_salt);
        slot.last_seq = Some(seq);
        Ok(true)
    }

    /// Another turn opens beside drafted turns: per-`SeqId` DFlash2 supports
    /// up to `LANES` concurrent turns, so peers keep drafting together. Track
    /// only speculative turns in `open_draft_turns` so pure AR peers do not
    /// consume the reserved draft lane during admission accounting.
    pub(in super::super) fn draft_peer_opened(&mut self, seq: SeqId) {
        let Some(slot) = self.draft.as_mut() else {
            return;
        };
        let Some(speculative) = slot
            .pending_candidate_speculative
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&seq)
        else {
            return;
        };
        if speculative {
            slot.open_draft_turns.insert(seq);
        } else {
            slot.open_draft_turns.remove(&seq);
        }
    }

    /// The drafted turn on `seq` ends: its last kept rows join its context,
    /// and the taps go off once no active drafted turn remains.
    pub(in super::super) fn end_draft_turn(&mut self, seq: SeqId) {
        self.abort_scheduled_solo_verify_tree_impl(seq);
        self.abort_scheduled_solo_verify_tree_metal(seq);
        self.abort_scheduled_multi_lane_verify_tree_impl(&[seq]);
        self.abort_scheduled_multi_lane_verify_tree_metal(&[seq]);
        if self.active_seq == Some(seq) {
            self.drain_active_taps_to_lane(seq);
        }
        let history = self.seq_history(seq).map(<[u32]>::to_vec);
        let turn_off = if let Some(slot) = self.draft.as_mut() {
            slot.solo_tree_stats
                .print_and_reset(&slot.tree_cost_model, slot.tree_fixed_max_nodes);
            slot.multi_tree_stats
                .print_and_reset(slot.tree_fixed_max_nodes);
            slot.open_draft_turns.remove(&seq);
            slot.staged_adopted_archives.remove(&seq);
            slot.pending_candidate_speculative
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&seq);
            slot.clear_multi_lane_decode_ahead_for(seq);
            let use_gen = slot.next_sam_gen();
            if let Some(lane) = slot.lanes.get_mut(&seq) {
                lane.active_turn = false;
                lane.last_used_gen = use_gen;
                lane.pre_propose_rollback = None;
                lane.context.clear_pre_propose_handles();
                lane.last_lookup_offer = None;
                lane.last_q_max = None;
                lane.last_full_accept = false;
                lane.tree_decode_ahead = None;
                if let Some(history) = history.as_deref() {
                    let passes = std::mem::take(&mut lane.pending_taps);
                    if (!passes.is_empty()
                        || usize::try_from(lane.context.logical_len()).ok() != Some(history.len()))
                        && follow_history(&slot.model, &mut lane.context, &passes, history).is_err()
                    {
                        lane.context.reset();
                    }
                }
            }
            slot.trim_idle_lookup_indices();
            slot.trim_idle_archives();
            !slot.has_active_turn()
        } else {
            false
        };
        if turn_off && !self.exclusive_draft_armed {
            self.decoder.draft_taps_off();
        }
    }

    /// Clear Chain-32's previous-cycle full-accept gate on `seq`'s draft lane
    /// whenever a non-solo-tree decode or verification path advances or aborts `seq`.
    pub(in super::super) fn reset_lane_last_full_accept(&mut self, seq: SeqId) {
        if let Some(slot) = self.draft.as_mut() {
            slot.staged_adopted_archives.remove(&seq);
            if let Some(lane) = slot.lanes.get_mut(&seq) {
                lane.last_full_accept = false;
            }
        }
    }

    /// Preserve earlier unread passes from `decoder.take_hidden_taps()` onto
    /// `seq`'s lane when a verify pass extracts its own taps.
    pub(in super::super) fn record_earlier_draft_taps(
        &mut self,
        seq: SeqId,
        passes: Vec<TappedRows>,
    ) {
        if passes.is_empty() {
            return;
        }
        if let Some(slot) = self.draft.as_mut() {
            let keep = slot
                .archive_cap_opt()
                .unwrap_or(0)
                .max(ring_rows(&slot.model));
            if let Some(lane) = slot.lanes.get_mut(&seq) {
                lane.last_full_accept = false;
                lane.push_taps(passes, keep);
            }
        }
    }

    /// Record the start of an actual executed verify wave (`verify_mtp`) with
    /// its true lane count (including anchor-only peers), total verified rows,
    /// and maximum lane context length (`max_ctx_len`).
    pub(in super::super) fn note_verify_wave_start(
        &mut self,
        actual_lanes: usize,
        actual_total_rows: usize,
        max_ctx_len: usize,
    ) {
        if let Some(slot) = self.draft.as_mut() {
            slot.note_verify_wave_start(actual_lanes, actual_total_rows, max_ctx_len);
        }
    }

    /// Record completion of the in-flight verify wave at the `commit_mtp` host
    /// boundary (independent of committed tap count / `keep == 0`).
    pub(in super::super) fn note_verify_wave_complete(&mut self) {
        if let Some(slot) = self.draft.as_mut() {
            slot.note_verify_wave_complete();
        }
    }

    /// Record completion of an in-flight lazy batched proposal wave at the
    /// scheduler's `eval_scheduled_draft_arrays` boundary.
    pub(in super::super) fn note_propose_wave_complete(&mut self) {
        if let Some(slot) = self.draft.as_mut() {
            slot.note_propose_wave_complete();
        }
    }

    /// Clear any pending lazy proposal timer on eval failure, retry, or release.
    pub(in super::super) fn clear_pending_propose(&mut self) {
        if let Some(slot) = self.draft.as_mut() {
            slot.clear_pending_propose();
        }
    }

    /// Clear any pending verify and proposal timers on failed verify launch or empty commit.
    pub(in super::super) fn clear_pending_verify(&mut self) {
        if let Some(slot) = self.draft.as_mut() {
            slot.clear_pending_verify();
        }
    }

    /// Mark that `commit_mtp` queued async Design-B checkpoint GPU work so the
    /// next proposal eval skips `observe_propose`.
    pub(in super::super) fn mark_skip_next_propose_timing(&mut self) {
        if let Some(slot) = self.draft.as_mut() {
            slot.mark_skip_next_propose_timing();
        }
    }

    /// Retain the accepted `[0..keep]` slice of verified target taps on each
    /// active lane's `pending_taps` (dropping rejected rows immediately without
    /// mutating `lane.context` until the next `propose` or `end_draft_turn`).
    pub(in super::super) fn record_committed_draft_taps(
        &mut self,
        committed: Vec<(SeqId, usize, usize, TappedRows)>,
    ) -> Result<()> {
        if committed.is_empty() {
            return Ok(());
        }
        let Some(slot) = self.draft.as_mut() else {
            return Ok(());
        };
        let keep_window = ring_rows(&slot.model);
        for (seq, position, keep, pass) in committed {
            if keep == 0 {
                continue;
            }
            slot.clear_multi_lane_decode_ahead_for(seq);
            let Some(lane) = slot.lanes.get_mut(&seq).filter(|l| l.active_turn) else {
                continue;
            };
            lane.last_full_accept = false;
            lane.pre_propose_rollback = None;
            lane.context.clear_pre_propose_handles();
            lane.tree_decode_ahead = None;
            let rows = tapped_rows(std::slice::from_ref(&pass), position, position + keep)?;
            lane.push_taps(
                vec![TappedRows {
                    first: position,
                    hidden: rows,
                }],
                keep_window,
            );
        }
        Ok(())
    }

    /// The draft's proposals for `seq`'s next cycle, at most `cap`: none
    /// for a turn that does not run the cycle (it verifies its anchor alone).
    /// A request that leaves the rows to the model (`mtp_adaptive_depth`)
    /// gets [`next_verify_rows`]' count; any other gets `cap`.
    pub fn propose_draft(
        &mut self,
        seq: SeqId,
        anchor: u32,
        cap: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
    ) -> Result<DsparkProposal> {
        self.decoder.check_tree_commit_failed(seq)?;
        self.decoder
            .flush_pending_tree_commit("qwen4::draft::propose")?;
        let drafting = self
            .draft
            .as_ref()
            .is_some_and(|slot| slot.is_drafting(seq));
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(slot) = self.draft.as_mut() {
            slot.proposals
                .push((seq, self.decoder.history.len(), drafting));
        }
        let cap = cap.min(DRAFT_VERIFY_ROWS - 1);
        if !drafting || cap == 0 {
            return Ok(empty_proposal());
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(slot) = self.draft.as_mut()
            && slot.fail_at == Some(slot.offered.len())
        {
            return Err(Error::from_reason(
                "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: a test failure",
            ));
        }
        let rule = params.mtp_adaptive_depth;
        let row = self.decoder.history.len();
        if let Some(slot) = self.draft.as_mut() {
            slot.clear_multi_lane_decode_ahead_for(seq);
            if let Some(lane) = slot.lanes.get_mut(&seq) {
                lane.pre_propose_rollback = None;
                lane.tree_decode_ahead = None;
                lane.record.observe(&self.decoder.history, anchor);
                if let Some(q_offer) = lane.last_q_max.take() {
                    observe_q_max_offer(&mut slot.verify_budget, &q_offer, &self.decoder.history);
                }
                if let Some(offer) = lane.last_lookup_offer.take() {
                    observe_lookup_offer(
                        &mut lane.lookup_acceptance,
                        &offer,
                        &self.decoder.history,
                        anchor,
                    );
                }
            }
        }
        let failed = |error: Error| {
            Error::from_reason(format!(
                "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                error.reason
            ))
        };
        #[cfg(any(test, feature = "test-hooks"))]
        let capture_context = self.draft.as_ref().is_some_and(|slot| slot.capture_context);
        #[cfg(any(test, feature = "test-hooks"))]
        let keep_device_sparse = self.draft.as_ref().is_some_and(|slot| slot.drawn.is_none());
        #[cfg(not(any(test, feature = "test-hooks")))]
        let keep_device_sparse = true;
        let limit = (cap > 0 && cap < DFLASH2_DRAFT_PROPOSALS).then_some(cap);
        let propose_started = Instant::now();
        let (block, captured_ctx) = self
            .draft_stepper(cap + 1)
            .and_then(|stepper| {
                let mut stepper = stepper
                    .ok_or_else(|| Error::from_reason("Qwen4 draft proposal without a draft"))?;
                #[cfg(any(test, feature = "test-hooks"))]
                let snap = capture_context.then(|| stepper.context.clone());
                #[cfg(not(any(test, feature = "test-hooks")))]
                let snap = ();
                let block = stepper.propose_block_limited(
                    anchor,
                    params,
                    rng,
                    rule,
                    limit,
                    keep_device_sparse,
                )?;
                Ok((block, snap))
            })
            .map_err(failed)?;
        let propose_elapsed_ms = propose_started.elapsed().as_secs_f64() * 1e3;
        let slot = self
            .draft
            .as_mut()
            .ok_or_else(|| failed(Error::from_reason("the draft went away")))?;
        #[cfg(any(test, feature = "test-hooks"))]
        let use_static_rule = slot.forced.is_some();
        #[cfg(not(any(test, feature = "test-hooks")))]
        let use_static_rule = false;
        if !use_static_rule {
            slot.cost_model.observe_propose(1, propose_elapsed_ms);
        }
        let temp = params
            .sampling_config
            .unwrap_or_default()
            .temperature
            .unwrap_or(1.0);
        let greedy = is_greedy_temperature(temp);
        let (rows, block, lane_kept) = {
            #[cfg(any(test, feature = "test-hooks"))]
            let has_override_conf = slot.confidence.is_some();
            #[cfg(not(any(test, feature = "test-hooks")))]
            let has_override_conf = false;
            #[cfg(any(test, feature = "test-hooks"))]
            let block = match slot.confidence.clone() {
                Some(confidence) => Proposed {
                    confidence: Some(confidence),
                    ..block
                },
                None => block,
            };
            let calibrated_conf: Option<Vec<f32>> =
                if greedy && !use_static_rule && !has_override_conf {
                    block.confidence.as_ref().map(|raw| {
                        let acc = slot.verify_budget.acceptance(false);
                        raw.iter()
                            .enumerate()
                            .map(|(pos, &q)| acc.estimate(q, pos))
                            .collect()
                    })
                } else {
                    None
                };
            let conf_for_rule = calibrated_conf.as_deref().or(block.confidence.as_deref());
            let lane = slot
                .lanes
                .get(&seq)
                .ok_or_else(|| failed(Error::from_reason("the draft lane went away")))?;
            let rows = if rule {
                if use_static_rule {
                    next_verify_rows(conf_for_rule, &lane.record, cap + 1)
                } else {
                    slot.cost_model.next_verify_rows_for_ctx(
                        conf_for_rule,
                        &lane.record,
                        cap + 1,
                        row,
                    )
                }
            } else {
                cap + 1
            };
            (rows, block, lane.record.kept)
        };
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(ctx) = captured_ctx {
            slot.captured_contexts.push(ctx);
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let () = captured_ctx;
        #[cfg(any(test, feature = "test-hooks"))]
        if rule {
            slot.chosen
                .push((seq, block.confidence.clone(), lane_kept, cap + 1, rows));
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = lane_kept;
        let lane = slot
            .lanes
            .get_mut(&seq)
            .ok_or_else(|| failed(Error::from_reason("the draft lane went away")))?;
        if greedy {
            lane.record.offer(row, anchor, &block.ids);
        }
        let raw_q_max = block.confidence.clone();
        let proposal = block.proposal(rows - 1);
        let offered_len = proposal.draft_ids.len();
        if !greedy {
            lane.record.offer_count(row, anchor, offered_len);
        }
        lane.last_q_max = if greedy && offered_len > 0 {
            raw_q_max.map(|mut q| {
                q.truncate(offered_len);
                LastQMaxOffer {
                    position: row,
                    anchor,
                    sampled: false,
                    q_max: q,
                }
            })
        } else {
            None
        };
        if proposal.draft_ids.is_empty() {
            self.decoder
                .weights
                .live
                .draft_one_row_cycles
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(slot) = self.draft.as_mut() {
            slot.offered
                .push((seq, self.decoder.history.len(), proposal.draft_ids.len()));
        }
        Ok(proposal)
    }

    /// Batched multi-lane scheduled DFlash2 proposal: stacks `2..=4` drafting
    /// lanes through `DFlash2Model::propose_with_batched` (sharing ONE embed,
    /// ONE 5-layer draft pass, ONE `lm_head` read, and ONE batched eval across
    /// the wave), keeping `DeviceSparseRows` GPU-resident for sampled turns.
    pub fn propose_draft_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        let pending_owners = self.decoder.pending_tree_commit_owners().to_vec();
        if let Err(err) = self
            .decoder
            .flush_pending_tree_commit("qwen4::draft::propose_batch")
        {
            if !pending_owners.is_empty() {
                // Quarantine only the failed owners so healthy lanes in this
                // wave continue proposing unaffected.
                crate::array::synchronize();
                self.decoder.discard_pending_tree_commit();
                for owner_seq in pending_owners {
                    self.decoder
                        .mark_tree_commit_failed(owner_seq, err.reason.clone());
                }
            } else {
                return (0..requests.len())
                    .map(|_| Err(Error::from_reason(err.reason.clone())))
                    .collect();
            }
        }
        if requests.len() <= 1 {
            return requests
                .iter_mut()
                .map(|req| {
                    self.decoder.check_tree_commit_failed(req.seq_id)?;
                    self.activate_paged_seq(req.seq_id)?;
                    if self.draft.is_some() {
                        self.propose_draft(
                            req.seq_id,
                            req.anchor,
                            req.max_drafts,
                            req.params,
                            req.rng,
                        )
                    } else {
                        self.propose_mtp(
                            req.seq_id,
                            req.anchor,
                            req.max_drafts,
                            req.params,
                            req.rng,
                            req.confidence,
                        )
                    }
                })
                .collect();
        }
        if self.draft.is_none() {
            return self.propose_mtp_batch(requests);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        let has_test_hooks = self.draft.as_ref().is_some_and(|slot| {
            slot.forced.is_some()
                || slot.drawn.is_some()
                || slot.drawn_once.is_some()
                || slot.capture_context
                || slot.fail_at.is_some()
                || slot.confidence.is_some()
        });
        #[cfg(not(any(test, feature = "test-hooks")))]
        let has_test_hooks = false;
        if has_test_hooks {
            return requests
                .iter_mut()
                .map(|req| {
                    self.activate_paged_seq(req.seq_id)?;
                    self.propose_draft(req.seq_id, req.anchor, req.max_drafts, req.params, req.rng)
                })
                .collect();
        }

        if let Some(active) = self.active_seq {
            self.drain_active_taps_to_lane(active);
        }
        if let Some(slot) = self.draft.as_mut() {
            slot.cost_model.clear_pending_verify();
            slot.multi_lane_tree_decode_ahead = None;
            for req in requests.iter() {
                if let Some(lane) = slot.lanes.get_mut(&req.seq_id) {
                    lane.tree_decode_ahead = None;
                }
            }
        }
        // Test hooks already returned above via solo `propose_draft`.
        let lookup_enabled = self.draft.as_ref().is_some_and(|slot| slot.lookup_enabled);

        let mut results: Vec<Option<Result<DsparkProposal>>> =
            (0..requests.len()).map(|_| None).collect();
        let mut candidates: Vec<(usize, SeqId, usize, usize, bool, bool)> = Vec::new();
        let mut max_cap = 0usize;
        let need_tail = self.decoder.config.ngram_size.saturating_sub(1);
        let mut anchor_tails: Vec<(super::ple::HistoryTail, u32)> =
            Vec::with_capacity(requests.len());

        for (idx, req) in requests.iter().enumerate() {
            if let Err(err) = self.decoder.check_tree_commit_failed(req.seq_id) {
                results[idx] = Some(Err(err));
                continue;
            }
            let (hist_len, tail) = match self.seq_history(req.seq_id) {
                Some(h) => (h.len(), super::ple::HistoryTail::from_slice(h, need_tail)),
                None => {
                    results[idx] = Some(Err(Error::from_reason(format!(
                        "Qwen4 draft proposal: unknown sequence {}",
                        req.seq_id
                    ))));
                    continue;
                }
            };
            let drafting = self
                .draft
                .as_ref()
                .is_some_and(|slot| slot.is_drafting(req.seq_id));
            #[cfg(any(test, feature = "test-hooks"))]
            if let Some(slot) = self.draft.as_mut() {
                slot.proposals.push((req.seq_id, hist_len, drafting));
            }
            let cap = req.max_drafts.min(DRAFT_VERIFY_ROWS - 1);
            if !drafting || cap == 0 {
                results[idx] = Some(Ok(empty_proposal()));
                continue;
            }
            let temp = req
                .params
                .sampling_config
                .unwrap_or_default()
                .temperature
                .unwrap_or(1.0);
            let greedy = is_greedy_temperature(temp);
            max_cap = max_cap.max(cap);
            anchor_tails.push((tail, req.anchor));
            candidates.push((
                idx,
                req.seq_id,
                hist_len,
                cap,
                req.params.mtp_adaptive_depth,
                greedy,
            ));
        }

        // Overlap anchor token embedding + PLE n-gram SSD/page-cache prefetch
        // with batched DFlash2 tap append and 5-layer GPU forward (zero GPU syncs,
        // zero full-history clones).
        if !anchor_tails.is_empty() {
            self.decoder.prefetch_draft_anchors(&anchor_tails);
        }

        // Batch contiguous per-lane tap appends through ONE `append_batched`
        // K/V projection + ONE async flush barrier (or fused into `propose_with_batched`
        // on Metal and CUDA fast path) across all ready lanes.
        // Keep each lane's `pending_taps` intact until its append + flush
        // succeeds so any `append_batched` or `follow_batch` failure recovers
        // healthy peers cleanly via solo follow + propose.
        let mut batch_append_ready: Vec<(usize, SeqId, Vec<u32>)> = Vec::new();
        let mut batch_append_ids: std::collections::HashSet<SeqId> =
            std::collections::HashSet::new();
        let mut follow_batch_failed = false;
        let defer_follow_flush = (crate::accelerator::metal_ops_available()
            && crate::accelerator::supports_async_overlap())
            || super::super::cuda_qwen4_fast_enabled();
        if candidates.len() >= 2
            && let Some(slot) = self.draft.as_mut()
        {
            let active_seq = self.active_seq;
            let decoder_history = self.decoder.history.as_slice();
            let rows = &self.rows;
            let model = Arc::clone(&slot.model);
            let expected_taps = model.config.target_layers.len();
            for &(idx, seq, _, _, _, _) in &candidates {
                let Some(history) = seq_history_ref(active_seq, decoder_history, rows, seq) else {
                    continue;
                };
                let Some(lane) = slot.lanes.get_mut(&seq) else {
                    continue;
                };
                let ctx_len = usize::try_from(lane.context.logical_len()).ok();
                if lane.pending_taps.len() == 1
                    && let Some(base) = ctx_len
                    && base < history.len()
                    && lane.context.token_history() == &history[..base]
                    && lane.pending_taps[0].first == base
                    && lane.pending_taps[0].rows().ok() == Some(history.len() - base)
                    && lane.pending_taps[0].hidden.len() == expected_taps
                    && expected_taps > 0
                    && model
                        .validate_context_for_append(&lane.context, history.len() - base)
                        .is_ok()
                {
                    batch_append_ids.insert(seq);
                    batch_append_ready.push((idx, seq, history[base..].to_vec()));
                }
            }
            if batch_append_ready.len() >= 2 {
                let mut extracted: Vec<(usize, SeqId, DraftLane, Vec<u32>, DFlash2AppendRollback)> =
                    Vec::with_capacity(batch_append_ready.len());
                for (idx, seq, kept_tokens) in batch_append_ready {
                    if let Some(lane) = slot.lanes.remove(&seq) {
                        match lane.context.snapshot_for_append_lazy(kept_tokens.len()) {
                            Ok(rollback) => {
                                extracted.push((idx, seq, lane, kept_tokens, rollback));
                            }
                            Err(_) => {
                                // Snapshot failed (e.g. corrupted ring buffer): leave this
                                // lane out of the batch so it falls through to solo catchup
                                // without disturbing healthy peers.
                                batch_append_ids.remove(&seq);
                                slot.lanes.insert(seq, lane);
                            }
                        }
                    }
                }
                if extracted.len() < 2 {
                    for (_, seq, lane, ..) in extracted {
                        batch_append_ids.remove(&seq);
                        slot.lanes.insert(seq, lane);
                    }
                } else {
                    // Materialize all wrapped-lane rollback copies in ONE shared
                    // GPU sync before `append_batched` mutates ring buffers in
                    // place. If that shared eval fails, nothing has mutated yet:
                    // return every lane untouched and fall back to isolated solo
                    // follow + propose so healthy peers survive.
                    let rollback_refs: Vec<&DFlash2AppendRollback> =
                        extracted.iter().map(|(_, _, _, _, rb)| rb).collect();
                    if DFlash2ContextCache::materialize_append_rollbacks(
                        &rollback_refs,
                        "dflash2::snapshot_for_append_batch",
                    )
                    .is_err()
                    {
                        follow_batch_failed = true;
                        for (_, seq, lane, ..) in extracted {
                            batch_append_ids.remove(&seq);
                            slot.lanes.insert(seq, lane);
                        }
                    } else {
                        let fused_all = {
                            let lane_taps: Vec<&[MxArray]> = extracted
                                .iter()
                                .map(|(_, _, lane, _, _)| lane.pending_taps[0].hidden.as_slice())
                                .collect();
                            model.fuse_context_batched(&lane_taps)
                        };
                        let batch_res = fused_all.and_then(|fused| {
                            let mut refs: Vec<(&mut DFlash2ContextCache, &[u32])> = extracted
                                .iter_mut()
                                .map(|(_, _, lane, toks, _)| (&mut lane.context, toks.as_slice()))
                                .collect();
                            DFlash2ContextCache::append_batched(&model, &fused, &mut refs)?;
                            #[cfg(any(test, feature = "test-hooks"))]
                            check_fail_follow_batch()?;
                            if !defer_follow_flush {
                                let mut arrays = Vec::new();
                                for (_, _, lane, ..) in &extracted {
                                    lane.context.collect_arrays(&mut arrays);
                                }
                                if !arrays.is_empty() {
                                    if !crate::accelerator::host_has_metal()
                                        && crate::accelerator::cuda_ops_available()
                                    {
                                        MxArray::async_eval_arrays_with_context(
                                            &arrays,
                                            "qwen4::draft::follow_batch",
                                        )?;
                                    } else {
                                        MxArray::flush_graph_barrier_with_context(
                                            &arrays,
                                            "qwen4::draft::follow_batch",
                                        )?;
                                    }
                                }
                            }
                            Ok(())
                        });
                        match batch_res {
                            Ok(()) => {
                                for (_, seq, mut lane, _, rollback) in extracted {
                                    let prev_taps = std::mem::take(&mut lane.pending_taps);
                                    lane.pre_propose_rollback = Some((rollback, prev_taps));
                                    lane.context.clear_pre_propose_handles();
                                    slot.lanes.insert(seq, lane);
                                }
                            }
                            Err(_) => {
                                follow_batch_failed = true;
                                for (idx, seq, mut lane, _, rollback) in extracted {
                                    // Restore every participating lane's pre-append snapshot
                                    // (including any overwritten ring slots when wrapped) while
                                    // keeping `pending_taps` intact so each healthy lane runs a
                                    // fresh solo `follow_history` + `propose_draft`.
                                    batch_append_ids.remove(&seq);
                                    lane.pre_propose_rollback = None;
                                    if let Err(err) = lane.context.restore_append_rollback(rollback)
                                    {
                                        tracing::warn!(
                                            "Qwen4Exp draft: follow_batch rollback failed for seq {seq}: {err}; failing lane"
                                        );
                                        lane.context.reset();
                                        lane.pending_taps.clear();
                                        lane.active_turn = false;
                                        results[idx] = Some(Err(Error::from_reason(format!(
                                            "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                            err.reason
                                        ))));
                                    }
                                    slot.lanes.insert(seq, lane);
                                }
                            }
                        }
                    }
                }
            } else {
                batch_append_ids.clear();
            }
        }

        if follow_batch_failed {
            for (idx, seq, _, cap, _, _) in candidates {
                if results[idx].is_some() {
                    continue;
                }
                let req = &mut requests[idx];
                let res = self
                    .activate_paged_seq(seq)
                    .and_then(|()| self.propose_draft(seq, req.anchor, cap, req.params, req.rng));
                results[idx] = Some(res);
            }
            return results
                .into_iter()
                .map(|r| r.unwrap_or_else(|| Ok(empty_proposal())))
                .collect();
        }

        let mut eligible_meta: Vec<(usize, SeqId, usize, usize, bool, bool, LaneSamHit)> =
            Vec::new();
        for (idx, seq, hist_len, cap, rule, greedy) in candidates {
            if results[idx].is_some() {
                continue;
            }
            let anchor = requests[idx].anchor;
            let seq_salt = self.resolved_seq_cache_salt(seq, Some(requests[idx].params.cache_salt));
            let active_seq = self.active_seq;
            let decoder_history = self.decoder.history.as_slice();
            let rows = &self.rows;
            let catchup = (|| -> Result<LaneSamHit> {
                let history =
                    seq_history_ref(active_seq, decoder_history, rows, seq).ok_or_else(|| {
                        Error::from_reason(format!("Qwen4 draft proposal: unknown sequence {seq}"))
                    })?;
                let slot = self
                    .draft
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 draft missing"))?;
                let model = Arc::clone(&slot.model);
                let lane = slot
                    .lanes
                    .get_mut(&seq)
                    .ok_or_else(|| Error::from_reason("Qwen4 draft lane missing"))?;
                if !batch_append_ids.contains(&seq) {
                    lane.pre_propose_rollback = None;
                    let passes = std::mem::take(&mut lane.pending_taps);
                    if !passes.is_empty()
                        || usize::try_from(lane.context.logical_len()).ok() != Some(history.len())
                    {
                        follow_history(&model, &mut lane.context, &passes, history)?;
                    }
                }
                lane.record.observe(history, anchor);
                if let Some(q_offer) = lane.last_q_max.take() {
                    observe_q_max_offer(&mut slot.verify_budget, &q_offer, history);
                }
                let sam_hit = if lookup_enabled {
                    if let Some(offer) = lane.last_lookup_offer.take() {
                        observe_lookup_offer(&mut lane.lookup_acceptance, &offer, history, anchor);
                    }
                    if lane.lookup_cache_salt != seq_salt
                        || !lane.lookup_index.matches_with_anchor(history, anchor)
                    {
                        slot.adopt_matching_idle_lookup(seq, history, seq_salt);
                    }
                    let lane = slot
                        .lanes
                        .get_mut(&seq)
                        .ok_or_else(|| Error::from_reason("Qwen4 draft lane missing"))?;
                    // `history` is the committed target history (excluding `anchor`).
                    lane.lookup_index.sync_history_with_anchor(history, anchor);
                    let info = lane.lookup_index.match_info();
                    if info.match_len >= LookupIndex::MIN_MATCH {
                        let tokens = lane.lookup_index.proposals(cap);
                        if tokens.is_empty() {
                            LaneSamHit::default()
                        } else {
                            LaneSamHit {
                                match_len: info.match_len,
                                tokens,
                            }
                        }
                    } else {
                        LaneSamHit::default()
                    }
                } else {
                    lane.last_lookup_offer = None;
                    LaneSamHit::default()
                };
                Ok(sam_hit)
            })();
            match catchup {
                Ok(sam_hit) => {
                    eligible_meta.push((idx, seq, hist_len, cap, rule, greedy, sam_hit));
                }
                Err(err) => {
                    results[idx] = Some(Err(Error::from_reason(format!(
                        "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                        err.reason
                    ))));
                }
            }
        }

        let follow_batch_deferred = defer_follow_flush && !batch_append_ids.is_empty();

        if eligible_meta.len() < 2
            && follow_batch_deferred
            && let Some(slot) = self.draft.as_mut()
        {
            let active_seq = self.active_seq;
            let decoder_history = self.decoder.history.as_slice();
            let rows = &self.rows;
            let flush_res = {
                let mut arrays = Vec::new();
                for &seq in &batch_append_ids {
                    if let Some(lane) = slot.lanes.get(&seq) {
                        lane.context.collect_arrays(&mut arrays);
                    }
                }
                flush_draft_context_arrays(&arrays, "qwen4::draft::follow_batch")
            };
            match flush_res {
                Ok(()) => {
                    for &seq in &batch_append_ids {
                        if let Some(lane) = slot.lanes.get_mut(&seq) {
                            lane.pre_propose_rollback = None;
                            lane.context.clear_pre_propose_handles();
                        }
                    }
                }
                Err(_err) => {
                    crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                        "qwen4::draft::follow_batch_drain",
                    );
                    for &seq in &batch_append_ids {
                        let meta_pos = eligible_meta.iter().position(|(_, s, ..)| *s == seq);
                        let is_eligible_healthy =
                            meta_pos.is_some_and(|pos| {
                                let idx = eligible_meta[pos].0;
                                !matches!(results[idx], Some(Err(_)))
                            }) && slot.lanes.get(&seq).is_none_or(|lane| lane.active_turn);
                        if !is_eligible_healthy {
                            if let Some(lane) = slot.lanes.get_mut(&seq) {
                                if let Err(rb_err) = lane.restore_rollback() {
                                    crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                                        "qwen4::draft::follow_recovery_drain",
                                    );
                                    tracing::warn!(
                                        "Qwen4Exp draft: rollback restore failed for seq {seq}: {rb_err}; failing lane"
                                    );
                                    lane.last_lookup_offer = None;
                                    lane.active_turn = false;
                                }
                                lane.context.clear_pre_propose_handles();
                            }
                            continue;
                        }
                        if let Err(replay_err) = replay_deferred_lane_isolated(
                            slot,
                            active_seq,
                            decoder_history,
                            rows,
                            seq,
                        ) && let Some(pos_in_meta) = meta_pos
                        {
                            let (idx, ..) = eligible_meta.remove(pos_in_meta);
                            results[idx] = Some(Err(Error::from_reason(format!(
                                "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                replay_err.reason
                            ))));
                        }
                    }
                }
            }
        }

        if eligible_meta.len() == 1 {
            let (idx, seq, cap) = {
                let (idx, seq, _, cap, _, _, _) = &eligible_meta[0];
                (*idx, *seq, *cap)
            };
            let req = &mut requests[idx];
            let res = self
                .activate_paged_seq(seq)
                .and_then(|()| self.propose_draft(seq, req.anchor, cap, req.params, req.rng));
            results[idx] = Some(res);
            return results
                .into_iter()
                .map(|r| r.unwrap_or_else(|| Ok(empty_proposal())))
                .collect();
        }

        if eligible_meta.len() >= 2 {
            struct ExtractedBatchLane {
                idx: usize,
                seq: SeqId,
                pos: usize,
                cap: usize,
                rule: bool,
                greedy: bool,
                sam_hit: LaneSamHit,
                sam_batch_hit: Option<SamBatchHit>,
                sunk_row: Option<usize>,
                lane: DraftLane,
            }
            let Some(model) = self.draft.as_ref().map(|s| Arc::clone(&s.model)) else {
                return results
                    .into_iter()
                    .map(|r| r.unwrap_or_else(|| Ok(empty_proposal())))
                    .collect();
            };
            let vocab_size = self.decoder.config.vocab_size;
            let mut extracted: Vec<ExtractedBatchLane> = Vec::with_capacity(eligible_meta.len());
            if let Some(slot) = self.draft.as_mut() {
                for (idx, seq, pos, cap, rule, greedy, sam_hit) in eligible_meta {
                    if let Some(lane) = slot.lanes.remove(&seq) {
                        let sam_batch_hit = if lookup_enabled {
                            query_sam_batch_hit(&lane.lookup_index, cap, greedy, vocab_size)
                        } else {
                            None
                        };
                        extracted.push(ExtractedBatchLane {
                            idx,
                            seq,
                            pos,
                            cap,
                            rule,
                            greedy,
                            sam_hit,
                            sam_batch_hit,
                            sunk_row: None,
                            lane,
                        });
                    } else {
                        results[idx] = Some(Err(Error::from_reason(
                            "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: lane missing",
                        )));
                    }
                }
            }

            // All-SAM fast path: when EVERY active lane in this wave has a
            // direct SAM hit (greedy `match_len >= 12` or sampled `match_len >= 16`,
            // `available_after_match >= 2`), skip `propose_with_batched` entirely
            // and emit exact SAM host proposals (point-mass sparse for sampled).
            if !extracted.is_empty()
                && extracted.iter().all(|e| {
                    e.sam_batch_hit
                        .as_ref()
                        .is_some_and(|hit| hit.direct_override)
                })
            {
                let mut deferred_flush_failed = false;
                if follow_batch_deferred {
                    let mut arrays = Vec::new();
                    for e in &extracted {
                        if batch_append_ids.contains(&e.seq) {
                            e.lane.context.collect_arrays(&mut arrays);
                        }
                    }
                    if !arrays.is_empty() {
                        let flush_res = if !crate::accelerator::host_has_metal()
                            && crate::accelerator::cuda_ops_available()
                        {
                            MxArray::async_eval_arrays_with_context(
                                &arrays,
                                "qwen4::draft::follow_batch",
                            )
                        } else {
                            MxArray::flush_graph_barrier_with_context(
                                &arrays,
                                "qwen4::draft::follow_batch",
                            )
                        };
                        if flush_res.is_err() {
                            deferred_flush_failed = true;
                        }
                    }
                }
                let max_ctx_len = extracted.iter().map(|e| e.pos).max().unwrap_or(0);
                let sam_rows: Vec<usize> = {
                    let specs: Vec<WaveLaneSpec<'_>> = extracted
                        .iter()
                        .filter_map(|e| {
                            let hit = e.sam_batch_hit.as_ref()?;
                            Some(WaveLaneSpec {
                                kept: sam_kept_rates(
                                    &e.lane.lookup_acceptance,
                                    !e.greedy,
                                    hit.match_len,
                                    LookupAgreement::Unknown,
                                    hit.tokens.len(),
                                ),
                                confidence: None,
                                cap: e.cap.min(hit.tokens.len()),
                                adaptive: e.rule,
                            })
                        })
                        .collect();
                    self.draft
                        .as_ref()
                        .map(|slot| {
                            slot.cost_model
                                .select_wave_rows_sunk_for_ctx(&specs, max_ctx_len)
                        })
                        .unwrap_or_else(|| vec![1; specs.len()])
                };
                if deferred_flush_failed {
                    let mut retry_lanes = Vec::with_capacity(extracted.len());
                    for (mut e, rows) in extracted.into_iter().zip(sam_rows) {
                        let Some(hit) = e.sam_batch_hit.take() else {
                            if let Some(slot) = self.draft.as_mut() {
                                slot.lanes.insert(e.seq, e.lane);
                            }
                            continue;
                        };
                        if batch_append_ids.contains(&e.seq)
                            && let Err(rb_err) = e.lane.restore_rollback()
                        {
                            tracing::warn!(
                                "Qwen4Exp draft: SAM skip gate rollback failed for seq {}: {rb_err}; failing lane",
                                e.seq
                            );
                            e.lane.active_turn = false;
                            if let Some(slot) = self.draft.as_mut() {
                                slot.lanes.insert(e.seq, e.lane);
                            }
                            results[e.idx] = Some(Err(Error::from_reason(format!(
                                "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                rb_err.reason
                            ))));
                            continue;
                        }
                        if let Some(slot) = self.draft.as_mut() {
                            slot.lanes.insert(e.seq, e.lane);
                        }
                        retry_lanes.push((e.idx, e.seq, e.pos, e.cap, e.rule, e.greedy, hit, rows));
                    }
                    for (idx, seq, pos, cap, rule, greedy, hit, selected_rows) in retry_lanes {
                        let anchor = requests[idx].anchor;
                        let solo_res = (|| -> Result<DsparkProposal> {
                            let active_seq = self.active_seq;
                            let decoder_history = self.decoder.history.as_slice();
                            let rows = &self.rows;
                            let history = seq_history_ref(active_seq, decoder_history, rows, seq)
                                .ok_or_else(|| {
                                Error::from_reason(format!(
                                    "Qwen4 draft proposal: unknown sequence {seq}"
                                ))
                            })?;
                            let slot = self
                                .draft
                                .as_mut()
                                .ok_or_else(|| Error::from_reason("Qwen4 draft missing"))?;
                            let model = Arc::clone(&slot.model);
                            let lane = slot
                                .lanes
                                .get_mut(&seq)
                                .ok_or_else(|| Error::from_reason("Qwen4 draft lane missing"))?;
                            let passes = std::mem::take(&mut lane.pending_taps);
                            if !passes.is_empty()
                                || usize::try_from(lane.context.logical_len()).ok()
                                    != Some(history.len())
                            {
                                follow_history(&model, &mut lane.context, &passes, history)?;
                            }
                            lane.pre_propose_rollback = None;
                            lane.context.clear_pre_propose_handles();
                            let eff_cap = selected_rows
                                .saturating_sub(1)
                                .min(cap)
                                .min(hit.tokens.len());
                            let prop =
                                build_sam_proposal(&hit.tokens, eff_cap, greedy, vocab_size)?;
                            let len = prop.draft_ids.len();
                            #[cfg(any(test, feature = "test-hooks"))]
                            if rule {
                                slot.chosen
                                    .push((seq, None, lane.record.kept, cap + 1, len + 1));
                            }
                            #[cfg(not(any(test, feature = "test-hooks")))]
                            let _ = rule;
                            if len > 0 {
                                lane.last_lookup_offer = Some(LastLookupOffer {
                                    position: pos,
                                    anchor,
                                    match_len: hit.match_len,
                                    sampled: !greedy,
                                    agreements: vec![LookupAgreement::Unknown; len],
                                    tokens: hit.tokens[..len].to_vec(),
                                });
                            } else {
                                lane.record.offer_count(pos, anchor, 0);
                            }
                            #[cfg(any(test, feature = "test-hooks"))]
                            slot.offered.push((seq, pos, len));
                            Ok(prop)
                        })();
                        match solo_res {
                            Ok(prop) => {
                                if prop.draft_ids.is_empty() {
                                    self.decoder
                                        .weights
                                        .live
                                        .draft_one_row_cycles
                                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                                }
                                results[idx] = Some(Ok(prop));
                            }
                            Err(err) => {
                                results[idx] = Some(Err(Error::from_reason(format!(
                                    "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                    err.reason
                                ))));
                            }
                        }
                    }
                    return results
                        .into_iter()
                        .map(|r| r.unwrap_or_else(|| Ok(empty_proposal())))
                        .collect();
                }
                for (mut e, selected_rows) in extracted.into_iter().zip(sam_rows) {
                    let Some(hit) = e.sam_batch_hit.take() else {
                        if let Some(slot) = self.draft.as_mut() {
                            slot.lanes.insert(e.seq, e.lane);
                        }
                        continue;
                    };
                    let anchor = requests[e.idx].anchor;
                    e.lane.pre_propose_rollback = None;
                    e.lane.context.clear_pre_propose_handles();
                    let eff_cap = selected_rows
                        .saturating_sub(1)
                        .min(e.cap)
                        .min(hit.tokens.len());
                    let res = build_sam_proposal(&hit.tokens, eff_cap, e.greedy, vocab_size)
                        .inspect(|prop| {
                            let len = prop.draft_ids.len();
                            #[cfg(any(test, feature = "test-hooks"))]
                            if e.rule
                                && let Some(slot) = self.draft.as_mut()
                            {
                                slot.chosen.push((
                                    e.seq,
                                    None,
                                    e.lane.record.kept,
                                    e.cap + 1,
                                    len + 1,
                                ));
                            }
                            if len > 0 {
                                e.lane.last_lookup_offer = Some(LastLookupOffer {
                                    position: e.pos,
                                    anchor,
                                    match_len: hit.match_len,
                                    sampled: !e.greedy,
                                    agreements: vec![LookupAgreement::Unknown; len],
                                    tokens: hit.tokens[..len].to_vec(),
                                });
                            } else {
                                e.lane.record.offer_count(e.pos, anchor, 0);
                                self.decoder
                                    .weights
                                    .live
                                    .draft_one_row_cycles
                                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                            }
                            #[cfg(any(test, feature = "test-hooks"))]
                            if let Some(slot) = self.draft.as_mut() {
                                slot.offered.push((e.seq, e.pos, len));
                            }
                        })
                        .map_err(|err| {
                            Error::from_reason(format!(
                                "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                err.reason
                            ))
                        });
                    if let Some(slot) = self.draft.as_mut() {
                        slot.lanes.insert(e.seq, e.lane);
                    }
                    results[e.idx] = Some(res);
                }
                return results
                    .into_iter()
                    .map(|r| r.unwrap_or_else(|| Ok(empty_proposal())))
                    .collect();
            }

            // Pre-propose `[1; n]` gate: when no lane in this wave uses
            // per-step draft confidence (e.g., all sampled lanes or host-walk
            // lanes), run `select_wave_rows` from `lane.record.kept` (boosted
            // by calibrated SAM hit rates) BEFORE launching `propose_with_batched`.
            // If every lane selects 1 row (0 drafts), first check CPU-only SAM
            // rescue (`propose_ms = 0.0`); if still `[1; n]`, skip
            // `propose_with_batched` completely and track AR skip recovery!
            let any_lane_adaptive = extracted.iter().any(|e| e.rule);
            let max_ctx_len_wave = extracted.iter().map(|e| e.pos).max().unwrap_or(0);
            let hysteresis_passthrough = self
                .draft
                .as_mut()
                .is_some_and(|slot| std::mem::take(&mut slot.hysteresis_ar_passthrough));
            let hysteresis_skip = !hysteresis_passthrough
                && any_lane_adaptive
                && self.draft.as_mut().is_some_and(|slot| {
                    slot.hysteresis
                        .should_skip_propose(extracted.len(), max_ctx_len_wave)
                });
            let any_lane_uses_confidence = extracted.iter().any(|e| {
                if !e.rule || !e.greedy {
                    return false;
                }
                let p = requests[e.idx].params;
                p.repetition_penalty == 1.0
                    && p.presence_penalty == 0.0
                    && p.frequency_penalty == 0.0
            });
            let (pre_rows, mut sunk_pre_rows): (Option<Vec<usize>>, Option<Vec<usize>>) =
                if hysteresis_passthrough {
                    (Some(vec![1; extracted.len()]), None)
                } else if hysteresis_skip {
                    // In AR cooldown: check CPU-only SAM rescue (`propose_ms = 0.0`)
                    // before skipping DFlash2 completely.
                    let cpu_rescue = if lookup_enabled && let Some(slot) = self.draft.as_ref() {
                        let cpu_plans: Vec<CpuSamLanePlan<'_>> = extracted
                            .iter()
                            .map(|e| CpuSamLanePlan {
                                kept: e.lane.record.kept,
                                sam_tokens: &e.sam_hit.tokens,
                                match_len: e.sam_hit.match_len,
                                cap: e.cap,
                                adaptive: e.rule,
                                greedy: e.greedy,
                                acceptance: &e.lane.lookup_acceptance,
                            })
                            .collect();
                        plan_cpu_only_sam_rows(
                            &slot.cost_model,
                            &cpu_plans,
                            max_ctx_len_wave,
                            vocab_size,
                        )
                    } else {
                        None
                    };
                    if let Some(cpu_sam_rows) = cpu_rescue {
                        (Some(cpu_sam_rows.clone()), Some(cpu_sam_rows))
                    } else {
                        (Some(vec![1; extracted.len()]), None)
                    }
                } else if any_lane_adaptive && !any_lane_uses_confidence {
                    let max_ctx_len = extracted.iter().map(|e| e.pos).max().unwrap_or(0);
                    let specs: Vec<WaveLaneSpec<'_>> = extracted
                        .iter()
                        .map(|e| {
                            let kept = if lookup_enabled {
                                boost_kept_with_sam(
                                    e.lane.record.kept,
                                    e.sam_hit.match_len,
                                    e.sam_hit.tokens.len(),
                                    e.cap,
                                    !e.greedy,
                                    &e.lane.lookup_acceptance,
                                )
                            } else {
                                e.lane.record.kept
                            };
                            WaveLaneSpec {
                                kept,
                                confidence: None,
                                cap: e.cap,
                                adaptive: e.rule,
                            }
                        })
                        .collect();
                    let pre = self.draft.as_ref().map(|slot| {
                        slot.cost_model
                            .select_wave_rows_for_ctx(&specs, max_ctx_len)
                    });
                    if pre
                        .as_ref()
                        .is_some_and(|rows| !rows.is_empty() && rows.iter().all(|&r| r <= 1))
                    {
                        if let Some(slot) = self.draft.as_mut() {
                            let chain_chances: Vec<Vec<f32>> =
                                specs.iter().map(chain_survival_chances).collect();
                            let chance_refs: Vec<&[f32]> =
                                chain_chances.iter().map(Vec::as_slice).collect();
                            let alloc = slot.cost_model.choose_joint_tree_allocation(
                                &chance_refs,
                                super::lanes::verify_lane_max_total_rows(),
                                max_ctx_len,
                                false,
                            );
                            let ratio = if alloc.ar_rate > 0.0 {
                                alloc.spec_rate / alloc.ar_rate
                            } else {
                                1.0
                            };
                            slot.hysteresis
                                .observe_ratio(extracted.len(), max_ctx_len, ratio);
                        }
                        // GPU-charged planning chose `[1; n]`, but eligible SAM
                        // lanes can run purely on CPU (`propose_ms = 0.0`) with
                        // non-SAM peers pinned to 1-row AR (zero DFlash2 launch).
                        let cpu_rescue = if lookup_enabled && let Some(slot) = self.draft.as_ref() {
                            let cpu_plans: Vec<CpuSamLanePlan<'_>> = extracted
                                .iter()
                                .map(|e| CpuSamLanePlan {
                                    kept: e.lane.record.kept,
                                    sam_tokens: &e.sam_hit.tokens,
                                    match_len: e.sam_hit.match_len,
                                    cap: e.cap,
                                    adaptive: e.rule,
                                    greedy: e.greedy,
                                    acceptance: &e.lane.lookup_acceptance,
                                })
                                .collect();
                            plan_cpu_only_sam_rows(
                                &slot.cost_model,
                                &cpu_plans,
                                max_ctx_len,
                                vocab_size,
                            )
                        } else {
                            None
                        };
                        if let Some(cpu_sam_rows) = cpu_rescue {
                            (Some(cpu_sam_rows.clone()), Some(cpu_sam_rows))
                        } else {
                            (pre, None)
                        }
                    } else {
                        // Wave passed the pre-propose gate: size per-lane rows
                        // using sunk-cost selection (`propose_ms = 0.0`) so
                        // `propose_with_batched` never under-generates or
                        // double-charges `propose_ms`, then apply narrow-width
                        // exploration probes when stuck at high verify width.
                        let mut sunk = self.draft.as_ref().map(|slot| {
                            slot.cost_model
                                .select_wave_rows_sunk_for_ctx(&specs, max_ctx_len)
                        });
                        if let Some(ref mut chosen) = sunk
                            && !chosen.is_empty()
                            && let Some(slot) = self.draft.as_mut()
                        {
                            let chosen_total: usize = chosen.iter().sum();
                            let min_total_rows: usize = extracted
                                .iter()
                                .zip(chosen.iter())
                                .map(|(e, &r)| if e.rule { 1 } else { r })
                                .sum();
                            if let Some(probe_cap) =
                                slot.cost_model.wave_explore_cap_for_ctx_with_floor(
                                    extracted.len(),
                                    chosen_total,
                                    min_total_rows,
                                    max_ctx_len,
                                )
                            {
                                let adaptive_flags: Vec<bool> =
                                    extracted.iter().map(|e| e.rule).collect();
                                WaveCostModel::trim_adaptive_wave_rows(
                                    chosen,
                                    &adaptive_flags,
                                    probe_cap,
                                );
                            }
                        }
                        (pre, sunk)
                    }
                } else {
                    (None, None)
                };
            if pre_rows
                .as_ref()
                .is_some_and(|rows| !rows.is_empty() && rows.iter().all(|&r| r <= 1))
            {
                let ar_wave_lanes = extracted.len();
                // Flush any deferred `append_batched` context arrays before
                // exiting early without entering `propose_with_batched`.
                let mut deferred_flush_failed = false;
                if follow_batch_deferred {
                    let mut arrays = Vec::new();
                    for e in &extracted {
                        if batch_append_ids.contains(&e.seq) {
                            e.lane.context.collect_arrays(&mut arrays);
                        }
                    }
                    if !arrays.is_empty() {
                        let flush_res = if !crate::accelerator::host_has_metal()
                            && crate::accelerator::cuda_ops_available()
                        {
                            MxArray::async_eval_arrays_with_context(
                                &arrays,
                                "qwen4::draft::follow_batch",
                            )
                        } else {
                            MxArray::flush_graph_barrier_with_context(
                                &arrays,
                                "qwen4::draft::follow_batch",
                            )
                        };
                        if flush_res.is_err() {
                            deferred_flush_failed = true;
                        }
                    }
                }
                if deferred_flush_failed {
                    let mut retry_lanes = Vec::with_capacity(extracted.len());
                    for mut e in extracted {
                        if batch_append_ids.contains(&e.seq)
                            && let Err(rb_err) = e.lane.restore_rollback()
                        {
                            tracing::warn!(
                                "Qwen4Exp draft: [1;n] gate rollback failed for seq {}: {rb_err}; failing lane",
                                e.seq
                            );
                            e.lane.active_turn = false;
                            if let Some(slot) = self.draft.as_mut() {
                                slot.lanes.insert(e.seq, e.lane);
                            }
                            results[e.idx] = Some(Err(Error::from_reason(format!(
                                "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                rb_err.reason
                            ))));
                            continue;
                        }
                        if let Some(slot) = self.draft.as_mut() {
                            slot.lanes.insert(e.seq, e.lane);
                        }
                        retry_lanes.push((e.idx, e.seq, e.pos, e.cap, e.rule));
                    }
                    for (idx, seq, pos, cap, rule) in retry_lanes {
                        let anchor = requests[idx].anchor;
                        let solo_res = (|| -> Result<()> {
                            let active_seq = self.active_seq;
                            let decoder_history = self.decoder.history.as_slice();
                            let rows = &self.rows;
                            let history = seq_history_ref(active_seq, decoder_history, rows, seq)
                                .ok_or_else(|| {
                                Error::from_reason(format!(
                                    "Qwen4 draft proposal: unknown sequence {seq}"
                                ))
                            })?;
                            let slot = self
                                .draft
                                .as_mut()
                                .ok_or_else(|| Error::from_reason("Qwen4 draft missing"))?;
                            let model = Arc::clone(&slot.model);
                            let lane = slot
                                .lanes
                                .get_mut(&seq)
                                .ok_or_else(|| Error::from_reason("Qwen4 draft lane missing"))?;
                            let passes = std::mem::take(&mut lane.pending_taps);
                            if !passes.is_empty()
                                || usize::try_from(lane.context.logical_len()).ok()
                                    != Some(history.len())
                            {
                                follow_history(&model, &mut lane.context, &passes, history)?;
                            }
                            lane.pre_propose_rollback = None;
                            lane.context.clear_pre_propose_handles();
                            #[cfg(any(test, feature = "test-hooks"))]
                            if rule {
                                slot.chosen.push((seq, None, lane.record.kept, cap + 1, 1));
                            }
                            #[cfg(not(any(test, feature = "test-hooks")))]
                            let _ = (cap, rule);
                            lane.record.offer_count(pos, anchor, 0);
                            #[cfg(any(test, feature = "test-hooks"))]
                            slot.offered.push((seq, pos, 0));
                            Ok(())
                        })();
                        match solo_res {
                            Ok(()) => {
                                self.decoder
                                    .weights
                                    .live
                                    .draft_one_row_cycles
                                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                                results[idx] = Some(Ok(empty_proposal()));
                            }
                            Err(err) => {
                                results[idx] = Some(Err(Error::from_reason(format!(
                                    "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                    err.reason
                                ))));
                            }
                        }
                    }
                    if let Some(slot) = self.draft.as_mut() {
                        slot.cost_model.note_ar_skip_wave(ar_wave_lanes);
                    }
                    return results
                        .into_iter()
                        .map(|r| r.unwrap_or_else(|| Ok(empty_proposal())))
                        .collect();
                }
                for mut e in extracted {
                    let anchor = requests[e.idx].anchor;
                    e.lane.pre_propose_rollback = None;
                    e.lane.context.clear_pre_propose_handles();
                    #[cfg(any(test, feature = "test-hooks"))]
                    if e.rule
                        && let Some(slot) = self.draft.as_mut()
                    {
                        slot.chosen
                            .push((e.seq, None, e.lane.record.kept, e.cap + 1, 1));
                    }
                    e.lane.record.offer_count(e.pos, anchor, 0);
                    self.decoder
                        .weights
                        .live
                        .draft_one_row_cycles
                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    #[cfg(any(test, feature = "test-hooks"))]
                    if let Some(slot) = self.draft.as_mut() {
                        slot.offered.push((e.seq, e.pos, 0));
                    }
                    if let Some(slot) = self.draft.as_mut() {
                        slot.lanes.insert(e.seq, e.lane);
                    }
                    results[e.idx] = Some(Ok(empty_proposal()));
                }
                if let Some(slot) = self.draft.as_mut() {
                    slot.cost_model.note_ar_skip_wave(ar_wave_lanes);
                }
                return results
                    .into_iter()
                    .map(|r| r.unwrap_or_else(|| Ok(empty_proposal())))
                    .collect();
            }

            if let Some(ref rows) = sunk_pre_rows {
                for (e, &r) in extracted.iter_mut().zip(rows.iter()) {
                    e.sunk_row = Some(r);
                }
            }

            // Branch A CPU fast path (`!any_lane_uses_confidence`): resolve both
            // zero-draft AR lanes (`target_row <= 1`) and lanes with strong
            // calibrated SAM matches directly on CPU without launching DFlash2
            // for them, deferring any `append_batched` context flushes so all
            // skipped lanes flush together in ONE batched flush call instead of
            // one CB flush per lane, while `dflash_extracted` only retains lanes
            // with `lane_draft_cap >= 1`.
            let mut deferred_ctx_flush_seqs: Vec<(usize, SeqId)> = Vec::new();
            let mut sam_used_rows = 0usize;
            let run_branch_a_cpu_partition = !any_lane_uses_confidence
                && (lookup_enabled
                    || sunk_pre_rows
                        .as_ref()
                        .is_some_and(|rows| rows.iter().any(|&r| r <= 1)));
            if run_branch_a_cpu_partition {
                let target_rows: Vec<usize> = if let Some(ref rows) = sunk_pre_rows {
                    rows.clone()
                } else {
                    let max_wave_rows = super::lanes::verify_lane_max_total_rows();
                    let mut fixed_rows: Vec<usize> = extracted.iter().map(|e| e.cap + 1).collect();
                    let mut total: usize = fixed_rows.iter().sum();
                    while total > max_wave_rows {
                        if let Some((i, _)) = fixed_rows
                            .iter()
                            .enumerate()
                            .filter(|(_, r)| **r > 1)
                            .max_by_key(|(_, r)| **r)
                        {
                            fixed_rows[i] -= 1;
                            total -= 1;
                        } else {
                            break;
                        }
                    }
                    fixed_rows
                };
                let mut dflash_extracted = Vec::with_capacity(extracted.len());
                for (mut e, target_row) in extracted.into_iter().zip(target_rows) {
                    let lane_draft_cap = target_row.saturating_sub(1).min(e.cap);
                    if lane_draft_cap == 0 {
                        if follow_batch_deferred && batch_append_ids.contains(&e.seq) {
                            deferred_ctx_flush_seqs.push((e.idx, e.seq));
                        } else {
                            e.lane.pre_propose_rollback = None;
                            e.lane.context.clear_pre_propose_handles();
                        }
                        sam_used_rows = sam_used_rows.saturating_add(1);
                        let anchor = requests[e.idx].anchor;
                        e.lane.record.offer_count(e.pos, anchor, 0);
                        self.decoder
                            .weights
                            .live
                            .draft_one_row_cycles
                            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                        #[cfg(any(test, feature = "test-hooks"))]
                        if let Some(slot) = self.draft.as_mut() {
                            if e.rule {
                                slot.chosen
                                    .push((e.seq, None, e.lane.record.kept, e.cap + 1, 1));
                            }
                            slot.offered.push((e.seq, e.pos, 0));
                        }
                        if let Some(slot) = self.draft.as_mut() {
                            slot.lanes.insert(e.seq, e.lane);
                        }
                        results[e.idx] = Some(Ok(empty_proposal()));
                        continue;
                    }
                    let sam_prop = lookup_enabled
                        .then(|| {
                            branch_a_sam_take(
                                e.greedy,
                                &e.lane.record.kept,
                                &e.sam_hit.tokens,
                                e.sam_hit.match_len,
                                lane_draft_cap,
                                vocab_size,
                                &e.lane.lookup_acceptance,
                            )
                        })
                        .flatten()
                        .and_then(|take| {
                            let chosen = e.sam_hit.tokens[..take].to_vec();
                            let draft_ids: Vec<i32> = chosen.iter().map(|&t| t as i32).collect();
                            let draft_sparse_dists = if e.greedy {
                                Vec::new()
                            } else {
                                chosen
                                    .iter()
                                    .map(|&tok| {
                                        SparseDistribution::from_parts(
                                            vec![tok as i32],
                                            vec![1.0],
                                            vocab_size,
                                        )
                                    })
                                    .collect::<Result<Vec<_>>>()
                                    .ok()?
                            };
                            Some((
                                chosen,
                                DsparkProposal {
                                    draft_ids,
                                    device_draft_ids: None,
                                    device_draft_sparse: None,
                                    draft_dists: Vec::new(),
                                    draft_sparse_dists,
                                    keep_probabilities: None,
                                },
                            ))
                        });
                    if let Some((chosen_tokens, prop)) = sam_prop {
                        if follow_batch_deferred && batch_append_ids.contains(&e.seq) {
                            deferred_ctx_flush_seqs.push((e.idx, e.seq));
                        } else {
                            e.lane.pre_propose_rollback = None;
                            e.lane.context.clear_pre_propose_handles();
                        }
                        let draft_len = chosen_tokens.len();
                        sam_used_rows = sam_used_rows.saturating_add(draft_len + 1);
                        let anchor = requests[e.idx].anchor;
                        e.lane.last_lookup_offer = Some(LastLookupOffer {
                            position: e.pos,
                            anchor,
                            match_len: e.sam_hit.match_len,
                            sampled: !e.greedy,
                            agreements: vec![LookupAgreement::Unknown; draft_len],
                            tokens: chosen_tokens,
                        });
                        #[cfg(any(test, feature = "test-hooks"))]
                        if let Some(slot) = self.draft.as_mut() {
                            if e.rule {
                                slot.chosen.push((
                                    e.seq,
                                    None,
                                    e.lane.record.kept,
                                    e.cap + 1,
                                    draft_len + 1,
                                ));
                            }
                            slot.offered.push((e.seq, e.pos, draft_len));
                        }
                        if let Some(slot) = self.draft.as_mut() {
                            slot.lanes.insert(e.seq, e.lane);
                        }
                        results[e.idx] = Some(Ok(prop));
                    } else {
                        dflash_extracted.push(e);
                    }
                }
                extracted = dflash_extracted;
                if extracted.is_empty() {
                    flush_deferred_draft_contexts(
                        self.draft.as_mut(),
                        self.active_seq,
                        self.decoder.history.as_slice(),
                        &self.rows,
                        &deferred_ctx_flush_seqs,
                        &mut results,
                    );
                    return results
                        .into_iter()
                        .map(|r| r.unwrap_or_else(|| Ok(empty_proposal())))
                        .collect();
                }
                max_cap = extracted.iter().map(|e| e.cap).max().unwrap_or(0);
                sunk_pre_rows = extracted.iter().map(|e| e.sunk_row).collect();
            }

            let mut req_slots: Vec<Option<&mut ScheduledProposalRequest<'_>>> =
                requests.iter_mut().map(Some).collect();
            let mut batch_lanes = Vec::with_capacity(extracted.len());
            let mut batch_rngs: Vec<&mut dyn rand::Rng> = Vec::with_capacity(extracted.len());
            for e in extracted.iter_mut() {
                if let Some(req) = req_slots[e.idx].take() {
                    let temperature = req
                        .params
                        .sampling_config
                        .unwrap_or_default()
                        .temperature
                        .unwrap_or(1.0);
                    let device_path = req.params.repetition_penalty == 1.0
                        && req.params.presence_penalty == 0.0
                        && req.params.frequency_penalty == 0.0;
                    batch_lanes.push(DFlash2BatchProposalLane {
                        context: &mut e.lane.context,
                        anchor: req.anchor,
                        temperature,
                        device_path,
                        want_confidence: e.rule && e.greedy,
                    });
                    batch_rngs.push(req.rng);
                }
            }
            // Size the LM-head projection limit using `sunk_pre_rows` (not `pre_rows`)
            // so `propose_with_batched` never under-generates relative to post-propose
            // sunk-cost wave selection.
            let eff_max_cap = sunk_pre_rows
                .as_ref()
                .and_then(|rows| rows.iter().map(|&r| r.saturating_sub(1)).max())
                .map_or(max_cap, |sunk_max| sunk_max.min(max_cap));
            let limit =
                (eff_max_cap > 0 && eff_max_cap < DFLASH2_DRAFT_PROPOSALS).then_some(eff_max_cap);
            let propose_started = Instant::now();
            let raw_results = model.propose_with_batched(
                &mut self.decoder.draft_view_with_limit(limit),
                &mut batch_lanes,
                &mut batch_rngs,
                DFLASH2_DRAFT_PROPOSALS,
            );
            drop(batch_lanes);
            drop(batch_rngs);
            #[cfg(any(test, feature = "test-hooks"))]
            if let Some(slot) = self.draft.as_mut() {
                slot.batched_propose_waves += 1;
            }

            // When no lane in this wave needs adaptive-depth host confidence
            // readback (`rule == true` with greedy `SelectorPath::Device` or
            // an explicit `Some(conf_arr)`), return lazy `device_draft_ids` +
            // `device_draft_sparse` directly to `speculative.rs` without an
            // internal blocking eval. Sampled device lanes (`SelectorPath::Sampled`
            // with `conf_arr == None`) NEVER trigger a blocking sync here: their
            // adaptive depth uses prior-cycle `DraftRecord::kept` (zero-sync GPU
            // slicing) so `propose_ms[L]` is not inflated by prior async work.
            let any_adaptive_device = extracted.iter().zip(&raw_results).any(|(e, raw)| {
                e.rule
                    && matches!(
                        raw,
                        Ok((SelectorPath::Device(_), _, _)) | Ok((_, _, Some(_)))
                    )
            });

            let anchors: Vec<u32> = extracted.iter().map(|e| requests[e.idx].anchor).collect();

            if !any_adaptive_device {
                let wave_lanes = extracted.len();
                let mut any_device_output = false;
                let mut any_ok_host = false;
                let sam_overrides: Vec<Option<LookupAgreement>> = extracted
                    .iter()
                    .zip(&raw_results)
                    .map(|(e, raw)| {
                        let Ok((path, _, _)) = raw else {
                            return None;
                        };
                        let hit = e.sam_batch_hit.as_ref()?;
                        match path {
                            SelectorPath::Host(ids) => sam_should_override_after_dflash(
                                hit,
                                e.greedy,
                                ids.first().map(|&id| id as u32),
                            ),
                            SelectorPath::Device(_) | SelectorPath::Sampled { .. } => {
                                if run_branch_a_cpu_partition {
                                    // Branch A CPU partition already evaluated calibrated
                                    // `branch_a_sam_take` before launching `propose_with_batched`.
                                    None
                                } else {
                                    sam_should_override_after_dflash(hit, e.greedy, None)
                                }
                            }
                        }
                    })
                    .collect();
                let any_adaptive = extracted
                    .iter()
                    .zip(&raw_results)
                    .any(|(e, raw)| e.rule && raw.is_ok());
                // `propose_with_batched` has already executed, so ALWAYS use
                // sunk-cost wave selection (`propose_ms = 0.0`, either reusing
                // the pre-computed `sunk_pre_rows` when all lanes succeeded
                // without post-DFlash2 SAM overrides, or recomputing sunk rows).
                let joint_rows: Option<Vec<usize>> = if any_adaptive {
                    if raw_results.iter().all(Result::is_ok)
                        && sam_overrides.iter().all(Option::is_none)
                        && let Some(rows) = sunk_pre_rows
                    {
                        Some(rows)
                    } else {
                        let max_ctx_len = extracted
                            .iter()
                            .zip(&raw_results)
                            .filter(|(_, raw)| raw.is_ok())
                            .map(|(e, _)| e.pos)
                            .max()
                            .unwrap_or(0);
                        let specs: Vec<WaveLaneSpec<'_>> = extracted
                            .iter()
                            .zip(&raw_results)
                            .zip(&sam_overrides)
                            .filter(|((_, raw), _)| raw.is_ok())
                            .map(|((e, _), ov)| {
                                if let (Some(hit), Some(agreement)) =
                                    (e.sam_batch_hit.as_ref(), *ov)
                                {
                                    WaveLaneSpec {
                                        kept: sam_kept_rates(
                                            &e.lane.lookup_acceptance,
                                            !e.greedy,
                                            hit.match_len,
                                            agreement,
                                            hit.tokens.len(),
                                        ),
                                        confidence: None,
                                        cap: e.cap.min(hit.tokens.len()),
                                        adaptive: e.rule,
                                    }
                                } else {
                                    WaveLaneSpec {
                                        kept: e.lane.record.kept,
                                        confidence: None,
                                        cap: e.cap,
                                        adaptive: e.rule,
                                    }
                                }
                            })
                            .collect();
                        self.draft.as_ref().map(|slot| {
                            let mut rows = slot
                                .cost_model
                                .select_wave_rows_sunk_for_ctx(&specs, max_ctx_len);
                            if sam_used_rows > 0 {
                                let remaining_budget = super::lanes::verify_lane_max_total_rows()
                                    .saturating_sub(sam_used_rows);
                                let adaptive_flags: Vec<bool> =
                                    specs.iter().map(|s| s.adaptive).collect();
                                WaveCostModel::trim_adaptive_wave_rows(
                                    &mut rows,
                                    &adaptive_flags,
                                    remaining_budget,
                                );
                            }
                            rows
                        })
                    }
                } else {
                    // Enforce total wave rows <= `verify_lane_max_total_rows()`
                    // across both SAM-resolved and DFlash2-run fixed-depth lanes.
                    let max_wave_rows =
                        super::lanes::verify_lane_max_total_rows().saturating_sub(sam_used_rows);
                    let mut fixed_rows: Vec<usize> = extracted
                        .iter()
                        .zip(&raw_results)
                        .zip(&sam_overrides)
                        .filter(|((_, raw), _)| raw.is_ok())
                        .map(|((e, _), ov)| {
                            let eff = if let (Some(hit), Some(_)) = (e.sam_batch_hit.as_ref(), *ov)
                            {
                                e.cap.min(hit.tokens.len())
                            } else {
                                e.cap
                            };
                            eff + 1
                        })
                        .collect();
                    let mut total: usize = fixed_rows.iter().sum();
                    while total > max_wave_rows {
                        if let Some((idx, _)) = fixed_rows
                            .iter()
                            .enumerate()
                            .filter(|(_, r)| **r > 1)
                            .max_by_key(|(_, r)| **r)
                        {
                            fixed_rows[idx] -= 1;
                            total -= 1;
                        } else {
                            break;
                        }
                    }
                    Some(fixed_rows)
                };
                let mut ok_cursor = 0usize;
                for (((e, raw), anchor), ov) in extracted
                    .into_iter()
                    .zip(raw_results)
                    .zip(anchors)
                    .zip(sam_overrides)
                {
                    let ExtractedBatchLane {
                        idx,
                        seq,
                        pos,
                        cap,
                        rule,
                        greedy,
                        sam_batch_hit,
                        mut lane,
                        ..
                    } = e;
                    let res = match raw {
                        Ok((path, sparse_host, _conf_arr)) => {
                            let selected_rows = joint_rows
                                .as_ref()
                                .and_then(|rows| rows.get(ok_cursor).copied());
                            ok_cursor += 1;
                            let eff_cap =
                                selected_rows.map_or(cap, |r| r.saturating_sub(1).min(cap));
                            if let (Some(hit), Some(agreement)) = (sam_batch_hit.as_ref(), ov) {
                                let is_device_path = matches!(
                                    path,
                                    SelectorPath::Device(_) | SelectorPath::Sampled { .. }
                                );
                                if !is_device_path {
                                    any_ok_host = true;
                                } else {
                                    lane.context.restore_pre_propose_handles();
                                    if follow_batch_deferred && batch_append_ids.contains(&seq) {
                                        deferred_ctx_flush_seqs.push((idx, seq));
                                    }
                                }
                                let sam_cap = eff_cap.min(hit.tokens.len());
                                #[cfg(any(test, feature = "test-hooks"))]
                                if rule && let Some(slot) = self.draft.as_mut() {
                                    slot.chosen.push((
                                        seq,
                                        None,
                                        lane.record.kept,
                                        cap + 1,
                                        sam_cap + 1,
                                    ));
                                }
                                let sam_res =
                                    build_sam_proposal(&hit.tokens, sam_cap, greedy, vocab_size);
                                match sam_res {
                                    Ok(proposal) => {
                                        let draft_len = proposal.draft_ids.len();
                                        if draft_len > 0 {
                                            let mut agreements =
                                                vec![LookupAgreement::Unknown; draft_len];
                                            agreements[0] = agreement;
                                            lane.last_lookup_offer = Some(LastLookupOffer {
                                                position: pos,
                                                anchor,
                                                match_len: hit.match_len,
                                                sampled: !greedy,
                                                agreements,
                                                tokens: hit.tokens[..draft_len].to_vec(),
                                            });
                                        } else {
                                            lane.record.offer_count(pos, anchor, 0);
                                            self.decoder
                                                .weights
                                                .live
                                                .draft_one_row_cycles
                                                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                                        }
                                        #[cfg(any(test, feature = "test-hooks"))]
                                        if let Some(slot) = self.draft.as_mut() {
                                            slot.offered.push((seq, pos, draft_len));
                                        }
                                        Ok(proposal)
                                    }
                                    Err(err) => Err(Error::from_reason(format!(
                                        "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                        err.reason
                                    ))),
                                }
                            } else {
                                let (proposal, draft_len) = match path {
                                    SelectorPath::Device(ids) => {
                                        #[cfg(any(test, feature = "test-hooks"))]
                                        if rule && let Some(slot) = self.draft.as_mut() {
                                            slot.chosen.push((
                                                seq,
                                                None,
                                                lane.record.kept,
                                                cap + 1,
                                                eff_cap + 1,
                                            ));
                                        }
                                        if eff_cap == 0 {
                                            lane.context.restore_pre_propose_handles();
                                            if follow_batch_deferred
                                                && batch_append_ids.contains(&seq)
                                            {
                                                deferred_ctx_flush_seqs.push((idx, seq));
                                            }
                                            lane.record.offer_count(pos, anchor, 0);
                                            (empty_proposal(), 0)
                                        } else {
                                            any_device_output = true;
                                            let mut prop = DsparkProposal {
                                                draft_ids: Vec::new(),
                                                device_draft_ids: Some(ids),
                                                device_draft_sparse: None,
                                                draft_dists: Vec::new(),
                                                draft_sparse_dists: Vec::new(),
                                                keep_probabilities: None,
                                            };
                                            prop.truncate(eff_cap);
                                            let len = prop.draft_len().unwrap_or(0);
                                            lane.record.offer_count(pos, anchor, len);
                                            (prop, len)
                                        }
                                    }
                                    SelectorPath::Sampled { ids, rows } => {
                                        #[cfg(any(test, feature = "test-hooks"))]
                                        if rule && let Some(slot) = self.draft.as_mut() {
                                            slot.chosen.push((
                                                seq,
                                                None,
                                                lane.record.kept,
                                                cap + 1,
                                                eff_cap + 1,
                                            ));
                                        }
                                        if eff_cap == 0 {
                                            lane.context.restore_pre_propose_handles();
                                            if follow_batch_deferred
                                                && batch_append_ids.contains(&seq)
                                            {
                                                deferred_ctx_flush_seqs.push((idx, seq));
                                            }
                                            lane.record.offer_count(pos, anchor, 0);
                                            (empty_proposal(), 0)
                                        } else {
                                            any_device_output = true;
                                            let mut prop = DsparkProposal {
                                                draft_ids: Vec::new(),
                                                device_draft_ids: Some(ids),
                                                device_draft_sparse: if greedy {
                                                    None
                                                } else {
                                                    Some(rows)
                                                },
                                                draft_dists: Vec::new(),
                                                draft_sparse_dists: Vec::new(),
                                                keep_probabilities: None,
                                            };
                                            prop.truncate(eff_cap);
                                            let len = prop.draft_len().unwrap_or(0);
                                            lane.record.offer_count(pos, anchor, len);
                                            (prop, len)
                                        }
                                    }
                                    SelectorPath::Host(ids) => {
                                        any_ok_host = true;
                                        let ids_u32: Vec<u32> =
                                            ids.iter().map(|&id| id as u32).collect();
                                        let rows = if rule {
                                            let rows = selected_rows.unwrap_or_else(|| {
                                                self.draft.as_ref().map_or_else(
                                                    || {
                                                        next_verify_rows(
                                                            None,
                                                            &lane.record,
                                                            cap + 1,
                                                        )
                                                    },
                                                    |slot| {
                                                        slot.cost_model.next_verify_rows_for_ctx(
                                                            None,
                                                            &lane.record,
                                                            cap + 1,
                                                            pos,
                                                        )
                                                    },
                                                )
                                            });
                                            #[cfg(any(test, feature = "test-hooks"))]
                                            if let Some(slot) = self.draft.as_mut() {
                                                slot.chosen.push((
                                                    seq,
                                                    None,
                                                    lane.record.kept,
                                                    cap + 1,
                                                    rows,
                                                ));
                                            }
                                            rows
                                        } else {
                                            eff_cap + 1
                                        };
                                        let mut prop = DsparkProposal {
                                            draft_ids: ids,
                                            device_draft_ids: None,
                                            device_draft_sparse: None,
                                            draft_dists: Vec::new(),
                                            draft_sparse_dists: if greedy {
                                                Vec::new()
                                            } else {
                                                sparse_host
                                            },
                                            keep_probabilities: None,
                                        };
                                        prop.truncate(rows - 1);
                                        let len = prop.draft_ids.len();
                                        if greedy {
                                            lane.record.offer(pos, anchor, &ids_u32);
                                        } else {
                                            lane.record.offer_count(pos, anchor, len);
                                        }
                                        (prop, len)
                                    }
                                };
                                if draft_len == 0 {
                                    self.decoder
                                        .weights
                                        .live
                                        .draft_one_row_cycles
                                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                                }
                                #[cfg(any(test, feature = "test-hooks"))]
                                if let Some(slot) = self.draft.as_mut() {
                                    slot.offered.push((seq, pos, draft_len));
                                }
                                Ok(proposal)
                            }
                        }
                        Err(error) => {
                            if let Err(rb_err) = lane.restore_rollback() {
                                tracing::warn!(
                                    "Qwen4Exp draft: rollback restore failed for seq {seq}: {rb_err}; clearing lane"
                                );
                                lane.active_turn = false;
                            }
                            Err(Error::from_reason(format!(
                                "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                error.reason
                            )))
                        }
                    };
                    if let Some(slot) = self.draft.as_mut() {
                        slot.lanes.insert(seq, lane);
                    }
                    results[idx] = Some(res);
                }
                // Flush any batched skipped-lane deferred context arrays while
                // keeping active lazy `device_draft_ids` / `device_draft_sparse`
                // unevaluated until `speculative.rs`'s checked
                // `eval_scheduled_draft_arrays` (preserving error checking and
                // healthy-peer solo-retry recovery).
                flush_deferred_draft_contexts(
                    self.draft.as_mut(),
                    self.active_seq,
                    self.decoder.history.as_slice(),
                    &self.rows,
                    &deferred_ctx_flush_seqs,
                    &mut results,
                );
                if let Some(slot) = self.draft.as_mut() {
                    if any_device_output {
                        // Lazy device proposals evaluate in `speculative.rs`;
                        // complete the timer right after `eval_scheduled_draft_arrays`.
                        slot.cost_model
                            .start_propose_wave(wave_lanes, propose_started);
                    } else if any_ok_host {
                        // Host-path proposals already synced inside `propose_with_batched`.
                        let propose_elapsed_ms = propose_started.elapsed().as_secs_f64() * 1e3;
                        slot.cost_model
                            .observe_propose(wave_lanes, propose_elapsed_ms);
                    }
                }
            } else {
                flush_deferred_draft_contexts(
                    self.draft.as_mut(),
                    self.active_seq,
                    self.decoder.history.as_slice(),
                    &self.rows,
                    &deferred_ctx_flush_seqs,
                    &mut results,
                );
                // At least one lane requires adaptive-depth confidence readback
                // (`rule == true`). Evaluate all device-path outputs in this wave
                // together; on error, preserve healthy Host lanes untouched,
                // discard poisoned device outputs, restore pre-propose handles
                // for affected lanes, and retry them solo so healthy peers survive.
                let mut evaluated_in_batch = vec![false; extracted.len()];
                let batch_eval = {
                    let mut eval_list: Vec<&MxArray> = Vec::new();
                    for (k, raw) in raw_results.iter().enumerate() {
                        if let Ok((path, _, conf)) = raw {
                            let before = eval_list.len();
                            match path {
                                SelectorPath::Device(ids) => eval_list.push(ids),
                                SelectorPath::Sampled { ids, rows } => {
                                    eval_list.push(ids);
                                    eval_list.push(&rows.ids);
                                    eval_list.push(&rows.probs);
                                }
                                SelectorPath::Host(_) => {}
                            }
                            if let Some(c) = conf {
                                eval_list.push(c);
                            }
                            evaluated_in_batch[k] = eval_list.len() > before;
                        }
                    }
                    if eval_list.is_empty() {
                        Ok(())
                    } else {
                        MxArray::eval_arrays_with_context(&eval_list, "qwen4::draft::propose_batch")
                    }
                };

                if batch_eval.is_err() {
                    let mut solo_retry: Vec<(usize, SeqId, usize)> = Vec::new();
                    for (((e, raw), anchor), in_eval) in extracted
                        .into_iter()
                        .zip(raw_results)
                        .zip(anchors)
                        .zip(evaluated_in_batch)
                    {
                        let ExtractedBatchLane {
                            idx,
                            seq,
                            pos,
                            cap,
                            rule,
                            greedy,
                            mut lane,
                            ..
                        } = e;
                        if in_eval {
                            drop(raw);
                            if let Err(rb_err) = lane.restore_rollback() {
                                tracing::warn!(
                                    "Qwen4Exp draft: rollback restore failed for seq {seq}: {rb_err}; failing lane"
                                );
                                lane.active_turn = false;
                                if let Some(slot) = self.draft.as_mut() {
                                    slot.lanes.insert(seq, lane);
                                }
                                results[idx] = Some(Err(Error::from_reason(format!(
                                    "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                    rb_err.reason
                                ))));
                                continue;
                            }
                            if let Some(slot) = self.draft.as_mut() {
                                slot.lanes.insert(seq, lane);
                            }
                            solo_retry.push((idx, seq, cap));
                            continue;
                        }
                        let res = match raw {
                            Ok((SelectorPath::Host(ids), sparse_host, None)) => {
                                let ids_u32: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
                                let rows = if rule {
                                    let rows = self.draft.as_ref().map_or_else(
                                        || next_verify_rows(None, &lane.record, cap + 1),
                                        |slot| {
                                            slot.cost_model.next_verify_rows_for_ctx(
                                                None,
                                                &lane.record,
                                                cap + 1,
                                                pos,
                                            )
                                        },
                                    );
                                    #[cfg(any(test, feature = "test-hooks"))]
                                    if let Some(slot) = self.draft.as_mut() {
                                        slot.chosen.push((
                                            seq,
                                            None,
                                            lane.record.kept,
                                            cap + 1,
                                            rows,
                                        ));
                                    }
                                    rows
                                } else {
                                    cap + 1
                                };
                                let mut prop = DsparkProposal {
                                    draft_ids: ids,
                                    device_draft_ids: None,
                                    device_draft_sparse: None,
                                    draft_dists: Vec::new(),
                                    draft_sparse_dists: if greedy {
                                        Vec::new()
                                    } else {
                                        sparse_host
                                    },
                                    keep_probabilities: None,
                                };
                                prop.truncate(rows - 1);
                                let draft_len = prop.draft_ids.len();
                                if greedy {
                                    lane.record.offer(pos, anchor, &ids_u32);
                                } else {
                                    lane.record.offer_count(pos, anchor, draft_len);
                                }
                                if draft_len == 0 {
                                    self.decoder
                                        .weights
                                        .live
                                        .draft_one_row_cycles
                                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                                }
                                #[cfg(any(test, feature = "test-hooks"))]
                                if let Some(slot) = self.draft.as_mut() {
                                    slot.offered.push((seq, pos, draft_len));
                                }
                                Ok(prop)
                            }
                            Ok(_) => {
                                if let Err(rb_err) = lane.restore_rollback() {
                                    tracing::warn!(
                                        "Qwen4Exp draft: rollback restore failed for seq {seq}: {rb_err}; failing lane"
                                    );
                                    lane.active_turn = false;
                                    if let Some(slot) = self.draft.as_mut() {
                                        slot.lanes.insert(seq, lane);
                                    }
                                    results[idx] = Some(Err(Error::from_reason(format!(
                                        "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                        rb_err.reason
                                    ))));
                                    continue;
                                }
                                if let Some(slot) = self.draft.as_mut() {
                                    slot.lanes.insert(seq, lane);
                                }
                                solo_retry.push((idx, seq, cap));
                                continue;
                            }
                            Err(error) => {
                                if let Err(rb_err) = lane.restore_rollback() {
                                    tracing::warn!(
                                        "Qwen4Exp draft: rollback restore failed for seq {seq}: {rb_err}; clearing lane"
                                    );
                                    lane.active_turn = false;
                                }
                                Err(Error::from_reason(format!(
                                    "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                    error.reason
                                )))
                            }
                        };
                        if let Some(slot) = self.draft.as_mut() {
                            slot.lanes.insert(seq, lane);
                        }
                        results[idx] = Some(res);
                    }
                    for (idx, seq, cap) in solo_retry {
                        let req = &mut requests[idx];
                        let res = self.activate_paged_seq(seq).and_then(|()| {
                            self.propose_draft(seq, req.anchor, cap, req.params, req.rng)
                        });
                        results[idx] = Some(res);
                    }
                } else {
                    // Record observed batched proposal wall time right at the
                    // existing `propose_batch` eval boundary (zero new syncs).
                    let propose_elapsed_ms = propose_started.elapsed().as_secs_f64() * 1e3;
                    let wave_lanes = extracted.len();
                    if let Some(slot) = self.draft.as_mut() {
                        slot.cost_model
                            .observe_propose(wave_lanes, propose_elapsed_ms);
                    }

                    // Decode every healthy lane's proposal & confidence first so
                    // `WaveCostModel::select_wave_rows` allocates ragged verify
                    // lengths jointly across the whole wave.
                    enum DecodedPayload {
                        Adaptive {
                            ids: Vec<u32>,
                            sparse: Vec<SparseDistribution>,
                            device_sparse: Option<DeviceSparseRows>,
                            confidence: Option<Vec<f32>>,
                        },
                        Fixed {
                            proposal: DsparkProposal,
                            host_ids: Option<Vec<u32>>,
                        },
                    }
                    struct DecodedLane {
                        idx: usize,
                        seq: SeqId,
                        pos: usize,
                        #[cfg(any(test, feature = "test-hooks"))]
                        cap: usize,
                        effective_cap: usize,
                        rule: bool,
                        greedy: bool,
                        anchor: u32,
                        kept_override: [f64; DRAFT_VERIFY_ROWS - 1],
                        original_dflash_ids: Option<Vec<u32>>,
                        pending_lookup_offer: Option<LastLookupOffer>,
                        lane: DraftLane,
                        payload: DecodedPayload,
                    }

                    let mut decoded_ok: Vec<DecodedLane> = Vec::with_capacity(extracted.len());
                    for ((e, raw), anchor) in extracted.into_iter().zip(raw_results).zip(anchors) {
                        let ExtractedBatchLane {
                            idx,
                            seq,
                            pos,
                            cap,
                            rule,
                            greedy,
                            sam_hit,
                            sam_batch_hit,
                            mut lane,
                            ..
                        } = e;
                        let sampled_direct_hit = (!greedy && lookup_enabled)
                            .then(|| sam_batch_hit.filter(|h| h.direct_override))
                            .flatten();
                        let decoded = (|| -> Result<(
                            DecodedPayload,
                            Option<([f64; DRAFT_VERIFY_ROWS - 1], usize, LastLookupOffer)>,
                        )> {
                            let (path, sparse_host, conf_arr) = raw?;
                            if rule {
                                if let Some(hit) = sampled_direct_hit.as_ref() {
                                    let sam_kept = sam_kept_rates(
                                        &lane.lookup_acceptance,
                                        true,
                                        hit.match_len,
                                        LookupAgreement::Unknown,
                                        hit.tokens.len(),
                                    );
                                    let sam_sparse =
                                        build_sam_sparse_dists(&hit.tokens, vocab_size)?;
                                    let offer = LastLookupOffer {
                                        position: pos,
                                        anchor,
                                        match_len: hit.match_len,
                                        sampled: true,
                                        agreements: vec![
                                            LookupAgreement::Unknown;
                                            hit.tokens.len()
                                        ],
                                        tokens: hit.tokens.clone(),
                                    };
                                    return Ok((
                                        DecodedPayload::Adaptive {
                                            ids: hit.tokens.clone(),
                                            sparse: sam_sparse,
                                            device_sparse: None,
                                            confidence: None,
                                        },
                                        Some((sam_kept, hit.tokens.len(), offer)),
                                    ));
                                }
                                let (ids, sparse, device_sparse) = match path {
                                    SelectorPath::Device(ids) => {
                                        (ids.to_uint32()?.to_vec(), Vec::new(), None)
                                    }
                                    SelectorPath::Host(ids) => (
                                        ids.into_iter().map(|id| id as u32).collect(),
                                        if greedy { Vec::new() } else { sparse_host },
                                        None,
                                    ),
                                    SelectorPath::Sampled { ids, rows } => (
                                        ids.to_uint32()?.to_vec(),
                                        Vec::new(),
                                        if greedy { None } else { Some(rows) },
                                    ),
                                };
                                let confidence = conf_arr
                                    .map(|v| v.to_float32().map(|s| s.to_vec()))
                                    .transpose()?;
                                Ok((
                                    DecodedPayload::Adaptive {
                                        ids,
                                        sparse,
                                        device_sparse,
                                        confidence,
                                    },
                                    None,
                                ))
                            } else {
                                if let Some(hit) = sampled_direct_hit.as_ref() {
                                    let sam_kept = sam_kept_rates(
                                        &lane.lookup_acceptance,
                                        true,
                                        hit.match_len,
                                        LookupAgreement::Unknown,
                                        hit.tokens.len(),
                                    );
                                    let sam_cap = cap.min(hit.tokens.len());
                                    let proposal = build_sam_proposal(
                                        &hit.tokens,
                                        sam_cap,
                                        false,
                                        vocab_size,
                                    )?;
                                    let offer = LastLookupOffer {
                                        position: pos,
                                        anchor,
                                        match_len: hit.match_len,
                                        sampled: true,
                                        agreements: vec![LookupAgreement::Unknown; sam_cap],
                                        tokens: hit.tokens[..sam_cap].to_vec(),
                                    };
                                    return Ok((
                                        DecodedPayload::Fixed {
                                            proposal,
                                            host_ids: None,
                                        },
                                        Some((sam_kept, hit.tokens.len(), offer)),
                                    ));
                                }
                                let (mut prop, host_ids) = match path {
                                    SelectorPath::Device(ids) => {
                                        let decoded_ids = if lookup_enabled
                                            && greedy
                                            && sam_hit.match_len >= LookupIndex::MIN_MATCH
                                            && !sam_hit.tokens.is_empty()
                                        {
                                            Some(ids.to_uint32()?.to_vec())
                                        } else {
                                            None
                                        };
                                        (
                                            DsparkProposal {
                                                draft_ids: Vec::new(),
                                                device_draft_ids: Some(ids),
                                                device_draft_sparse: None,
                                                draft_dists: Vec::new(),
                                                draft_sparse_dists: Vec::new(),
                                                keep_probabilities: None,
                                            },
                                            decoded_ids,
                                        )
                                    }
                                    SelectorPath::Sampled { ids, rows } => (
                                        DsparkProposal {
                                            draft_ids: Vec::new(),
                                            device_draft_ids: Some(ids),
                                            device_draft_sparse: if greedy {
                                                None
                                            } else {
                                                Some(rows)
                                            },
                                            draft_dists: Vec::new(),
                                            draft_sparse_dists: Vec::new(),
                                            keep_probabilities: None,
                                        },
                                        None,
                                    ),
                                    SelectorPath::Host(ids) => {
                                        let ids_u32: Vec<u32> =
                                            ids.iter().map(|&id| id as u32).collect();
                                        (
                                            DsparkProposal {
                                                draft_ids: ids,
                                                device_draft_ids: None,
                                                device_draft_sparse: None,
                                                draft_dists: Vec::new(),
                                                draft_sparse_dists: if greedy {
                                                    Vec::new()
                                                } else {
                                                    sparse_host
                                                },
                                                keep_probabilities: None,
                                            },
                                            Some(ids_u32),
                                        )
                                    }
                                };
                                prop.truncate(cap);
                                Ok((
                                    DecodedPayload::Fixed {
                                        proposal: prop,
                                        host_ids,
                                    },
                                    None,
                                ))
                            }
                        })();
                        match decoded {
                            Ok((mut payload, sampled_sam_override)) => {
                                let (
                                    mut kept_override,
                                    mut effective_cap,
                                    mut pending_lookup_offer,
                                ) = if let Some((sam_kept, sam_len, offer)) = sampled_sam_override {
                                    (sam_kept, cap.min(sam_len), Some(offer))
                                } else {
                                    (lane.record.kept, cap, None)
                                };
                                let mut original_dflash_ids = None;
                                // Merge calibrated SAM lookup continuations on host
                                // (zero extra GPU syncs: `batch_eval` already materialized
                                // all device arrays above).
                                if lookup_enabled
                                    && greedy
                                    && sam_hit.match_len >= LookupIndex::MIN_MATCH
                                    && !sam_hit.tokens.is_empty()
                                {
                                    match &mut payload {
                                        DecodedPayload::Adaptive {
                                            ids, confidence, ..
                                        } => {
                                            let merged = merge_dflash_with_sam(
                                                ids,
                                                confidence.as_deref(),
                                                lane.record.kept,
                                                &sam_hit.tokens,
                                                sam_hit.match_len,
                                                cap,
                                                &lane.lookup_acceptance,
                                            );
                                            if merged.substituted {
                                                original_dflash_ids = Some(ids.clone());
                                                *ids = merged.ids;
                                                effective_cap = ids.len().min(cap);
                                            }
                                            *confidence = merged.confidence;
                                            kept_override = merged.kept_override;
                                            if !merged.offer_tokens.is_empty() {
                                                pending_lookup_offer = Some(LastLookupOffer {
                                                    position: pos,
                                                    anchor,
                                                    match_len: sam_hit.match_len,
                                                    sampled: false,
                                                    agreements: merged.offer_agreements,
                                                    tokens: merged.offer_tokens,
                                                });
                                            }
                                        }
                                        DecodedPayload::Fixed { proposal, host_ids } => {
                                            if let Some(dflash_ids) = host_ids.as_deref() {
                                                let merged = merge_dflash_with_sam(
                                                    dflash_ids,
                                                    None,
                                                    lane.record.kept,
                                                    &sam_hit.tokens,
                                                    sam_hit.match_len,
                                                    cap,
                                                    &lane.lookup_acceptance,
                                                );
                                                if merged.substituted {
                                                    original_dflash_ids = Some(dflash_ids.to_vec());
                                                    proposal.draft_ids = merged
                                                        .ids
                                                        .iter()
                                                        .map(|&t| t as i32)
                                                        .collect();
                                                    proposal.device_draft_ids = None;
                                                    proposal.device_draft_sparse = None;
                                                    effective_cap = merged.ids.len().min(cap);
                                                }
                                                kept_override = merged.kept_override;
                                                if !merged.offer_tokens.is_empty() {
                                                    pending_lookup_offer = Some(LastLookupOffer {
                                                        position: pos,
                                                        anchor,
                                                        match_len: sam_hit.match_len,
                                                        sampled: false,
                                                        agreements: merged.offer_agreements,
                                                        tokens: merged.offer_tokens,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                                decoded_ok.push(DecodedLane {
                                    idx,
                                    seq,
                                    pos,
                                    #[cfg(any(test, feature = "test-hooks"))]
                                    cap,
                                    effective_cap,
                                    rule,
                                    greedy,
                                    anchor,
                                    kept_override,
                                    original_dflash_ids,
                                    pending_lookup_offer,
                                    lane,
                                    payload,
                                });
                            }
                            Err(error) => {
                                if let Err(rb_err) = lane.restore_rollback() {
                                    tracing::warn!(
                                        "Qwen4Exp draft: rollback restore failed for seq {seq}: {rb_err}; clearing lane"
                                    );
                                    lane.active_turn = false;
                                }
                                if let Some(slot) = self.draft.as_mut() {
                                    slot.lanes.insert(seq, lane);
                                }
                                results[idx] = Some(Err(Error::from_reason(format!(
                                    "qwen4_exp DFlash2 draft: the proposal failed, so the turn fails: {}",
                                    error.reason
                                ))));
                            }
                        }
                    }

                    let chosen_rows: Vec<usize> = {
                        let max_ctx_len = decoded_ok.iter().map(|item| item.pos).max().unwrap_or(0);
                        let calibrated_confs: Vec<Option<Vec<f32>>> = decoded_ok
                            .iter()
                            .map(|item| {
                                if !item.greedy {
                                    return None;
                                }
                                let raw_conf = match &item.payload {
                                    DecodedPayload::Adaptive { confidence, .. } => {
                                        confidence.as_deref()?
                                    }
                                    DecodedPayload::Fixed { .. } => return None,
                                };
                                let slot = self.draft.as_ref()?;
                                let acc = slot.verify_budget.acceptance(false);
                                Some(
                                    raw_conf
                                        .iter()
                                        .enumerate()
                                        .map(|(pos, &q)| acc.estimate(q, pos))
                                        .collect(),
                                )
                            })
                            .collect();
                        let specs: Vec<WaveLaneSpec<'_>> = decoded_ok
                            .iter()
                            .zip(calibrated_confs.iter())
                            .map(|(item, cal_conf)| WaveLaneSpec {
                                kept: item.kept_override,
                                confidence: cal_conf.as_deref().or(match &item.payload {
                                    DecodedPayload::Adaptive { confidence, .. } => {
                                        confidence.as_deref()
                                    }
                                    DecodedPayload::Fixed { .. } => None,
                                }),
                                cap: item.effective_cap,
                                adaptive: item.rule,
                            })
                            .collect();
                        // Observe speculative-vs-AR throughput ratio into
                        // `SpeculativeHysteresis` (only for adaptive waves).
                        if decoded_ok.iter().any(|item| item.rule)
                            && let Some(slot) = self.draft.as_mut()
                        {
                            let chain_chances: Vec<Vec<f32>> =
                                specs.iter().map(chain_survival_chances).collect();
                            let chance_refs: Vec<&[f32]> =
                                chain_chances.iter().map(Vec::as_slice).collect();
                            let alloc = slot.cost_model.choose_joint_tree_allocation(
                                &chance_refs,
                                super::lanes::verify_lane_max_total_rows(),
                                max_ctx_len,
                                false,
                            );
                            let ratio = if alloc.ar_rate > 0.0 {
                                alloc.spec_rate / alloc.ar_rate
                            } else {
                                1.0
                            };
                            slot.hysteresis
                                .observe_ratio(decoded_ok.len(), max_ctx_len, ratio);
                        }
                        // `propose_with_batched` has already executed, so treat
                        // proposal time as sunk (`propose_ms = 0.0`) when
                        // comparing `rows > 1` against `[1; n]`.
                        let mut rows = self
                            .draft
                            .as_ref()
                            .map(|slot| {
                                slot.cost_model
                                    .select_wave_rows_sunk_for_ctx(&specs, max_ctx_len)
                            })
                            .unwrap_or_else(|| vec![1; specs.len()]);
                        let wave_lanes = decoded_ok.len();
                        let any_adaptive_ok = decoded_ok.iter().any(|item| item.rule);
                        if sam_used_rows > 0 {
                            let remaining_budget = super::lanes::verify_lane_max_total_rows()
                                .saturating_sub(sam_used_rows);
                            let adaptive_flags: Vec<bool> =
                                decoded_ok.iter().map(|item| item.rule).collect();
                            WaveCostModel::trim_adaptive_wave_rows(
                                &mut rows,
                                &adaptive_flags,
                                remaining_budget,
                            );
                        }
                        if wave_lanes >= 2 && any_adaptive_ok {
                            let chosen_total: usize = rows.iter().sum();
                            let min_total_rows: usize = decoded_ok
                                .iter()
                                .zip(rows.iter())
                                .map(|(item, &r)| if item.rule { 1 } else { r })
                                .sum();
                            if let Some(slot) = self.draft.as_mut()
                                && let Some(probe_cap) =
                                    slot.cost_model.wave_explore_cap_for_ctx_with_floor(
                                        wave_lanes,
                                        chosen_total,
                                        min_total_rows,
                                        max_ctx_len,
                                    )
                            {
                                let adaptive_flags: Vec<bool> =
                                    decoded_ok.iter().map(|item| item.rule).collect();
                                WaveCostModel::trim_adaptive_wave_rows(
                                    &mut rows,
                                    &adaptive_flags,
                                    probe_cap,
                                );
                            }
                        }
                        rows
                    };

                    for (mut item, rows) in decoded_ok.into_iter().zip(chosen_rows) {
                        let (proposal, draft_len) = match item.payload {
                            DecodedPayload::Adaptive {
                                ids,
                                sparse,
                                device_sparse,
                                confidence,
                            } => {
                                #[cfg(any(test, feature = "test-hooks"))]
                                if let Some(slot) = self.draft.as_mut() {
                                    slot.chosen.push((
                                        item.seq,
                                        confidence.clone(),
                                        item.kept_override,
                                        item.cap + 1,
                                        rows,
                                    ));
                                }
                                if item.greedy {
                                    let record_ids =
                                        item.original_dflash_ids.as_deref().unwrap_or(&ids);
                                    item.lane.record.offer(item.pos, item.anchor, record_ids);
                                }
                                let raw_q_max = confidence.clone();
                                let block = Proposed {
                                    ids,
                                    sparse,
                                    device_sparse,
                                    confidence,
                                };
                                let prop = block.proposal(rows - 1);
                                let len = prop.draft_len().unwrap_or(0);
                                if !item.greedy {
                                    item.lane.record.offer_count(item.pos, item.anchor, len);
                                }
                                item.lane.last_q_max = if item.greedy
                                    && item.pending_lookup_offer.is_none()
                                    && len > 0
                                    && let Some(mut q) = raw_q_max
                                {
                                    q.truncate(len);
                                    Some(LastQMaxOffer {
                                        position: item.pos,
                                        anchor: item.anchor,
                                        sampled: false,
                                        q_max: q,
                                    })
                                } else {
                                    None
                                };
                                (prop, len)
                            }
                            DecodedPayload::Fixed {
                                mut proposal,
                                host_ids,
                            } => {
                                let target_len = rows.saturating_sub(1);
                                if target_len == 0 {
                                    proposal = empty_proposal();
                                } else {
                                    proposal.truncate(target_len);
                                }
                                let len = proposal.draft_len().unwrap_or(0);
                                if item.greedy
                                    && let Some(ids) =
                                        item.original_dflash_ids.as_deref().or(host_ids.as_deref())
                                {
                                    item.lane.record.offer(item.pos, item.anchor, ids);
                                } else {
                                    item.lane.record.offer_count(item.pos, item.anchor, len);
                                }
                                (proposal, len)
                            }
                        };
                        item.lane.last_lookup_offer =
                            item.pending_lookup_offer.and_then(|mut offer| {
                                offer.tokens.truncate(draft_len);
                                offer.agreements.truncate(draft_len);
                                (!offer.tokens.is_empty()).then_some(offer)
                            });
                        if draft_len == 0 {
                            self.decoder
                                .weights
                                .live
                                .draft_one_row_cycles
                                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                        }
                        #[cfg(any(test, feature = "test-hooks"))]
                        if let Some(slot) = self.draft.as_mut() {
                            slot.offered.push((item.seq, item.pos, draft_len));
                        }
                        item.lane.pre_propose_rollback = None;
                        if let Some(slot) = self.draft.as_mut() {
                            slot.lanes.insert(item.seq, item.lane);
                        }
                        results[item.idx] = Some(Ok(proposal));
                    }
                }
            }
        }

        results
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Ok(empty_proposal())))
            .collect()
    }

    /// The draft's model and context, for tests that read them.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn draft_parts(&self) -> Option<(&DFlash2Model, &DFlash2ContextCache)> {
        let slot = self.draft.as_ref()?;
        let seq = self.active_seq.or(slot.last_seq);
        let ctx = seq
            .and_then(|s| slot.lanes.get(&s))
            .map(|lane| &lane.context)
            .unwrap_or(&slot.solo_context);
        Some((slot.model.as_ref(), ctx))
    }

    /// Per-sequence draft context, for multi-lane tests.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn draft_lane_context(&self, seq: SeqId) -> Option<&DFlash2ContextCache> {
        self.draft
            .as_ref()?
            .lanes
            .get(&seq)
            .map(|lane| &lane.context)
    }

    /// Mutable per-sequence draft context, for multi-lane fault-injection tests.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn draft_lane_context_mut(&mut self, seq: SeqId) -> Option<&mut DFlash2ContextCache> {
        self.draft
            .as_mut()?
            .lanes
            .get_mut(&seq)
            .map(|lane| &mut lane.context)
    }

    /// Number of queued `pending_taps` entries on a draft lane, for multi-lane tests.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn draft_lane_pending_taps_len(&self, seq: SeqId) -> Option<usize> {
        self.draft
            .as_ref()?
            .lanes
            .get(&seq)
            .map(|lane| lane.pending_taps.len())
    }

    /// The attached draft's slot, for tests that set or read its records.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn draft_slot(&mut self) -> Option<&mut DraftSlot> {
        self.draft.as_mut()
    }

    fn flat_dflash2_fail_closed(&mut self, error: Error) -> Error {
        self.decoder.draft_taps_off();
        self.decoder.reset();
        self.clear_saved_history();
        if let Some(slot) = self.draft.as_mut() {
            slot.multi_lane_tree_decode_ahead = None;
            slot.lanes.clear();
            slot.staged_adopted_archives.clear();
            slot.open_draft_turns.clear();
            slot.pending_candidate_speculative
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            slot.last_seq = None;
            slot.solo_context.reset();
            slot.solo_lookup_index = LookupIndex::new();
            slot.solo_lookup_cache_salt = 0;
            slot.solo_seq = None;
            slot.exclusive_decode_checkpoint = None;
            slot.cost_model.clear_pending_verify();
            slot.hysteresis.reset();
            slot.hysteresis_ar_passthrough = false;
            slot.pending_multi_lane_tree_metal = None;
        }
        error
    }

    /// Off-Metal (Windows CUDA) flat-KV DFlash2 speculative turn: tapped
    /// prefill into the preallocated flat BF16 KV cache + eager verify/rollback
    /// via `DraftStepper` and `run_flat_dspark_turn`.
    pub(in super::super) fn flat_dflash2_turn(
        &mut self,
        args: &mut crate::engine::backend::WholeTurnArgs<'_>,
    ) -> Result<crate::engine::backend::TurnOutput> {
        crate::engine::dspark_turn::run_flat_dspark_turn(self, args)
    }
}

impl crate::engine::dspark_turn::FlatDsparkBackend for super::super::Inner {
    fn prepare_flat_dspark_turn(
        &mut self,
        tokens: &[u32],
        params: &ChatParams,
        _is_delta: bool,
    ) -> Result<crate::engine::dspark_turn::FlatDsparkPrefix> {
        if tokens.is_empty() {
            return Err(Error::from_reason(
                "qwen4_exp flat DFlash2 turn requires at least one prompt token",
            ));
        }
        if tokens.len() > self.decoder.context_window {
            return Err(Error::from_reason(format!(
                "qwen4_exp prompt exceeds the {}-token window of the memory plan",
                self.decoder.context_window
            )));
        }
        let draft_model = self
            .draft
            .as_ref()
            .ok_or_else(|| {
                Error::from_reason("qwen4_exp flat DFlash2 turn requires an attached draft")
            })?
            .model
            .clone();

        let saved = self.saved_history_slice();
        let cached_len = saved.len();
        let solo_aligned = self.draft.as_ref().is_some_and(|slot| {
            usize::try_from(slot.solo_context.logical_len()).ok() == Some(cached_len)
                && slot.solo_context.token_history() == saved
        });
        let can_reuse = params.reuse_cache
            && cached_len > 0
            && tokens.len() > cached_len
            && !self.decoder.has_media_rope()
            && self.decoder.history == saved
            && tokens.starts_with(saved)
            && solo_aligned;

        let (prefill_tokens, cached_prefix_len) = if can_reuse {
            if let Some(slot) = self.draft.as_mut() {
                slot.solo_context.clear_pre_propose_handles();
                if slot.solo_lookup_cache_salt != params.cache_salt {
                    slot.solo_lookup_index = LookupIndex::new();
                    slot.solo_lookup_cache_salt = params.cache_salt;
                }
                slot.solo_seq = self.active_seq;
                slot.lanes.clear();
                slot.open_draft_turns.clear();
                slot.pending_candidate_speculative
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                slot.last_seq = self.active_seq;
            }
            (tokens[cached_len..].to_vec(), cached_len)
        } else {
            // Start cold so flat target state and DFlash2 context stay aligned.
            self.decoder.reset();
            self.clear_saved_history();
            if let Some(slot) = self.draft.as_mut() {
                slot.solo_context.reset();
                slot.solo_lookup_index = LookupIndex::new();
                slot.solo_lookup_cache_salt = params.cache_salt;
                slot.solo_seq = self.active_seq;
                slot.lanes.clear();
                slot.open_draft_turns.clear();
                slot.pending_candidate_speculative
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                slot.last_seq = self.active_seq;
            }
            (tokens.to_vec(), 0)
        };
        if let Err(error) = self.decoder.draft_taps_on(&draft_model) {
            return Err(self.flat_dflash2_fail_closed(error));
        }
        let block_size = (DRAFT_VERIFY_ROWS - 1).min(draft_model.config.block_size.max(1));
        Ok(crate::engine::dspark_turn::FlatDsparkPrefix {
            prefill_tokens,
            cached_prefix_len,
            prior_cached_len: cached_prefix_len,
            block_size,
        })
    }

    fn flat_prefill_with_draft_state(
        &mut self,
        prefix: &crate::engine::dspark_turn::FlatDsparkPrefix,
        stream: crate::stream::Stream,
    ) -> Result<MxArray> {
        let draft_model = self
            .draft
            .as_ref()
            .ok_or_else(|| {
                Error::from_reason("qwen4_exp flat DFlash2 turn requires an attached draft")
            })?
            .model
            .clone();
        let total_len = self
            .decoder
            .history
            .len()
            .saturating_add(prefix.prefill_tokens.len());
        let skip_before = total_len.saturating_sub(ring_rows(&draft_model));
        self.decoder
            .set_hidden_taps_skip_before_row(Some(skip_before));
        let prefill_res = {
            let _context = crate::stream::StreamContext::new(stream);
            self.decoder
                .prefill_prompt(&prefix.prefill_tokens)
                .and_then(|logits| logits.squeeze(Some(&[1])))
        };
        self.decoder.set_hidden_taps_skip_before_row(None);
        let last_logits = prefill_res?;
        if let Some(slot) = self.draft.as_mut() {
            self.decoder
                .draft_follow(&draft_model, &mut slot.solo_context)?;
        }
        Ok(last_logits)
    }

    fn eval_after_flat_prefill(&self) -> Result<()> {
        Ok(())
    }

    fn fail_closed_flat_dspark(&mut self, error: Error) -> Error {
        self.flat_dflash2_fail_closed(error)
    }

    fn finish_flat_dspark_turn(
        &mut self,
        _tokens: &[u32],
        _generated_tokens: &[u32],
        _finish_reason: &str,
        _last_in_cache: bool,
        _is_delta: bool,
        reuse_cache: bool,
        _stream: crate::stream::Stream,
    ) -> Result<()> {
        self.decoder.draft_taps_off();
        if reuse_cache {
            self.sync_saved_history_from_decoder();
        } else {
            self.decoder.reset();
            self.clear_saved_history();
            if let Some(slot) = self.draft.as_mut() {
                slot.solo_context.reset();
                slot.solo_lookup_index = LookupIndex::new();
                slot.solo_seq = None;
                slot.lanes.clear();
                slot.open_draft_turns.clear();
                slot.pending_candidate_speculative
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                slot.last_seq = None;
            }
        }
        Ok(())
    }
}

impl crate::engine::backend::DsparkBackend for super::super::Inner {
    type DsparkDecode<'a>
        = DraftStepper<'a>
    where
        Self: 'a;

    fn begin_dspark_decode(&mut self, block_size: usize) -> Result<Self::DsparkDecode<'_>> {
        let rows = (block_size + 1).clamp(2, DRAFT_VERIFY_ROWS);
        self.draft_stepper(rows)?.ok_or_else(|| {
            Error::from_reason("qwen4_exp flat DFlash2 turn requires an attached draft")
        })
    }
}

#[cfg(test)]
mod sam_batch_tests {
    use super::*;

    /// Build `(history, anchor)` whose trailing `match_len` tokens (`history` + `anchor`)
    /// repeat an earlier span in `history` followed by `continuation` tokens.
    fn make_matching_history(match_len: usize, continuation: &[u32]) -> (Vec<u32>, u32) {
        let pattern: Vec<u32> = (100u32..(100 + match_len as u32)).collect();
        let mut full = Vec::new();
        // Prefix + pattern + continuation + separator + pattern (ending at `anchor`).
        full.extend_from_slice(&[1, 2, 3, 4, 5]);
        full.extend_from_slice(&pattern);
        full.extend_from_slice(continuation);
        full.extend_from_slice(&[900, 901, 902, 903]);
        full.extend_from_slice(&pattern);
        let anchor = full.pop().expect("non-empty pattern");
        (full, anchor)
    }

    #[test]
    fn greedy_sam_thresholds_direct_agree_and_reject_short() {
        let vocab = 10_000;
        let cont = [501u32, 502, 503, 504, 505, 506, 507];

        // 1. match_len = 12, avail >= 2 -> direct_override = true (all-SAM skip eligible).
        let (hist12, anchor12) = make_matching_history(12, &cont);
        let mut idx12 = LookupIndex::new();
        idx12.sync_history_with_anchor(&hist12, anchor12);
        let hit12 = query_sam_batch_hit(&idx12, 7, true, vocab).expect("match_len=12 greedy hit");
        assert!(hit12.direct_override);
        assert!(hit12.greedy_agree_candidate);
        assert_eq!(hit12.match_len, 12);
        assert_eq!(hit12.tokens, cont);
        assert_eq!(
            sam_should_override_after_dflash(&hit12, true, Some(999)),
            Some(LookupAgreement::Unknown)
        );
        assert_eq!(
            sam_should_override_after_dflash(&hit12, true, Some(501)),
            Some(LookupAgreement::Top)
        );
        let prop12 = build_sam_proposal(&hit12.tokens, 7, true, vocab).unwrap();
        assert!(prop12.device_draft_ids.is_none());
        assert!(prop12.device_draft_sparse.is_none());
        assert!(prop12.draft_sparse_dists.is_empty());
        assert_eq!(prop12.draft_ids, vec![501, 502, 503, 504, 505, 506, 507]);

        // 2. match_len = 8 (in 6..12) -> NOT direct_override, overrides ONLY when sam[0] == dflash[0].
        let (hist8, anchor8) = make_matching_history(8, &cont);
        let mut idx8 = LookupIndex::new();
        idx8.sync_history_with_anchor(&hist8, anchor8);
        let hit8 =
            query_sam_batch_hit(&idx8, 7, true, vocab).expect("match_len=8 greedy candidate");
        assert!(!hit8.direct_override);
        assert!(hit8.greedy_agree_candidate);
        assert_eq!(sam_should_override_after_dflash(&hit8, true, None), None);
        assert_eq!(
            sam_should_override_after_dflash(&hit8, true, Some(999)),
            None
        );
        assert_eq!(
            sam_should_override_after_dflash(&hit8, true, Some(501)),
            Some(LookupAgreement::Top)
        );

        // 3. match_len = 5 (< 6) -> no hit.
        let (hist5, anchor5) = make_matching_history(5, &cont);
        let mut idx5 = LookupIndex::new();
        idx5.sync_history_with_anchor(&hist5, anchor5);
        assert!(query_sam_batch_hit(&idx5, 7, true, vocab).is_none());

        // 4. Only 1 token available after match (< 2) -> no hit.
        let mut idx_short = LookupIndex::new();
        let pattern: Vec<u32> = (100..112).collect();
        let mut h = Vec::new();
        h.extend_from_slice(&pattern);
        h.push(777); // only 1 token after match before repeating pattern!
        let mut h2 = h.clone();
        h2.extend_from_slice(&pattern);
        let anchor_short = h2.pop().unwrap();
        idx_short.sync_history_with_anchor(&h2, anchor_short);
        // Note: `available_after_match` includes the repeated pattern tokens following `777`
        // unless the match occurs at the end, so explicitly test cap=1 (< 2) refusal too:
        assert!(query_sam_batch_hit(&idx12, 1, true, vocab).is_none());
    }

    #[test]
    fn sampled_sam_requires_match_len_16_and_emits_exact_point_mass_sparse() {
        let vocab = 10_000;
        let cont = [601u32, 602, 603, 604, 605];

        // match_len = 15 (< 16) on sampled lane leaves DFlash2's 16-candidate distribution untouched!
        let (hist15, anchor15) = make_matching_history(15, &cont);
        let mut idx15 = LookupIndex::new();
        idx15.sync_history_with_anchor(&hist15, anchor15);
        assert!(
            query_sam_batch_hit(&idx15, 7, false, vocab).is_none(),
            "sampled lanes must leave DFlash2 untouched for match_len < 16"
        );

        // match_len = 16 on sampled lane emits exact point-mass sparse distributions.
        let (hist16, anchor16) = make_matching_history(16, &cont);
        let mut idx16 = LookupIndex::new();
        idx16.sync_history_with_anchor(&hist16, anchor16);
        let hit16 = query_sam_batch_hit(&idx16, 7, false, vocab).expect("match_len=16 sampled hit");
        assert!(hit16.direct_override);
        assert_eq!(
            sam_should_override_after_dflash(&hit16, false, None),
            Some(LookupAgreement::Unknown)
        );
        let prop = build_sam_proposal(&hit16.tokens, 5, false, vocab).unwrap();
        assert!(prop.device_draft_ids.is_none());
        assert!(prop.device_draft_sparse.is_none());
        assert_eq!(prop.draft_ids, vec![601, 602, 603, 604, 605]);
        assert_eq!(prop.draft_sparse_dists.len(), 5);
        for (&tok, dist) in prop.draft_ids.iter().zip(&prop.draft_sparse_dists) {
            let (cids, cprobs) = dist.candidates();
            assert_eq!(cids, &[tok]);
            assert_eq!(cprobs, &[1.0f64]);
        }
    }

    #[test]
    fn sam_kept_rates_boost_wave_cost_model_to_full_cap_rows_despite_depressed_dflash_record() {
        let model = WaveCostModel::with_moe_cuda(256, 8);
        let acceptance = LookupAcceptance::new();

        // Depressed DFlash2 acceptance record would normally drop lane 0 to 1 row.
        let dead_dflash = [0.15, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05];
        let sam_rates = sam_kept_rates(&acceptance, false, 16, LookupAgreement::Top, 7);

        let depressed_wave = vec![
            WaveLaneSpec {
                kept: dead_dflash,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: dead_dflash,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
        ];
        assert_eq!(model.select_wave_rows_sunk(&depressed_wave), vec![1, 1]);

        // Feeding SAM's empirical survival probabilities into WaveCostModel gives
        // the SAM lane full `cap + 1 = 8` rows instead of getting truncated!
        let sam_wave = vec![
            WaveLaneSpec {
                kept: sam_rates,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
            WaveLaneSpec {
                kept: dead_dflash,
                confidence: None,
                cap: 7,
                adaptive: true,
            },
        ];
        let chosen = model.select_wave_rows_sunk(&sam_wave);
        assert_eq!(
            chosen[0], 8,
            "SAM lane must receive full cap+1=8 rows via sam_kept_rates, got {chosen:?}"
        );
    }

    fn test_draft_config() -> crate::models::qwen3_5::dflash2::DFlash2Config {
        crate::models::qwen3_5::dflash2::DFlash2Config::from_test_json(
            r#"{
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 256,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 128,
                "sliding_window": 32,
                "layer_types": ["sliding_attention"],
                "dflash_config": {
                    "block_size": 16,
                    "conv_group_size": 64,
                    "conv_kernel_size": 2,
                    "mask_token_id": 0,
                    "selector_rank": 16,
                    "selector_top_k": 16,
                    "target_layer_ids": [0]
                }
            }"#,
        )
        .expect("valid test DFlash2Config")
    }

    #[test]
    fn persistent_sam_warm_retention_and_cross_seq_adoption() {
        let cfg = test_draft_config();
        let mut lanes: std::collections::HashMap<SeqId, DraftLane> =
            std::collections::HashMap::new();

        // Turn 1 on seq 1 builds a warm SAM over a 2,000-token history.
        let mut history: Vec<u32> = (0..2_000u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 20) & 0x3FF)
            .collect();
        let motif = [700_001u32, 700_002, 700_003, 700_004, 700_005, 700_006];
        history[500..506].copy_from_slice(&motif);

        let mut lane1 = DraftLane::new_for_config(&cfg);
        lane1.active_turn = true;
        lane1.last_used_gen = 1;
        lane1.lookup_index.sync_history(&history);
        let warm_ptr = lane1.lookup_index.tokens().as_ptr();
        assert_eq!(lane1.lookup_index.total_len(), 2_000);
        assert!(lane1.lookup_index.heap_bytes() > 0);

        // Turn 1 ends: `active_turn = false`, warm SAM retained (no reset!).
        lane1.active_turn = false;
        lane1.last_used_gen = 2;
        lanes.insert(1, lane1);
        trim_idle_lookup_indices_in_lanes(&mut lanes);
        assert_eq!(lanes[&1].lookup_index.total_len(), 2_000);
        assert_eq!(lanes[&1].lookup_index.tokens().as_ptr(), warm_ptr);

        // Turn 2 continues the conversation on a NEW `SeqId` (seq 2) with 32 new tokens
        // ending in the earlier motif prefix.
        let mut turn2_history = history.clone();
        turn2_history.extend(9_000u32..9_029u32);
        turn2_history.extend_from_slice(&motif[..3]);

        // Also insert an ACTIVE peer (seq 99) with a matching prefix to verify active
        // peers are never stolen.
        let mut active_peer = DraftLane::new_for_config(&cfg);
        active_peer.active_turn = true;
        active_peer.last_used_gen = 10;
        active_peer.lookup_index.sync_history(&turn2_history);
        let active_peer_ptr = active_peer.lookup_index.tokens().as_ptr();
        lanes.insert(99, active_peer);

        // Also insert a shorter inactive matching peer (seq 3, 1000 tokens) to verify
        // the longest matching inactive peer (seq 1, 2000 tokens) wins.
        let mut short_peer = DraftLane::new_for_config(&cfg);
        short_peer.active_turn = false;
        short_peer.last_used_gen = 9;
        short_peer.lookup_index.sync_history(&history[..1_000]);
        lanes.insert(3, short_peer);

        let mut lane2 = DraftLane::new_for_config(&cfg);
        lane2.active_turn = true;
        lane2.last_used_gen = 11;
        lanes.insert(2, lane2);

        // Adopt moves seq 1's warm SAM into seq 2 with zero clones / zero extra RAM.
        adopt_matching_idle_lookup_in_lanes(&mut lanes, 2, &turn2_history, 0);
        assert_eq!(
            lanes[&2].lookup_index.tokens().as_ptr(),
            warm_ptr,
            "seq 2 must adopt seq 1's exact backing buffer via std::mem::take"
        );
        assert_eq!(lanes[&2].lookup_index.total_len(), 2_000);
        assert_eq!(
            lanes[&1].lookup_index.heap_bytes(),
            0,
            "donor seq 1 must hold 0 heap bytes after adoption"
        );
        assert_eq!(
            lanes[&99].lookup_index.tokens().as_ptr(),
            active_peer_ptr,
            "active peer must never have its SAM stolen"
        );
        assert_eq!(lanes[&3].lookup_index.total_len(), 1_000);

        // Incremental sync appends only the 32 new tokens and finds the motif from Turn 1.
        lanes
            .get_mut(&2)
            .unwrap()
            .lookup_index
            .sync_history(&turn2_history);
        assert_eq!(lanes[&2].lookup_index.total_len(), turn2_history.len());
        assert_eq!(lanes[&2].lookup_index.match_info().match_len, 3);
        assert_eq!(
            lanes[&2].lookup_index.proposals(3),
            vec![700_004, 700_005, 700_006]
        );
    }

    #[test]
    fn persistent_sam_max_warm_idle_cap_evicts_oldest_inactive_to_zero_bytes() {
        let cfg = test_draft_config();
        let mut lanes: std::collections::HashMap<SeqId, DraftLane> =
            std::collections::HashMap::new();
        let hist: Vec<u32> = (100u32..500u32).collect();

        // 4 inactive warm lanes (gen 1..=4) + 1 active lane (gen 0).
        for (seq, use_gen) in [(10u32, 1u64), (20, 2), (30, 3), (40, 4)] {
            let mut lane = DraftLane::new_for_config(&cfg);
            lane.active_turn = false;
            lane.last_used_gen = use_gen;
            lane.lookup_index.sync_history(&hist);
            assert!(lane.lookup_index.heap_bytes() > 0);
            lanes.insert(seq, lane);
        }
        let mut active_lane = DraftLane::new_for_config(&cfg);
        active_lane.active_turn = true;
        active_lane.last_used_gen = 0;
        active_lane.lookup_index.sync_history(&hist);
        lanes.insert(50, active_lane);

        trim_idle_lookup_indices_in_lanes(&mut lanes);

        assert_eq!(MAX_WARM_IDLE_SAMS, 2);
        // Oldest 2 inactive lanes (seq 10, 20) are dropped to 0 heap bytes.
        assert_eq!(lanes[&10].lookup_index.heap_bytes(), 0);
        assert!(lanes[&10].lookup_index.is_empty());
        assert_eq!(lanes[&20].lookup_index.heap_bytes(), 0);
        assert!(lanes[&20].lookup_index.is_empty());
        // Newest 2 inactive lanes (seq 30, 40) remain warm.
        assert!(lanes[&30].lookup_index.heap_bytes() > 0);
        assert_eq!(lanes[&30].lookup_index.total_len(), hist.len());
        assert!(lanes[&40].lookup_index.heap_bytes() > 0);
        assert_eq!(lanes[&40].lookup_index.total_len(), hist.len());
        // Active lane (seq 50) is never trimmed regardless of its generation.
        assert!(lanes[&50].lookup_index.heap_bytes() > 0);
        assert_eq!(lanes[&50].lookup_index.total_len(), hist.len());
    }

    #[test]
    fn persistent_sam_cache_salt_isolates_cross_tenant_adoption_and_same_seq_reuse() {
        let cfg = test_draft_config();
        let mut lanes: std::collections::HashMap<SeqId, DraftLane> =
            std::collections::HashMap::new();
        let history: Vec<u32> = (100u32..500u32).collect();
        let mut extended = history.clone();
        extended.extend_from_slice(&[901, 902, 903]);

        // Idle donor seq 1 belongs to tenant salt A (0xAAAA).
        let mut donor_a = DraftLane::new_for_config(&cfg);
        donor_a.active_turn = false;
        donor_a.last_used_gen = 1;
        donor_a.lookup_cache_salt = 0xAAAA;
        donor_a.lookup_index.sync_history(&history);
        let donor_a_ptr = donor_a.lookup_index.tokens().as_ptr();
        lanes.insert(1, donor_a);

        // New seq 2 belongs to tenant salt B (0xBBBB): MUST NOT adopt donor_a.
        let mut lane_b = DraftLane::new_for_config(&cfg);
        lane_b.active_turn = true;
        lane_b.last_used_gen = 2;
        lane_b.lookup_cache_salt = 0xBBBB;
        lanes.insert(2, lane_b);
        adopt_matching_idle_lookup_in_lanes(&mut lanes, 2, &extended, 0xBBBB);
        assert!(
            lanes[&2].lookup_index.is_empty(),
            "cross-salt tenant MUST NOT adopt idle SAM from a different cache_salt"
        );
        assert_eq!(lanes[&2].lookup_cache_salt, 0xBBBB);
        assert_eq!(
            lanes[&1].lookup_index.tokens().as_ptr(),
            donor_a_ptr,
            "donor_a SAM must remain intact after rejected cross-salt adoption"
        );

        // Reusing the SAME SeqId (seq 1) under a different salt (0xCCCC) MUST reset
        // seq 1's warm SAM even when history matches its old prefix (or is empty).
        adopt_matching_idle_lookup_in_lanes(&mut lanes, 1, &extended, 0xCCCC);
        assert!(
            lanes[&1].lookup_index.is_empty(),
            "same SeqId changing cache_salt MUST reset its warm SAM"
        );
        assert_eq!(lanes[&1].lookup_cache_salt, 0xCCCC);
        assert_eq!(lanes[&1].lookup_index.heap_bytes(), 0);
    }
}
