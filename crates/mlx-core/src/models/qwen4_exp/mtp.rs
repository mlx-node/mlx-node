//! Native HC MTP with trusted target frontiers and transactional verification.
//! Only accepted target hidden rows advance the persistent draft cache;
//! rejected speculative hiddens never do. Accepted rows wait for the next
//! proposal, whose first draft pass covers them and the anchor row together.
use super::{
    Inner,
    decoder::{DecoderState, LayerCache},
};
use crate::array::{DType, MxArray};
use crate::engine::backend::DsparkProposal;
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledProposalRequest, ScheduledVerifyCommit, ScheduledVerifyRow,
};
use crate::engine::params::ChatParams;
use napi::{Error, Result};
use std::collections::{HashMap, VecDeque};

/// Maximum inputs per `MxArray::concatenate_many` node so prefill windows
/// never build a 1024..4096-input concat op in MLX.
const MAX_MTP_CONCAT_FANIN: usize = 32;

fn concatenate_bounded_axis1(parts: &[MxArray]) -> Result<MxArray> {
    if parts.len() == 1 {
        return Ok(parts[0].clone());
    }
    if parts.len() <= MAX_MTP_CONCAT_FANIN {
        return MxArray::concatenate_many(parts.iter().collect(), Some(1));
    }
    let mut current: Vec<MxArray> = parts
        .chunks(MAX_MTP_CONCAT_FANIN)
        .map(|chunk| {
            if chunk.len() == 1 {
                Ok(chunk[0].clone())
            } else {
                MxArray::concatenate_many(chunk.iter().collect(), Some(1))
            }
        })
        .collect::<Result<_>>()?;
    while current.len() > MAX_MTP_CONCAT_FANIN {
        let mut next = Vec::with_capacity(current.len().div_ceil(MAX_MTP_CONCAT_FANIN));
        for chunk in current.chunks(MAX_MTP_CONCAT_FANIN) {
            if chunk.len() == 1 {
                next.push(chunk[0].clone());
            } else {
                next.push(MxArray::concatenate_many(chunk.iter().collect(), Some(1))?);
            }
        }
        current = next;
    }
    if current.len() == 1 {
        current
            .pop()
            .ok_or_else(|| Error::from_reason("Qwen4 MTP hidden concat lost its window"))
    } else {
        MxArray::concatenate_many(current.iter().collect(), Some(1))
    }
}

/// Contiguous chunk-backed queue of trusted `(target hidden, next token)` rows
/// waiting for the next `draft_prefill_window` / `propose_mtp` pass. Keeps
/// prefill chunks as 1-2 contiguous `[1, k, 4H]` tensors instead of slicing
/// into thousands of per-row handles and re-concatenating them.
#[derive(Default)]
pub struct WaitingRows {
    hidden: VecDeque<MxArray>,
    lens: VecDeque<usize>,
    tokens: Vec<u32>,
}

impl WaitingRows {
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    fn clear(&mut self) {
        self.hidden.clear();
        self.lens.clear();
        self.tokens.clear();
    }

    pub fn push_chunk(&mut self, hidden: MxArray, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        self.hidden.push_back(hidden);
        self.lens.push_back(tokens.len());
        self.tokens.extend_from_slice(tokens);
    }

    pub fn take_prefix(&mut self, n: usize) -> Result<(MxArray, Vec<u32>)> {
        if n == 0 || n > self.tokens.len() {
            return Err(Error::from_reason(
                "Qwen4 MTP waiting-row drain exceeds buffered rows",
            ));
        }
        let mut taken = Vec::new();
        let mut remaining = n;
        while remaining > 0 {
            let Some(chunk_len) = self.lens.front().copied() else {
                return Err(Error::from_reason(
                    "Qwen4 MTP waiting-row length desynchronized",
                ));
            };
            if chunk_len <= remaining {
                self.lens.pop_front();
                if let Some(chunk) = self.hidden.pop_front() {
                    taken.push(chunk);
                }
                remaining -= chunk_len;
            } else {
                let chunk = self
                    .hidden
                    .front()
                    .ok_or_else(|| Error::from_reason("Qwen4 MTP waiting-row chunk missing"))?;
                let head = chunk.slice_axis(1, 0, remaining as i64)?;
                let tail = chunk.slice_axis(1, remaining as i64, chunk_len as i64)?;
                taken.push(head);
                if let Some(slot) = self.hidden.front_mut() {
                    *slot = tail;
                }
                if let Some(len_slot) = self.lens.front_mut() {
                    *len_slot = chunk_len - remaining;
                }
                remaining = 0;
            }
        }
        let tokens: Vec<u32> = self.tokens.drain(..n).collect();
        let window = concatenate_bounded_axis1(&taken)?;
        Ok((window, tokens))
    }

    pub fn as_window(&self) -> Result<Option<MxArray>> {
        if self.hidden.is_empty() {
            return Ok(None);
        }
        let parts: Vec<MxArray> = self.hidden.iter().cloned().collect();
        concatenate_bounded_axis1(&parts).map(Some)
    }

    fn as_window_with_tail(&self, tail: &MxArray) -> Result<MxArray> {
        if self.hidden.is_empty() {
            return Ok(tail.clone());
        }
        let mut parts = Vec::with_capacity(self.hidden.len() + 1);
        parts.extend(self.hidden.iter().cloned());
        parts.push(tail.clone());
        concatenate_bounded_axis1(&parts)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::unwrap_used)]
    fn to_row_pairs(&self) -> Vec<(MxArray, u32)> {
        let mut out = Vec::with_capacity(self.tokens.len());
        let mut tok_idx = 0usize;
        for (chunk, &len) in self.hidden.iter().zip(&self.lens) {
            if len == 1 {
                out.push((chunk.clone(), self.tokens[tok_idx]));
                tok_idx += 1;
            } else {
                for j in 0..len {
                    out.push((
                        chunk.slice_axis(1, j as i64, j as i64 + 1).unwrap(),
                        self.tokens[tok_idx],
                    ));
                    tok_idx += 1;
                }
            }
        }
        out
    }
}

#[derive(Default)]
struct Owner {
    cache: LayerCache,
    hidden: Option<MxArray>,
    /// Trusted (target hidden, next token) rows not yet in `cache`, ending at
    /// position `frontier - 2`.
    rows: WaitingRows,
    frontier: usize,
    tracking: bool,
    /// The first draft passes, cut out of `cache` once a state takes them:
    /// segment `k` holds rows `[kW, (k + 1)W)`.
    segments: Vec<super::prefix_state::Segment>,
    /// Every row of `cache` came from a draft pass of `W` rows starting at a
    /// multiple of `W`, as a cold prefill's observes write it.
    aligned: bool,
    /// The scheduler began speculation on this owner for its turn.
    speculative: bool,
    /// Bounded 1.50 MiB 6-gram copy history for greedy inline MTP drafting
    /// (lazily allocated only when an inline MTP block is active).
    copy_history: super::copy_history::CopyHistory,
    /// Number of CopyHistory continuation tokens appended beyond neural drafts
    /// on the most recent proposal (used to update the adaptive copy streak on
    /// `commit_mtp`).
    last_copy_extra: usize,
}
impl Owner {
    /// An owner before row 0 that records what it observes.
    fn fresh() -> Self {
        Self {
            tracking: true,
            aligned: true,
            ..Default::default()
        }
    }
}
enum PendingTarget {
    /// 0-draft multi-lane `lanes_step_with_taps` (`tokens.len() == 1`).
    SingleStep {
        base: Box<DecoderState>,
        after: Box<DecoderState>,
        hidden: Vec<MxArray>,
    },
    /// Zero-clone speculative verification ticket (`L = 1..=4`, `1..=4` rows/lane).
    /// Applies in-place to the lane's settled pre-wave `DecoderState` on `commit_mtp`.
    Ticket(super::decoder::VerifyLaneTicket),
}

struct Pending {
    target: PendingTarget,
    base_pos: usize,
    tokens: Vec<u32>,
    taps: Option<super::decoder::TappedRows>,
    logits: MxArray,
    /// True when the CUDA deferred verify wave mutated this lane's GDN state
    /// in-place (`S_pre -> S_settled`) and cleared its prior replay tape.
    cuda_gdn_in_place_mutated: bool,
    /// Populated by the scheduler if GPU readback / completion of this wave
    /// failed before `commit_mtp` runs so mutated lanes are quarantined even
    /// if CUDA's sticky error was cleared by the failed readback.
    verify_failed_reason: Option<String>,
}
#[derive(Default)]
pub struct State {
    owners: HashMap<u32, Owner>,
    pending: HashMap<u32, Pending>,
    pub budget: crate::engine::verification_budget::ScheduledVerificationBudget,
}
impl State {
    pub fn release(&mut self, seq: u32) {
        self.owners.remove(&seq);
        self.pending.remove(&seq);
        self.budget.clear();
    }
    /// Drops `seq`'s owner: its draft cache holds a history the sequence no
    /// longer has.
    pub fn forget(&mut self, seq: u32) {
        self.owners.remove(&seq);
        self.pending.remove(&seq);
    }
    /// (rows in the draft cache, trusted rows waiting for the next pass).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn draft_rows(&self, seq: u32) -> Option<(usize, usize)> {
        self.owners
            .get(&seq)
            .map(|owner| (owner.cache.history_shape().0, owner.rows.len()))
    }
    /// (draft cache arrays, waiting (hidden, token) rows, frontier) of an
    /// owner: what a prefill's observes leave behind.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn draft_state(&self, seq: u32) -> Option<(Vec<MxArray>, Vec<(MxArray, u32)>, usize)> {
        self.owners.get(&seq).map(|owner| {
            (
                owner.cache.arrays().cloned().collect(),
                owner.rows.to_row_pairs(),
                owner.frontier,
            )
        })
    }
    /// (cached draft K/V, V and indexer key rows, waiting hidden rows and
    /// their tokens, seed, frontier) of an owner, bit for bit.
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::unwrap_used)]
    pub fn draft_bits(&self, seq: u32) -> Option<DraftBits> {
        let owner = self.owners.get(&seq)?;
        let bits = |a: &MxArray| {
            a.astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec()
        };
        let rows = owner.cache.draft_row_count();
        let mut cached = Vec::new();
        if let Some((rows, keys, values)) = owner.cache.draft_kv() {
            for buffer in [keys, values] {
                cached.extend(bits(&buffer.slice_axis(2, 0, rows as i64).unwrap()));
            }
        }
        cached.extend(
            owner
                .cache
                .draft_index()
                .as_ref()
                .map(bits)
                .unwrap_or_default(),
        );
        Some(DraftBits {
            rows,
            cached,
            waiting: owner.rows.hidden.iter().flat_map(bits).collect(),
            tokens: owner.rows.tokens.clone(),
            seed: owner.hidden.as_ref().map(bits),
            frontier: owner.frontier,
        })
    }
    /// The owner of `seq` no longer holds the rows a cold prefill's draft
    /// passes write.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn misalign(&mut self, seq: u32) {
        if let Some(owner) = self.owners.get_mut(&seq) {
            owner.aligned = false;
        }
    }
    /// Whether the scheduler began speculation on `seq`'s owner.
    pub(super) fn speculative(&self, seq: u32) -> bool {
        self.owners.get(&seq).is_some_and(|owner| owner.speculative)
    }
    /// Whether any sequence currently holds an uncommitted verifier transaction.
    pub(super) fn has_any_pending(&self) -> bool {
        !self.pending.is_empty()
    }
    /// Whether `seq` currently holds an uncommitted verifier transaction.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn has_pending(&self, seq: u32) -> bool {
        self.pending.contains_key(&seq)
    }
    pub fn owner_frontier(&self, seq: u32) -> Option<usize> {
        self.owners.get(&seq).map(|owner| owner.frontier)
    }
    /// True when `seq` currently has a live MTP owner record (tracking or
    /// parked for AR teardown).
    pub(super) fn has_owner(&self, seq: u32) -> bool {
        self.owners.contains_key(&seq)
    }
    /// A cold text prefill on a load with the MTP head records its draft
    /// history from row 0: an owner already there stays, any other is
    /// replaced.
    pub(super) fn start(&mut self, seq: u32) {
        if self
            .owners
            .get(&seq)
            .is_some_and(|owner| owner.frontier == 0)
        {
            return;
        }
        self.pending.remove(&seq);
        self.owners.insert(seq, Owner::fresh());
    }
    /// The draft history of a state at row `lineage.len()`: the owner a cold
    /// prefill of `lineage` leaves there, replacing any other.
    pub(super) fn restore(
        &mut self,
        seq: u32,
        draft: &super::prefix_state::DraftCell,
        lineage: &[u32],
        window: usize,
    ) -> Result<()> {
        let row = lineage.len();
        let cached = super::memory::cached_draft_rows(row as u64, window as u64) as usize;
        let cache = LayerCache::from_draft_segments(&draft.segments)?;
        let waiting = row.saturating_sub(1 + cached);
        let held = match &draft.waiting {
            Some(rows) => rows.shape_at(1)? as usize,
            None => 0,
        };
        if row == 0 || cache.draft_row_count() != cached || held != waiting {
            return Err(Error::from_reason(
                "Qwen4 stored draft history does not match its row",
            ));
        }
        let mut rows = WaitingRows::default();
        if let Some(hidden) = &draft.waiting
            && waiting > 0
        {
            rows.push_chunk(hidden.clone(), &lineage[cached + 1..cached + 1 + waiting]);
        }
        self.pending.remove(&seq);
        self.owners.insert(
            seq,
            Owner {
                cache,
                hidden: Some(draft.seed.clone()),
                rows,
                frontier: row,
                tracking: true,
                segments: draft.segments.clone(),
                aligned: true,
                speculative: false,
                copy_history: super::copy_history::CopyHistory::new(),
                last_copy_extra: 0,
            },
        );
        Ok(())
    }

    /// Populate an existing owner's bounded `CopyHistory` from a restored
    /// prefix lineage (inline MTP warm prefix hits).
    pub(super) fn seed_copy_history(&mut self, seq: u32, lineage: &[u32]) {
        if let Some(owner) = self.owners.get_mut(&seq) {
            owner.copy_history.observe(lineage);
        }
    }
    /// The draft part of a state at `row`: the owner's draft passes cut into
    /// segments (shared with the states this owner published before), and
    /// copies of its waiting rows and seed. `None` unless every row of the
    /// owner's cache came from the cold prefill's draft passes and the owner
    /// stands at `row`.
    pub(super) fn capture(
        &mut self,
        seq: u32,
        row: usize,
        window: usize,
        ratio: usize,
    ) -> Result<Option<super::prefix_state::DraftCell>> {
        let Some(owner) = self.owners.get_mut(&seq) else {
            return Ok(None);
        };
        let cached = super::memory::cached_draft_rows(row as u64, window as u64) as usize;
        if !owner.tracking
            || !owner.aligned
            || owner.frontier != row
            || window == 0
            || !window.is_multiple_of(ratio.max(1))
            || owner.cache.draft_row_count() != cached
            || owner.cache.index_pending()
            || owner.rows.len() + cached + 1 != row
        {
            return Ok(None);
        }
        let Some(seed) = &owner.hidden else {
            return Ok(None);
        };
        while owner.segments.len() * window < cached {
            let from = owner.segments.len() * window;
            let Some(segment) = owner.cache.draft_segment(from, from + window, ratio)? else {
                owner.aligned = false;
                owner.segments.clear();
                return Ok(None);
            };
            owner.segments.push(segment);
        }
        let waiting = if let Some(window) = owner.rows.as_window()? {
            Some(window.deep_copy()?)
        } else {
            None
        };
        let seed = seed.deep_copy()?;
        let mut ready = vec![&seed];
        ready.extend(waiting.iter());
        MxArray::eval_arrays(&ready)?;
        Ok(Some(super::prefix_state::DraftCell {
            segments: owner.segments.clone(),
            waiting,
            seed,
        }))
    }
    /// What an owner holds: draft K/V and indexer keys for its cached rows,
    /// the hidden rows waiting for the next first draft pass (trusted rows
    /// and the seed), the segments cut out of its cache (copies, shared with
    /// the states it published), plus its verify snapshots inside an MTP
    /// turn.
    fn owner_bytes(c: &super::config::Config, owner: &Owner) -> u64 {
        let hidden_rows = owner.rows.len() as u64 + u64::from(owner.hidden.is_some());
        let cached_rows = (owner.frontier as u64).saturating_sub(hidden_rows);
        let segments: u64 = owner
            .segments
            .iter()
            .map(|segment| {
                (segment.keys.nbytes() + segment.values.nbytes() + segment.index.nbytes()) as u64
            })
            .sum();
        super::memory::draft_owner_bytes(c, cached_rows, hidden_rows, owner.speculative)
            + segments
            + owner.copy_history.heap_bytes()
    }
    pub fn held_bytes(&self, c: &super::config::Config) -> u64 {
        self.owners
            .values()
            .map(|owner| Self::owner_bytes(c, owner))
            .sum()
    }
    pub fn owner_held_bytes(&self, c: &super::config::Config, seq: u32) -> u64 {
        self.owners
            .get(&seq)
            .map_or(0, |owner| Self::owner_bytes(c, owner))
    }
    pub fn finish(&mut self, seq: u32, frontier: Option<usize>) {
        self.pending.remove(&seq);
        if !self
            .owners
            .get(&seq)
            .is_some_and(|owner| Some(owner.frontier) == frontier)
        {
            self.owners.remove(&seq);
        } else if let Some(owner) = self.owners.get_mut(&seq) {
            // A completed MTP turn can resume this exact frontier. If the
            // scheduler instead falls back to AR, its next target observation
            // drops the head without doing further draft work.
            owner.tracking = false;
            owner.speculative = false;
        }
    }
}

/// An owner's draft history, compared bit for bit by the tests.
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Debug, PartialEq)]
pub struct DraftBits {
    pub rows: usize,
    pub cached: Vec<f32>,
    pub waiting: Vec<f32>,
    pub tokens: Vec<u32>,
    pub seed: Option<Vec<f32>>,
    pub frontier: usize,
}
impl Inner {
    /// An owner at `position` (the one a prefill's prime left there, or one
    /// a finished MTP turn left at the row's frontier) begins speculation;
    /// at row 0 a fresh one does.
    pub fn begin_mtp(&mut self, seq: u32, position: u32) -> Result<bool> {
        if let Some(owner) = self.mtp.owners.get_mut(&seq)
            && owner.frontier == position as usize
        {
            owner.tracking = true;
            owner.speculative = true;
            return Ok(true);
        }
        if position == 0 {
            self.mtp.owners.insert(
                seq,
                Owner {
                    speculative: true,
                    ..Owner::fresh()
                },
            );
            return Ok(true);
        }
        if let Some(owner) = self.mtp.owners.get_mut(&seq) {
            owner.tracking = false;
        }
        Ok(false)
    }
    /// Whether `observe_mtp` for `seq` would record the hidden rows it is
    /// given: a prefill builds its per-token views only then.
    pub(super) fn mtp_tracking(&self, seq: u32) -> bool {
        self.mtp
            .owners
            .get(&seq)
            .is_some_and(|owner| owner.tracking)
    }
    pub fn observe_mtp(&mut self, seq: u32, tokens: &[u32], hidden: &[MxArray]) -> Result<()> {
        let Some(mut owner) = self.mtp.owners.remove(&seq) else {
            return Ok(());
        };
        if !owner.tracking {
            return Ok(());
        }
        if tokens.len() != hidden.len() {
            return Err(Error::from_reason(
                "Qwen4 MTP target hidden alignment mismatch",
            ));
        }
        if tokens.is_empty() {
            self.mtp.owners.insert(seq, owner);
            return Ok(());
        }
        // Fast path for already-evaluated per-row verify hidden slices (`1..=8`
        // rows from `commit_mtp`): push directly without concatenating into a
        // lazy window or flushing an extra Metal command buffer.
        let all_available = hidden
            .iter()
            .all(|h| unsafe { mlx_sys::mlx_array_is_available(h.as_raw_ptr()) });
        if all_available && hidden.len() <= super::decoder::DRAFT_VERIFY_ROWS {
            let n = tokens.len();
            if self.decoder.weights.inline_mtp_block.is_some() {
                owner.copy_history.observe(tokens);
            }
            if let Some(previous) = owner.hidden.replace(hidden[n - 1].clone()) {
                owner.rows.push_chunk(previous, &tokens[..1]);
            }
            for j in 0..(n - 1) {
                owner
                    .rows
                    .push_chunk(hidden[j].clone(), &tokens[j + 1..j + 2]);
            }
            owner.frontier += n;
            return self.drain_mtp_owner_windows(seq, owner);
        }
        let window = if hidden.len() == 1 {
            hidden[0].clone()
        } else {
            concatenate_bounded_axis1(hidden)?
        };
        self.observe_mtp_owner(seq, owner, tokens, &window)
    }

    /// Contiguous-window variant of [`observe_mtp`]: accepts a single
    /// `[1, tokens.len(), 4H]` hidden window directly without slicing into
    /// per-row arrays and re-concatenating.
    pub fn observe_mtp_window(
        &mut self,
        seq: u32,
        tokens: &[u32],
        hidden_window: &MxArray,
    ) -> Result<()> {
        let Some(owner) = self.mtp.owners.remove(&seq) else {
            return Ok(());
        };
        if !owner.tracking {
            return Ok(());
        }
        if tokens.is_empty() {
            self.mtp.owners.insert(seq, owner);
            return Ok(());
        }
        if hidden_window.ndim()? != 3
            || hidden_window.shape_at(0)? != 1
            || hidden_window.shape_at(1)? as usize != tokens.len()
        {
            return Err(Error::from_reason(
                "Qwen4 MTP target hidden alignment mismatch",
            ));
        }
        self.observe_mtp_owner(seq, owner, tokens, hidden_window)
    }

    fn observe_mtp_owner(
        &mut self,
        seq: u32,
        mut owner: Owner,
        tokens: &[u32],
        window: &MxArray,
    ) -> Result<()> {
        // Prefill hands over a lazy hidden window: flush asynchronously on
        // Metal (no blocking GPU drain!) to break graph retention without
        // stalling prefill between chunks.
        if !unsafe { mlx_sys::mlx_array_is_available(window.as_raw_ptr()) } {
            MxArray::flush_graph_barrier_with_context(&[window], "qwen4::mtp::target_rows")?;
        }
        if self.decoder.weights.inline_mtp_block.is_some() {
            owner.copy_history.observe(tokens);
        }
        let n = tokens.len();
        if n == 1 {
            if let Some(previous) = owner.hidden.replace(window.clone()) {
                owner.rows.push_chunk(previous, tokens);
            }
            owner.frontier += 1;
        } else {
            let last = window.slice_axis(1, (n - 1) as i64, n as i64)?;
            let init = window.slice_axis(1, 0, (n - 1) as i64)?;
            if let Some(previous) = owner.hidden.replace(last) {
                owner.rows.push_chunk(previous, &tokens[..1]);
            }
            owner.rows.push_chunk(init, &tokens[1..]);
            owner.frontier += n;
        }
        self.drain_mtp_owner_windows(seq, owner)
    }

    fn drain_mtp_owner_windows(&mut self, seq: u32, mut owner: Owner) -> Result<()> {
        let width = self.decoder.prefill_chunk_size;
        let result = (|| {
            // A full window cannot also carry the next proposal's anchor row.
            while owner.rows.len() >= width {
                let position = owner.frontier - 1 - owner.rows.len();
                if !position.is_multiple_of(width) {
                    owner.aligned = false;
                    owner.segments.clear();
                }
                let (h, t) = owner.rows.take_prefix(width)?;
                self.decoder
                    .draft_prefill_window(&h, &t, position, &mut owner.cache)?;
            }
            Ok(())
        })();
        if result.is_ok() {
            self.mtp.owners.insert(seq, owner);
        }
        result
    }

    pub fn propose_mtp(
        &mut self,
        seq: u32,
        anchor: u32,
        cap: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<DsparkProposal> {
        let mut owner = self
            .mtp
            .owners
            .remove(&seq)
            .ok_or_else(|| Error::from_reason("Qwen4 MTP missing owner"))?;
        let outcome = self.propose_mtp_owner(&mut owner, anchor, cap, params, rng, confidence, 1);
        self.mtp.owners.insert(seq, owner);
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    fn propose_mtp_owner(
        &mut self,
        owner: &mut Owner,
        anchor: u32,
        cap: usize,
        params: &ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
        wave_lanes: usize,
    ) -> Result<DsparkProposal> {
        let seed = owner
            .hidden
            .clone()
            .ok_or_else(|| Error::from_reason("Qwen4 MTP missing target HC seed"))?;
        let start = owner
            .frontier
            .checked_sub(1)
            .ok_or_else(|| Error::from_reason("Qwen4 MTP empty frontier"))?;
        let had_waiting_rows = owner.rows.len() > 0;
        let mut hidden = owner.rows.as_window_with_tail(&seed)?;
        let mut tokens = Vec::with_capacity(owner.rows.len() + 1);
        tokens.extend_from_slice(&owner.rows.tokens);
        tokens.push(anchor);
        let mut position = start + 1 - tokens.len();
        let mut draft_ids = Vec::new();
        let mut draft_dists = Vec::new();
        let mut keep_probabilities = Vec::new();
        let cfg = params.sampling_config.unwrap_or_default();
        let greedy = crate::sampling::is_greedy_temperature(cfg.temperature.unwrap_or(1.0));
        let cfg = crate::engine::mtp_decode::mtp_draft_sampling_config(cfg);
        let inline_mtp = self.decoder.weights.inline_mtp_block.is_some();
        let neural_steps = if inline_mtp {
            cap.min(params.mtp_depth.max(1)).min(3)
        } else {
            cap.min(3)
        };
        owner.last_copy_extra = 0;

        // Snapshot pre-pass `owner.cache` for clean rollback on error/cancel.
        // On GPU (`store_kv_pair`), appends write strictly beyond `draft_rows`
        // and return fresh alias handles without mutating `saved_cache`'s
        // `Arc<MxHandle>`, so rollback never corrupts committed rows and normal
        // execution performs zero COW full-KV copies.
        let saved_cache = owner.cache.clone();
        let mut active_cache = std::mem::take(&mut owner.cache);
        let mut step0_committed = false;
        let pass_result = (|| -> Result<()> {
            for i in 0..neural_steps {
                self.decoder.check_cancelled()?;
                let last_step = i + 1 == neural_steps;
                let (next, id, draft, probabilities) =
                    if greedy && !confidence && self.decoder.supports_lm_head_greedy() {
                        let (next, id, draft) = self.decoder.draft_step_greedy_window(
                            &hidden,
                            &tokens,
                            position,
                            &mut active_cache,
                        )?;
                        (next, id, draft, None)
                    } else {
                        let (next, logits, draft) = self.decoder.draft_step_window(
                            &hidden,
                            &tokens,
                            position,
                            &mut active_cache,
                        )?;
                        let logits = logits.reshape(&[-1])?;
                        let id = if greedy {
                            logits.argmax(-1, None)?.astype(DType::Int32)?
                        } else {
                            let dist = crate::sampling::sampling_distribution(&logits, Some(cfg))?
                                .astype(DType::Float32)?;
                            let id = crate::sampling::sample_dense_distribution_array(&dist, rng)?;
                            draft_dists.push(dist);
                            id
                        };
                        let probabilities = if confidence {
                            Some(crate::nn::Activations::softmax_precise(
                                &logits.astype(DType::Float32)?,
                                Some(-1),
                            )?)
                        } else {
                            None
                        };
                        (next, id, draft, probabilities)
                    };
                let mut ready = vec![&id];
                if !last_step {
                    ready.push(&next);
                }
                ready.extend(probabilities.iter());
                if i == 0 && had_waiting_rows {
                    ready.extend(active_cache.arrays());
                }
                MxArray::eval_arrays_with_context(&ready, "qwen4::mtp::draft")?;
                if i == 0 {
                    // The first pass appended exactly the owner's trusted rows.
                    owner.cache = active_cache;
                    step0_committed = true;
                    owner.rows.clear();
                    // A proposal's first pass wrote rows no prefill writes: no
                    // state is taken from this owner again.
                    owner.aligned = false;
                    owner.segments.clear();
                    active_cache = draft;
                } else {
                    active_cache = draft;
                }
                let token = id.item_at_int32(0)? as u32;
                if let Some(probabilities) = &probabilities {
                    keep_probabilities.push(probabilities.item_at_float32(token as usize)?);
                }
                draft_ids.push(token as i32);
                // Greedy non-adaptive inline MTP CopyHistory extension:
                // after step 0 predicts `draft1`, if `[hist[-5..], anchor]` +
                // `draft1` matches a live ring span, extend `[anchor, draft1]`
                // up to 4/6/8 verify rows (capped by `VERIFY_LANE_MAX_TOTAL_ROWS
                // / wave_lanes`) and skip redundant neural draft steps 1..depth.
                if i == 0
                    && inline_mtp
                    && greedy
                    && !confidence
                    && !params.mtp_adaptive_depth
                    && cap > 1
                {
                    let lane_row_cap = super::decoder::DRAFT_VERIFY_ROWS.min(
                        super::decoder::lanes::verify_lane_max_total_rows() / wave_lanes.max(1),
                    );
                    let max_extra = (cap - 1).min(lane_row_cap.saturating_sub(2));
                    if max_extra > 0 {
                        let extra = owner.copy_history.extend_from_mtp(anchor, token, max_extra);
                        if !extra.is_empty() {
                            owner.last_copy_extra = extra.len();
                            draft_ids.extend(extra);
                            break;
                        }
                    }
                }
                if !last_step {
                    hidden = next;
                    tokens = vec![token];
                    position = start + i + 1;
                }
            }
            Ok(())
        })();
        if let Err(error) = pass_result {
            if !step0_committed {
                owner.cache = saved_cache;
            }
            return Err(error);
        }

        Ok(DsparkProposal {
            draft_ids,
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists,
            draft_sparse_dists: Vec::new(),
            keep_probabilities: confidence.then_some(keep_probabilities),
        })
    }

    /// Batched inline MTP proposal for `W = 2..=8` concurrent lanes at
    /// `depth = 1..=3`.
    ///
    /// Runs step 0 batched across all `W` lanes (ONE `blk.40` + `lm_head_greedy`
    /// pass + ONE GPU sync), applies per-lane `CopyHistory` short-circuiting
    /// capped so total verify rows stay within `VERIFY_LANE_MAX_TOTAL_ROWS`
    /// (`32`), and runs steps `1..max_neural_steps` batched across only the
    /// subset of lanes that still need further neural drafts (or solo
    /// `draft_step_greedy_window` when 1 lane remains). Falls back cleanly to
    /// per-lane [`Self::propose_mtp_owner`] for mixed/sampled/confidence waves
    /// or waves whose aggregate waiting rows exceed `prefill_chunk_size`.
    pub fn propose_mtp_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        let wave_lanes = requests.len();
        let mut total_rows = 0usize;
        let batch_eligible = wave_lanes >= 2
            && self.decoder.weights.inline_mtp_block.is_some()
            && self.decoder.weights.mtp_banks_ready()
            && {
                let mut seen = std::collections::HashSet::with_capacity(wave_lanes);
                requests.iter().all(|req| {
                    let cfg = req.params.sampling_config.unwrap_or_default();
                    let greedy =
                        crate::sampling::is_greedy_temperature(cfg.temperature.unwrap_or(1.0));
                    let neural_steps = req.max_drafts.min(req.params.mtp_depth.max(1)).min(3);
                    let Some(owner) = self.mtp.owners.get(&req.seq_id) else {
                        return false;
                    };
                    let lane_rows = owner.rows.len().saturating_add(1);
                    total_rows = total_rows.saturating_add(lane_rows);
                    seen.insert(req.seq_id)
                        && req.max_drafts >= 1
                        && (1..=3).contains(&neural_steps)
                        && greedy
                        && !req.confidence
                        && owner.hidden.is_some()
                        && owner.frontier >= 1
                        && self.decoder.check_tree_commit_failed(req.seq_id).is_ok()
                }) && total_rows <= self.decoder.prefill_chunk_size
            };
        if !batch_eligible {
            return requests
                .iter_mut()
                .map(|req| {
                    self.decoder.check_tree_commit_failed(req.seq_id)?;
                    self.activate_paged_seq(req.seq_id)?;
                    let mut owner = self
                        .mtp
                        .owners
                        .remove(&req.seq_id)
                        .ok_or_else(|| Error::from_reason("Qwen4 MTP missing owner"))?;
                    let res = self.propose_mtp_owner(
                        &mut owner,
                        req.anchor,
                        req.max_drafts,
                        req.params,
                        req.rng,
                        req.confidence,
                        wave_lanes,
                    );
                    self.mtp.owners.insert(req.seq_id, owner);
                    res
                })
                .collect();
        }

        // Remove all participating owners and snapshot their caches for atomic
        // rollback if step 0 forward or eval fails.
        let seqs: Vec<u32> = requests.iter().map(|r| r.seq_id).collect();
        let lane_neural_steps: Vec<usize> = requests
            .iter()
            .map(|r| r.max_drafts.min(r.params.mtp_depth.max(1)).min(3))
            .collect();
        let max_neural_steps = lane_neural_steps.iter().copied().max().unwrap_or(1);
        let lane_row_cap = super::decoder::DRAFT_VERIFY_ROWS
            .min(super::decoder::lanes::verify_lane_max_total_rows() / wave_lanes.max(1));

        let mut owners: Vec<Owner> = Vec::with_capacity(wave_lanes);
        let mut saved_caches: Vec<LayerCache> = Vec::with_capacity(wave_lanes);
        let mut had_waiting: Vec<bool> = Vec::with_capacity(wave_lanes);
        for &seq in &seqs {
            let Some(owner) = self.mtp.owners.remove(&seq) else {
                for (s, o) in seqs.iter().zip(owners) {
                    self.mtp.owners.insert(*s, o);
                }
                return (0..wave_lanes)
                    .map(|_| Err(Error::from_reason("Qwen4 MTP missing owner")))
                    .collect();
            };
            saved_caches.push(owner.cache.clone());
            had_waiting.push(owner.rows.len() > 0);
            owners.push(owner);
        }

        let mut step0_committed = false;
        let step0_result = (|| -> Result<(
            Vec<usize>,
            Vec<Vec<i32>>,
            Vec<bool>,
            Vec<u32>,
            Vec<Option<MxArray>>,
            Vec<Option<LayerCache>>,
        )> {
            self.decoder.check_cancelled()?;
            let mut active_caches: Vec<LayerCache> = owners
                .iter_mut()
                .map(|o| std::mem::take(&mut o.cache))
                .collect();
            let mut starts = Vec::with_capacity(wave_lanes);
            let mut batch_inputs: Vec<(MxArray, Vec<u32>, usize)> = Vec::with_capacity(wave_lanes);
            for (owner, req) in owners.iter().zip(requests.iter()) {
                let seed = owner
                    .hidden
                    .clone()
                    .ok_or_else(|| Error::from_reason("Qwen4 MTP missing target HC seed"))?;
                let start = owner
                    .frontier
                    .checked_sub(1)
                    .ok_or_else(|| Error::from_reason("Qwen4 MTP empty frontier"))?;
                let hidden = owner.rows.as_window_with_tail(&seed)?;
                let mut tokens = Vec::with_capacity(owner.rows.len() + 1);
                tokens.extend_from_slice(&owner.rows.tokens);
                tokens.push(req.anchor);
                let position = start + 1 - tokens.len();
                starts.push(start);
                batch_inputs.push((hidden, tokens, position));
            }

            // Step 0: batched across all `W` lanes.
            let (next_cat0, ids0, draft_caches0) = {
                let mut lanes: Vec<super::decoder::InlineMtpBatchLane<'_>> = batch_inputs
                    .into_iter()
                    .zip(active_caches.iter_mut())
                    .map(
                        |((hidden, tokens, position), cache)| super::decoder::InlineMtpBatchLane {
                            hidden,
                            tokens,
                            position,
                            cache,
                        },
                    )
                    .collect();
                self.decoder.draft_step_greedy_window_batch(&mut lanes)?
            };
            let mut ready0: Vec<&MxArray> = vec![&ids0];
            if max_neural_steps > 1 {
                ready0.push(&next_cat0);
            }
            for (cache, &waiting) in active_caches.iter().zip(had_waiting.iter()) {
                if waiting {
                    ready0.extend(cache.arrays());
                }
            }
            MxArray::eval_arrays_with_context(&ready0, "qwen4::mtp::draft_batch")?;

            // Step 0 eval succeeded: atomically commit every lane's updated
            // draft cache and clear its consumed waiting rows BEFORE any
            // fallible post-step-0 reads/slices so `step0_committed` holds for
            // all lanes together or none.
            for (owner, cache) in owners.iter_mut().zip(active_caches) {
                owner.cache = cache;
                owner.rows.clear();
                owner.aligned = false;
                owner.segments.clear();
                owner.last_copy_extra = 0;
            }
            step0_committed = true;

            let mut all_draft_ids: Vec<Vec<i32>> =
                (0..wave_lanes).map(|_| Vec::with_capacity(7)).collect();
            let mut lane_done = vec![false; wave_lanes];
            let mut prev_tokens = vec![0u32; wave_lanes];
            let mut next_hiddens: Vec<Option<MxArray>> = (0..wave_lanes).map(|_| None).collect();
            let mut step_caches: Vec<Option<LayerCache>> = (0..wave_lanes).map(|_| None).collect();

            for (idx, (owner, draft_cache)) in owners.iter_mut().zip(draft_caches0).enumerate() {
                let draft1 = ids0.item_at_int32(idx)?;
                all_draft_ids[idx].push(draft1);
                prev_tokens[idx] = draft1 as u32;

                // Per-lane step-0 `CopyHistory` short-circuit: on a verified
                // 6-gram + draft1 match, extend `[anchor, draft1]` up to
                // 4/6/8 rows (capped by `VERIFY_LANE_MAX_TOTAL_ROWS / W`) and
                // skip neural draft steps `1..depth` for this lane.
                let req = &requests[idx];
                if !req.params.mtp_adaptive_depth && req.max_drafts > 1 {
                    let max_extra = (req.max_drafts - 1).min(lane_row_cap.saturating_sub(2));
                    if max_extra > 0 {
                        let extra = owner.copy_history.extend_from_mtp(
                            req.anchor,
                            draft1 as u32,
                            max_extra,
                        );
                        if !extra.is_empty() {
                            owner.last_copy_extra = extra.len();
                            all_draft_ids[idx].extend(extra);
                            lane_done[idx] = true;
                        }
                    }
                }
                if all_draft_ids[idx].len() >= lane_neural_steps[idx] {
                    lane_done[idx] = true;
                }
                if !lane_done[idx] {
                    next_hiddens[idx] =
                        Some(next_cat0.slice_axis(1, idx as i64, idx as i64 + 1)?);
                    step_caches[idx] = Some(draft_cache);
                }
            }

            Ok((
                starts,
                all_draft_ids,
                lane_done,
                prev_tokens,
                next_hiddens,
                step_caches,
            ))
        })();

        let (
            starts,
            mut all_draft_ids,
            mut lane_done,
            mut prev_tokens,
            mut next_hiddens,
            mut step_caches,
        ) = match step0_result {
            Ok(state) => state,
            Err(error) => {
                // If step 0 did not commit, restore every lane's pre-batch
                // cache so the scheduler can solo-retry healthy peers.
                for ((seq, mut owner), saved) in seqs.into_iter().zip(owners).zip(saved_caches) {
                    if !step0_committed {
                        owner.cache = saved;
                    }
                    owner.last_copy_extra = 0;
                    self.mtp.owners.insert(seq, owner);
                }
                return (0..wave_lanes)
                    .map(|_| Err(Error::from_reason(error.reason.clone())))
                    .collect();
            }
        };

        // Steps `1..max_neural_steps`: run batched across only the subset of
        // lanes still needing further neural drafts (or solo when 1 lane
        // remains). Errors on a later step fail ONLY the participating
        // `active_indices` so lanes already completed at step 0 (e.g.
        // `depth == 1` or `CopyHistory` short-circuit) keep their valid
        // proposals and `last_copy_extra`.
        let mut lane_errors: Vec<Option<Error>> = (0..wave_lanes).map(|_| None).collect();
        for step in 1..max_neural_steps {
            let active_indices: Vec<usize> = (0..wave_lanes)
                .filter(|&j| {
                    !lane_done[j]
                        && lane_errors[j].is_none()
                        && all_draft_ids[j].len() < lane_neural_steps[j]
                })
                .collect();
            if active_indices.is_empty() {
                break;
            }
            let any_need_more = active_indices
                .iter()
                .any(|&j| all_draft_ids[j].len() + 1 < lane_neural_steps[j]);

            let step_res = (|| -> Result<()> {
                self.decoder.check_cancelled()?;
                if active_indices.len() == 1 {
                    let j = active_indices[0];
                    let hidden_j = next_hiddens[j].take().ok_or_else(|| {
                        Error::from_reason("Qwen4 MTP batched step missing lane hidden")
                    })?;
                    let mut cache_j = step_caches[j].take().ok_or_else(|| {
                        Error::from_reason("Qwen4 MTP batched step missing lane cache")
                    })?;
                    let (next_j, id_j, draft_j) = self.decoder.draft_step_greedy_window(
                        &hidden_j,
                        &[prev_tokens[j]],
                        starts[j] + step,
                        &mut cache_j,
                    )?;
                    let mut ready = vec![&id_j];
                    if any_need_more {
                        ready.push(&next_j);
                    }
                    MxArray::eval_arrays_with_context(&ready, "qwen4::mtp::draft")?;
                    let tok = id_j.item_at_int32(0)?;
                    all_draft_ids[j].push(tok);
                    prev_tokens[j] = tok as u32;
                    if all_draft_ids[j].len() >= lane_neural_steps[j] {
                        lane_done[j] = true;
                    } else {
                        next_hiddens[j] = Some(next_j);
                        step_caches[j] = Some(draft_j);
                    }
                } else {
                    let mut sub_caches: Vec<LayerCache> = Vec::with_capacity(active_indices.len());
                    let mut sub_inputs: Vec<(MxArray, Vec<u32>, usize)> =
                        Vec::with_capacity(active_indices.len());
                    for &j in &active_indices {
                        let hidden_j = next_hiddens[j].take().ok_or_else(|| {
                            Error::from_reason("Qwen4 MTP batched step missing lane hidden")
                        })?;
                        let cache_j = step_caches[j].take().ok_or_else(|| {
                            Error::from_reason("Qwen4 MTP batched step missing lane cache")
                        })?;
                        sub_caches.push(cache_j);
                        sub_inputs.push((hidden_j, vec![prev_tokens[j]], starts[j] + step));
                    }
                    let (next_cat, ids, next_drafts) = {
                        let mut lanes: Vec<super::decoder::InlineMtpBatchLane<'_>> = sub_inputs
                            .into_iter()
                            .zip(sub_caches.iter_mut())
                            .map(|((hidden, tokens, position), cache)| {
                                super::decoder::InlineMtpBatchLane {
                                    hidden,
                                    tokens,
                                    position,
                                    cache,
                                }
                            })
                            .collect();
                        self.decoder.draft_step_greedy_window_batch(&mut lanes)?
                    };
                    let mut ready: Vec<&MxArray> = vec![&ids];
                    if any_need_more {
                        ready.push(&next_cat);
                    }
                    MxArray::eval_arrays_with_context(&ready, "qwen4::mtp::draft_batch")?;
                    for (k, (&j, next_draft)) in active_indices.iter().zip(next_drafts).enumerate()
                    {
                        let tok = ids.item_at_int32(k)?;
                        all_draft_ids[j].push(tok);
                        prev_tokens[j] = tok as u32;
                        if all_draft_ids[j].len() >= lane_neural_steps[j] {
                            lane_done[j] = true;
                        } else {
                            next_hiddens[j] =
                                Some(next_cat.slice_axis(1, k as i64, k as i64 + 1)?);
                            step_caches[j] = Some(next_draft);
                        }
                    }
                }
                Ok(())
            })();

            if let Err(error) = step_res {
                for &j in &active_indices {
                    owners[j].last_copy_extra = 0;
                    lane_errors[j] = Some(Error::from_reason(error.reason.clone()));
                }
                break;
            }
        }

        let mut out = Vec::with_capacity(wave_lanes);
        for (((seq, owner), draft_ids), err) in seqs
            .into_iter()
            .zip(owners)
            .zip(all_draft_ids)
            .zip(lane_errors)
        {
            self.mtp.owners.insert(seq, owner);
            match err {
                None => out.push(Ok(DsparkProposal {
                    draft_ids,
                    device_draft_ids: None,
                    device_draft_sparse: None,
                    draft_dists: Vec::new(),
                    draft_sparse_dists: Vec::new(),
                    keep_probabilities: None,
                })),
                Some(error) => out.push(Err(error)),
            }
        }
        out
    }
    pub fn validate_verify_row(&mut self, row: &ScheduledVerifyRow) -> Result<()> {
        self.decoder.check_tree_commit_failed(row.seq_id)?;
        if self.mtp.pending.contains_key(&row.seq_id) {
            return Err(Error::from_reason(
                "Qwen4 verifier transaction already open for sequence",
            ));
        }
        if row.tokens.is_empty() || row.tokens.len() > super::decoder::DRAFT_VERIFY_ROWS {
            return Err(Error::from_reason(format!(
                "Qwen4 verifier width must be 1-{} tokens",
                super::decoder::DRAFT_VERIFY_ROWS
            )));
        }
        let history_len = if self.active_seq == Some(row.seq_id) {
            self.decoder.history.len()
        } else if let Some(state) = self.rows.get(&row.seq_id) {
            state.history().len()
        } else {
            return Err(Error::from_reason(
                "Qwen4 verifier row has no recurrent state",
            ));
        };
        if history_len != row.first_position as usize {
            return Err(Error::from_reason(format!(
                "Qwen4 verifier frontier mismatch: history={history_len} row={}",
                row.first_position
            )));
        }
        Ok(())
    }

    pub fn verify_mtp(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        self.verify_mtp_inner(rows, false)
    }

    pub fn verify_mtp_greedy(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        self.verify_mtp_inner(rows, true)
    }

    fn verify_mtp_inner(
        &mut self,
        rows: &[ScheduledVerifyRow],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        if !self.mtp.pending.is_empty() {
            return Err(Error::from_reason(
                "Qwen4 verifier transaction already open",
            ));
        }
        let total_rows: usize = rows.iter().map(|r| r.tokens.len()).sum();
        let max_ctx_len: usize = rows
            .iter()
            .map(|r| r.first_position as usize)
            .max()
            .unwrap_or(0);
        let capture_taps = self.draft.is_some() && self.decoder.hidden_tap_layers().is_some();

        // Fast path 1 (P0-3): 0-draft multi-lane wave (all rows len == 1) ->
        // dispatch through ONE batched `lanes_step_with_taps` pass instead of
        // N serial 48-layer `verify_chunk` sweeps!
        // Gate on `scheduled_state_capacity` headroom because Fast Path 1
        // clones each lane's pre-step `DecoderState` into `bases` while
        // `lanes_step_with_taps` produces the new frontier (`+rows.len() *
        // row_state_bytes`); when tight, fall straight through to Fast Path 2
        // (`verify_lanes`), which uses zero-clone `VerifyLaneTicket`.
        let fast_path_1_headroom = self.scheduled_state_capacity().is_none_or(|cap| {
            let clone_bytes = (rows.len() as u64)
                .saturating_mul(super::memory::row_state_bytes(&self.decoder.config));
            cap.held.saturating_add(clone_bytes) <= cap.budget
        });
        if rows.len() >= 2
            && rows.len() <= super::decoder::LANE_ROWS
            && rows.iter().all(|r| r.tokens.len() == 1)
            && self.decoder.weights.plan.direct
            && fast_path_1_headroom
        {
            for row in rows {
                self.validate_verify_row(row)?;
            }
            self.note_verify_wave_start(rows.len(), total_rows, max_ctx_len);
            let mut lanes = Vec::with_capacity(rows.len());
            let mut bases = Vec::with_capacity(rows.len());
            let setup = (|| -> Result<()> {
                for row in rows {
                    self.activate_paged_seq(row.seq_id)?;
                    let state = self.take_active_state(row.seq_id);
                    bases.push(state.clone());
                    lanes.push(super::decoder::Lane {
                        seq: row.seq_id,
                        token: row.tokens[0],
                        state,
                    });
                }
                Ok(())
            })();
            if let Err(error) = setup {
                self.clear_pending_verify();
                for (lane, base) in lanes.into_iter().zip(bases) {
                    self.rows.insert(lane.seq, base);
                }
                return Err(error);
            }
            let result = if greedy_argmax {
                self.decoder
                    .lanes_step_greedy_with_taps(&mut lanes, capture_taps)
            } else {
                self.decoder.lanes_step_with_taps(&mut lanes, capture_taps)
            };
            match result {
                Ok((logits, lane_taps)) => {
                    for (((lane, base), row), taps) in
                        lanes.into_iter().zip(bases).zip(rows).zip(lane_taps)
                    {
                        let base_pos = base.history().len();
                        let hidden = lane.state.last_chunk_hidden().to_vec();
                        let after_state = lane.state.clone();
                        self.rows.insert(lane.seq, lane.state);
                        self.mtp.pending.insert(
                            row.seq_id,
                            Pending {
                                target: PendingTarget::SingleStep {
                                    base: Box::new(base),
                                    after: Box::new(after_state),
                                    hidden,
                                },
                                base_pos,
                                tokens: row.tokens.clone(),
                                taps,
                                logits: logits.clone(),
                                cuda_gdn_in_place_mutated: false,
                                verify_failed_reason: None,
                            },
                        );
                    }
                    return Ok(logits);
                }
                Err(error) => {
                    self.clear_pending_verify();
                    for (lane, base) in lanes.into_iter().zip(bases) {
                        self.rows.insert(lane.seq, base);
                        self.mtp.release(lane.seq);
                    }
                    return Err(error);
                }
            }
        }

        // Fast path 2 (Wave 2): unified batched multi-lane & solo speculative
        // verify (`L = 1..=8`, `total_rows <= 32`) -> ONE 48-layer `verify_lanes`
        // pass with deferred-fold GDN, batched PLE (1 pre-conv),
        // batched paged QSA (12 dispatches/wave, 0 gather copies), and zero-clone
        // `VerifyLaneTicket` (zero `DecoderState` clones!).
        if !rows.is_empty()
            && rows.len() <= super::decoder::LANE_ROWS
            && total_rows <= super::decoder::lanes::verify_lane_max_total_rows()
            && rows
                .iter()
                .all(|r| (1..=super::decoder::DRAFT_VERIFY_ROWS).contains(&r.tokens.len()))
            && (rows.len() == 1 || self.decoder.weights.plan.direct)
        {
            for row in rows {
                self.validate_verify_row(row)?;
            }
            if capture_taps && rows.len() == 1 {
                let earlier = self.decoder.take_hidden_taps();
                if !earlier.is_empty() {
                    self.record_earlier_draft_taps(rows[0].seq_id, earlier);
                }
            }
            self.note_verify_wave_start(rows.len(), total_rows, max_ctx_len);
            let mut vlanes = Vec::with_capacity(rows.len());
            let setup = (|| -> Result<()> {
                for row in rows {
                    self.activate_paged_seq(row.seq_id)?;
                    let state = self.take_active_state(row.seq_id);
                    vlanes.push(super::decoder::VerifyLane {
                        seq: row.seq_id,
                        tokens: row.tokens.clone(),
                        state,
                        ticket: None,
                    });
                }
                Ok(())
            })();
            if let Err(error) = setup {
                self.clear_pending_verify();
                for lane in vlanes {
                    self.rows.insert(lane.seq, lane.state);
                }
                return Err(error);
            }
            let init_pending_gdn_counts: Vec<usize> = vlanes
                .iter()
                .map(|l| l.state.pending_gdn_count())
                .collect();
            let result = if greedy_argmax {
                self.decoder.verify_lanes_greedy(&mut vlanes, capture_taps)
            } else {
                self.decoder.verify_lanes(&mut vlanes, capture_taps)
            };
            match result {
                Ok(logits) => {
                    for ((lane, row), init_pending_cnt) in
                        vlanes.into_iter().zip(rows).zip(init_pending_gdn_counts)
                    {
                        let mut ticket = lane.ticket.ok_or_else(|| {
                            Error::from_reason("Qwen4 verify_lanes did not produce a lane ticket")
                        })?;
                        let cuda_gdn_in_place_mutated =
                            lane.state.pending_gdn_count() < init_pending_cnt;
                        let base_pos = ticket.base_history_len;
                        let taps = ticket.taps.take();
                        self.rows.insert(lane.seq, lane.state);
                        self.mtp.pending.insert(
                            row.seq_id,
                            Pending {
                                target: PendingTarget::Ticket(ticket),
                                base_pos,
                                tokens: row.tokens.clone(),
                                taps,
                                logits: logits.clone(),
                                cuda_gdn_in_place_mutated,
                                verify_failed_reason: None,
                            },
                        );
                    }
                    return Ok(logits);
                }
                Err(error) => {
                    self.clear_pending_verify();
                    for lane in vlanes {
                        self.rows.insert(lane.seq, lane.state);
                        self.mtp.release(lane.seq);
                    }
                    return Err(error);
                }
            }
        }

        // Multi-row partial-store fallback: run each row through solo `verify_lanes`
        // (`L = 1`) so zero `DecoderState` clones are needed here either.
        for row in rows {
            self.validate_verify_row(row)?;
        }
        self.note_verify_wave_start(rows.len(), total_rows, max_ctx_len);
        let mut logits = Vec::with_capacity(rows.len());
        for row in rows {
            if capture_taps {
                let earlier = self.decoder.take_hidden_taps();
                if !earlier.is_empty() {
                    self.record_earlier_draft_taps(row.seq_id, earlier);
                }
            }
            self.activate_paged_seq(row.seq_id)?;
            let state = self.take_active_state(row.seq_id);
            let mut vlanes = vec![super::decoder::VerifyLane {
                seq: row.seq_id,
                tokens: row.tokens.clone(),
                state,
                ticket: None,
            }];
            let init_pending_cnt = vlanes[0].state.pending_gdn_count();
            let res = if greedy_argmax {
                self.decoder.verify_lanes_greedy(&mut vlanes, capture_taps)
            } else {
                self.decoder.verify_lanes(&mut vlanes, capture_taps)
            };
            match res {
                Ok(batch_logits) => {
                    let lane = vlanes.remove(0);
                    let mut ticket = lane.ticket.ok_or_else(|| {
                        Error::from_reason("Qwen4 verify_lanes did not produce a lane ticket")
                    })?;
                    let cuda_gdn_in_place_mutated =
                        lane.state.pending_gdn_count() < init_pending_cnt;
                    let base_pos = ticket.base_history_len;
                    let taps = ticket.taps.take();
                    self.rows.insert(lane.seq, lane.state);
                    self.mtp.pending.insert(
                        row.seq_id,
                        Pending {
                            target: PendingTarget::Ticket(ticket),
                            base_pos,
                            tokens: row.tokens.clone(),
                            taps,
                            logits: batch_logits.clone(),
                            cuda_gdn_in_place_mutated,
                            verify_failed_reason: None,
                        },
                    );
                    logits.push(batch_logits);
                }
                Err(error) => {
                    self.clear_pending_verify();
                    let lane = vlanes.remove(0);
                    self.rows.insert(lane.seq, lane.state);
                    self.mtp.release(row.seq_id);
                    return Err(error);
                }
            }
        }
        if logits.len() == 1 {
            Ok(logits.remove(0))
        } else {
            MxArray::concatenate_many(logits.iter().collect(), Some(0))
        }
    }
    pub(super) fn note_mtp_verify_failed(&mut self, seq_ids: &[u32], reason: &str) {
        for &seq_id in seq_ids {
            if let Some(pending) = self.mtp.pending.get_mut(&seq_id)
                && pending.verify_failed_reason.is_none()
            {
                pending.verify_failed_reason = Some(reason.to_string());
            }
        }
    }

    pub fn commit_mtp(&mut self, rows: &[ScheduledVerifyCommit]) -> Result<Vec<Result<()>>> {
        // Close the verify wave timer BEFORE the per-row commit loop so
        // `prepare_commit`, `cell_from_prepared_commit`, `rollback_last_tokens`,
        // and Design-B BF16 decode checkpointing are NEVER attributed to
        // `verify_ms[L][T]`.
        let any_valid_keep = self.decoder.paged.is_some()
            && rows.iter().any(|row| {
                row.keep > 0
                    && self
                        .mtp
                        .pending
                        .get(&row.seq_id)
                        .is_some_and(|pending| row.keep <= pending.tokens.len())
            });
        let any_valid_available = any_valid_keep
            && rows.iter().any(|row| {
                row.keep > 0
                    && self.mtp.pending.get(&row.seq_id).is_some_and(|pending| {
                        row.keep <= pending.tokens.len()
                            && unsafe {
                                mlx_sys::mlx_array_is_available(pending.logits.as_raw_ptr())
                            }
                    })
            });
        if any_valid_available {
            self.note_verify_wave_complete();
        } else if !any_valid_keep {
            // Empty/invalid commit or all-zero rollback after eval error: drop
            // pending timer without poisoning `verify_ms`.
            self.clear_pending_verify();
        }
        let mut results = Vec::with_capacity(rows.len());
        let mut committed_taps = Vec::new();
        let mut synced = false;
        let mut any_checkpoint_queued = false;
        // Retain the first GPU completion / readback failure observed for this
        // wave BEFORE applying any row ticket: either reported by the scheduler
        // via `note_mtp_verify_failed`, or detected up-front via checked
        // completion whenever any in-place GDN-mutated row rolls back with
        // `keep == 0` (regardless of row order in a mixed wave).
        let mut wave_completion_err: Option<String> = rows.iter().find_map(|row| {
            self.mtp
                .pending
                .get(&row.seq_id)
                .and_then(|p| p.verify_failed_reason.clone())
        });
        if wave_completion_err.is_none()
            && let Some(logits_arr) = rows.iter().find_map(|row| {
                (row.keep == 0).then(|| {
                    self.mtp
                        .pending
                        .get(&row.seq_id)
                        .filter(|p| p.cuda_gdn_in_place_mutated)
                        .map(|p| p.logits.clone())
                })?
            })
        {
            let check_res =
                if !unsafe { mlx_sys::mlx_array_is_available(logits_arr.as_raw_ptr()) } {
                    MxArray::eval_arrays_with_context(
                        &[&logits_arr],
                        "qwen4::mtp::commit_zero_keep_eval",
                    )
                    .and_then(|()| {
                        crate::array::memory::synchronize_checked(
                            "qwen4::mtp::commit_zero_keep_sync",
                        )
                    })
                } else {
                    crate::array::memory::synchronize_checked("qwen4::mtp::commit_zero_keep_sync")
                };
            synced = true;
            if let Err(err) = check_res {
                wave_completion_err = Some(err.reason);
            }
        }
        let direct_identity_ready = self
            .decoder
            .weights
            .direct_identity_ready(self.decoder.config.num_hidden_layers);
        for row in rows {
            results.push((|| {
                // Phase 1: validate pending transaction & `row.keep` BEFORE
                // removing `pending`, rolling back paged KV, or mutating decoder.
                let (tokens_len, needs_sync, gdn_in_place_mutated, row_verify_failed) = {
                    let pending = self.mtp.pending.get(&row.seq_id).ok_or_else(|| {
                        Error::from_reason("Qwen4 verifier commit has no transaction")
                    })?;
                    if row.keep > pending.tokens.len() {
                        return Err(Error::from_reason(
                            "Qwen4 verifier commit exceeds verified rows",
                        ));
                    }
                    let needs_sync = !synced
                        && !unsafe { mlx_sys::mlx_array_is_available(pending.logits.as_raw_ptr()) };
                    (
                        pending.tokens.len(),
                        needs_sync,
                        pending.cuda_gdn_in_place_mutated,
                        pending.verify_failed_reason.clone(),
                    )
                };
                if self.decoder.paged.is_none() {
                    return Err(Error::from_reason(
                        "Qwen4 verifier commit has no paged cache",
                    ));
                }
                // Rollback safety: if this wave failed GPU readback/completion
                // (reported by scheduler or detected up-front above), quarantine
                // every in-place GDN-mutated lane before applying any ticket.
                if gdn_in_place_mutated
                    && let Some(err_reason) =
                        row_verify_failed.or_else(|| wave_completion_err.clone())
                {
                    if !synced {
                        crate::array::synchronize();
                        synced = true;
                    }
                    let _ = self.activate_paged_seq(row.seq_id);
                    if let Some(adapter) = self.decoder.paged.as_mut() {
                        let _ = adapter.rollback_last_tokens(tokens_len as u32);
                    }
                    self.mtp.pending.remove(&row.seq_id);
                    self.decoder.clear_active_gdn_caches();
                    self.sync_saved_history_from_decoder();
                    let reason =
                        format!("commit_mtp rollback after failed CUDA GDN wave: {err_reason}");
                    self.decoder
                        .mark_tree_commit_failed(row.seq_id, reason.clone());
                    return Err(Error::from_reason(reason));
                }
                if needs_sync {
                    crate::array::synchronize();
                    synced = true;
                    if any_valid_keep {
                        self.note_verify_wave_complete();
                    }
                }
                self.activate_paged_seq(row.seq_id)?;

                // Phase 2: fallible staging (+ non-direct frontier evaluation)
                // BEFORE mutating `self.decoder`, rolling back paged KV, or
                // removing `pending` from `self.mtp.pending`.
                let mut boundary_capture: Option<(usize, super::prefix_state::Cell)> = None;
                let boundary_plan: Option<(usize, usize)> =
                    if row.keep > 0 && self.design_b_bf16_enabled() {
                        match self.mtp.pending.get(&row.seq_id).map(|p| &p.target) {
                            Some(PendingTarget::Ticket(ticket)) => {
                                let base_len = ticket.base_history_len;
                                let end_len = base_len + row.keep;
                                let stride = Self::bf16_decode_checkpoint_stride();
                                if base_len / stride < end_len / stride
                                    && !end_len.is_multiple_of(stride)
                                {
                                    let boundary = (end_len / stride) * stride;
                                    Some((boundary, boundary - base_len))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                let boundary_allowed = boundary_plan.filter(|&(boundary, _)| {
                    self.preflight_bf16_decode_checkpoint(row.seq_id, boundary)
                });
                let prepared_ticket = match &self
                    .mtp
                    .pending
                    .get(&row.seq_id)
                    .ok_or_else(|| Error::from_reason("Qwen4 verifier commit has no transaction"))?
                    .target
                {
                    PendingTarget::SingleStep { .. } => None,
                    PendingTarget::Ticket(ticket) => {
                        if let Some((boundary, keep_b)) = boundary_allowed {
                            let grid = self.decoder.prefill_slice_size();
                            if let Ok(prep_b) = ticket.prepare_commit(
                                &self.decoder.caches,
                                keep_b,
                                &self.decoder.config,
                            ) && let Ok(Some(cell)) =
                                self.decoder.cell_from_prepared_commit(prep_b, grid)
                            {
                                any_checkpoint_queued = true;
                                boundary_capture = Some((boundary, cell));
                            }
                        }
                        let prepared = ticket.prepare_commit(
                            &self.decoder.caches,
                            row.keep,
                            &self.decoder.config,
                        )?;
                        // Non-direct/partial stores evaluate their frontier eagerly
                        // during verify; materialize the tiny rebuilt `ple_conv` /
                        // `index_tail` slices here BEFORE mutating state or rolling
                        // back KV. Direct-mode Metal keeps them lazy (zero extra syncs!).
                        if !direct_identity_ready {
                            let lazy_frontier: Vec<&MxArray> = prepared
                                .arrays()
                                .into_iter()
                                .chain(self.decoder.caches.iter().flat_map(|c| c.arrays()))
                                .filter(|a| !unsafe {
                                    mlx_sys::mlx_array_is_available(a.as_raw_ptr())
                                })
                                .collect();
                            if !lazy_frontier.is_empty() {
                                MxArray::eval_arrays_with_context(
                                    &lazy_frontier,
                                    "qwen4::mtp::commit_frontier",
                                )?;
                            }
                        }
                        Some(prepared)
                    }
                };

                // Phase 3: roll back rejected paged KV tokens BEFORE removing
                // `pending` or mutating `self.decoder`.
                self.decoder
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 verifier commit has no paged cache"))?
                    .rollback_last_tokens((tokens_len - row.keep) as u32)
                    .map_err(Error::from_reason)?;

                // Phase 4: infallible commit point — remove `pending`, apply
                // state in-place, and update `saved_history`.
                let pending = self.mtp.pending.remove(&row.seq_id).ok_or_else(|| {
                    Error::from_reason("Qwen4 verifier commit has no transaction")
                })?;
                let base_pos = pending.base_pos;
                let observe_source = match (pending.target, prepared_ticket) {
                    (
                        PendingTarget::SingleStep {
                            base,
                            after,
                            hidden,
                        },
                        None,
                    ) => {
                        let state = if row.keep == 0 { *base } else { *after };
                        self.decoder.restore_state(state);
                        (Some(hidden), None)
                    }
                    (PendingTarget::Ticket(ticket), Some(prepared)) => {
                        prepared.apply_to_decoder(&mut self.decoder);
                        (None, Some(ticket))
                    }
                    _ => unreachable!("Qwen4 pending target changed during commit_mtp"),
                };
                self.sync_saved_history_from_decoder();
                if let Some((boundary, cell)) = boundary_capture {
                    self.store_bf16_decode_checkpoint(row.seq_id, boundary, cell);
                    any_checkpoint_queued = true;
                } else {
                    let before_cp = self
                        .prefix_states
                        .decode_tracks
                        .get(&row.seq_id)
                        .and_then(|t| t.checkpoint);
                    self.maybe_capture_bf16_decode_checkpoint(row.seq_id);
                    let after_cp = self
                        .prefix_states
                        .decode_tracks
                        .get(&row.seq_id)
                        .and_then(|t| t.checkpoint);
                    if after_cp != before_cp {
                        any_checkpoint_queued = true;
                    }
                }
                if row.keep > 0
                    && let Some(taps) = pending.taps
                {
                    committed_taps.push((row.seq_id, base_pos, row.keep, taps));
                }
                if let Some(owner) = self.mtp.owners.get_mut(&row.seq_id) {
                    let proposed_extra = std::mem::take(&mut owner.last_copy_extra);
                    owner
                        .copy_history
                        .note_verify_result(proposed_extra, row.keep);
                }
                match observe_source {
                    (Some(hidden), None) => self.observe_mtp(
                        row.seq_id,
                        &pending.tokens[..row.keep],
                        &hidden[..row.keep],
                    ),
                    (None, Some(ticket)) => {
                        if row.keep == 0 || !self.mtp_tracking(row.seq_id) {
                            self.observe_mtp(row.seq_id, &[], &[])
                        } else if !ticket.hidden_rows.is_empty() {
                            self.observe_mtp(
                                row.seq_id,
                                &pending.tokens[..row.keep],
                                &ticket.hidden_rows[..row.keep],
                            )
                        } else {
                            let window = ticket.hidden_window(row.keep)?;
                            self.observe_mtp_window(
                                row.seq_id,
                                &pending.tokens[..row.keep],
                                &window,
                            )
                        }
                    }
                    _ => unreachable!("Qwen4 observe_source variant mismatch"),
                }
            })());
        }
        // Safety net: ensure no pending verify timer leaks if all rows errored
        // before completing above.
        self.clear_pending_verify();
        if any_checkpoint_queued {
            self.mark_skip_next_propose_timing();
        }
        if !committed_taps.is_empty() {
            self.record_committed_draft_taps(committed_taps)?;
        }
        Ok(results)
    }
}
