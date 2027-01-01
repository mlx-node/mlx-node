//! Native HC MTP with trusted target frontiers and transactional verification.
//! Only accepted target hidden rows advance the persistent draft cache;
//! rejected speculative hiddens never do. Accepted rows wait for the next
//! proposal, whose first draft pass covers them and the anchor row together.
use super::{
    Inner,
    decoder::{DecoderState, LayerCache},
};
use crate::array::{DType, MxArray};
use crate::engine::backend::{DeviceSparseRows, DsparkProposal};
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
    /// True when the deferred verify wave mutated this lane's GDN state
    /// in-place (`S_pre -> S_settled`) and cleared its prior replay tape.
    gdn_in_place_mutated: bool,
    /// Populated by the scheduler if GPU readback / completion of this wave
    /// failed before `commit_mtp` runs so mutated lanes are quarantined even
    /// if CUDA's sticky error was cleared by the failed readback.
    verify_failed_reason: Option<String>,
}
#[derive(Default)]
pub struct State {
    owners: HashMap<u32, Owner>,
    pending: HashMap<u32, Pending>,
    /// True while the currently-open verify wave contains (or contained before
    /// a single-lane release/forget/partial-commit) at least one lane whose GDN
    /// state was mutated in-place and has not yet passed a checked GPU sync.
    pending_wave_needs_checked_sync: bool,
    /// Latched wave-level GPU completion/verify error for the currently-open
    /// verify wave. Cleared only once `self.pending` becomes empty.
    pending_wave_failed_reason: Option<String>,
    /// `PagedKVCacheAdapter::gpu_sync_fault_epoch()` snapshot captured when the
    /// currently-open verify wave began so stale sticky `gpu_sync_faulted` from
    /// an earlier unrelated pool resize does not quarantine a fresh healthy wave.
    pending_wave_start_fault_epoch: u64,
    pub budget: crate::engine::verification_budget::ScheduledVerificationBudget,
}
impl State {
    fn remove_pending(&mut self, seq: u32) -> Option<Pending> {
        let removed = self.pending.remove(&seq);
        if self.pending.is_empty() {
            self.pending_wave_needs_checked_sync = false;
            self.pending_wave_failed_reason = None;
        }
        removed
    }
    /// Whether the currently-open MTP verify wave still requires checked GPU
    /// stream completion before any unchecked stream drain or peer commit.
    pub(super) fn needs_checked_wave_sync(&self) -> bool {
        self.pending_wave_needs_checked_sync
    }
    /// Any already-latched failure reason on the currently-open MTP verify wave.
    pub(super) fn latched_wave_failed_reason(&self) -> Option<String> {
        self.pending_wave_failed_reason.clone().or_else(|| {
            self.pending
                .values()
                .find_map(|p| p.verify_failed_reason.clone())
        })
    }
    /// Latch `reason` onto the open wave and every remaining pending ticket.
    pub(super) fn latch_wave_failed_reason(&mut self, reason: &str) {
        if self.pending_wave_failed_reason.is_none() {
            self.pending_wave_failed_reason = Some(reason.to_string());
        }
        for pending in self.pending.values_mut() {
            if pending.verify_failed_reason.is_none() {
                pending.verify_failed_reason = Some(reason.to_string());
            }
        }
    }
    /// Synchronously evaluate any unevaluated open-wave logits and run checked
    /// GPU stream completion BEFORE any unchecked stream drain (e.g.
    /// `release_scheduled_cache`, `preempt_scheduled_cache`, `evict_idle_row`,
    /// `drain_paged_writes_before_release`) or peer commit could consume
    /// Metal's one-shot command-buffer error.
    pub(super) fn sync_open_wave_checked(
        &mut self,
        paged: Option<&mut crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter>,
        eval_context: &str,
        sync_context: &str,
    ) -> Option<String> {
        if !self.needs_checked_wave_sync() {
            return self.latched_wave_failed_reason();
        }
        if let Some(err) = self.latched_wave_failed_reason() {
            self.latch_wave_failed_reason(&err);
            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                "qwen4::mtp::commit_mutated_drain",
            );
            return Some(err);
        }

        let mut seen_ptrs = Vec::new();
        let uneval_wave_logits: Vec<MxArray> = self
            .pending
            .values()
            .filter_map(|pending| {
                let ptr = pending.logits.as_raw_ptr();
                if !seen_ptrs.contains(&ptr) && !unsafe { mlx_sys::mlx_array_is_available(ptr) } {
                    seen_ptrs.push(ptr);
                    Some(pending.logits.clone())
                } else {
                    None
                }
            })
            .collect();
        let eval_res = if !uneval_wave_logits.is_empty() {
            let refs: Vec<&MxArray> = uneval_wave_logits.iter().collect();
            MxArray::eval_arrays_with_context(&refs, eval_context)
        } else {
            Ok(())
        };
        let sync_res = crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
            sync_context,
        );
        if sync_res.is_err() {
            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                "qwen4::mtp::commit_mutated_drain",
            );
        }
        let gpu_sync_faulted = paged.as_ref().is_some_and(|adapter| {
            adapter.gpu_sync_fault_epoch() != self.pending_wave_start_fault_epoch
        });
        let wave_gpu_err = if let Err(err) = eval_res {
            Some(match sync_res {
                Err(sync_err) => format!("{} (GPU sync: {})", err.reason, sync_err.reason),
                Ok(()) => err.reason,
            })
        } else if let Err(sync_err) = sync_res {
            Some(sync_err.reason)
        } else if gpu_sync_faulted {
            Some("paged KV adapter hit a GPU sync fault after in-place GDN mutation".to_string())
        } else {
            None
        };
        if let Some(ref gpu_err) = wave_gpu_err {
            self.latch_wave_failed_reason(gpu_err);
            if let Some(adapter) = paged {
                adapter.discard_pending_pool_writes();
            }
        } else {
            self.pending_wave_needs_checked_sync = false;
        }
        wave_gpu_err
    }
    pub fn release(&mut self, seq: u32) {
        self.owners.remove(&seq);
        self.remove_pending(seq);
        self.budget.clear();
    }
    /// Drops `seq`'s owner: its draft cache holds a history the sequence no
    /// longer has.
    pub fn forget(&mut self, seq: u32) {
        self.owners.remove(&seq);
        self.remove_pending(seq);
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
    /// Whether `seq`'s uncommitted verifier transaction mutated GDN state in-place.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn pending_gdn_in_place_mutated(&self, seq: u32) -> bool {
        self.pending
            .get(&seq)
            .is_some_and(|p| p.gdn_in_place_mutated)
    }
    /// Whether `seq`'s uncommitted verifier transaction logits are already available.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn pending_logits_available(&self, seq: u32) -> bool {
        self.pending
            .get(&seq)
            .is_some_and(|p| unsafe { mlx_sys::mlx_array_is_available(p.logits.as_raw_ptr()) })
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
        self.remove_pending(seq);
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
        self.remove_pending(seq);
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
        self.remove_pending(seq);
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
fn empty_proposal(confidence: bool) -> DsparkProposal {
    DsparkProposal {
        draft_ids: Vec::new(),
        device_draft_ids: None,
        device_draft_sparse: None,
        draft_dists: Vec::new(),
        draft_sparse_dists: Vec::new(),
        keep_probabilities: confidence.then_some(Vec::new()),
    }
}

fn concat_axis0(parts: &[MxArray]) -> Result<MxArray> {
    match parts.len() {
        0 => Err(Error::from_reason("Qwen4 MTP empty axis-0 concat")),
        1 => Ok(parts[0].clone()),
        _ => MxArray::concatenate_many(parts.iter().collect(), Some(0)),
    }
}

fn build_device_sparse_rows(
    steps: Vec<(MxArray, MxArray)>,
    vocab_size: usize,
) -> Result<Option<DeviceSparseRows>> {
    if steps.is_empty() {
        return Ok(None);
    }
    if steps.len() == 1 {
        let (ids, probs) = steps
            .into_iter()
            .next()
            .ok_or_else(|| Error::from_reason("Qwen4 MTP empty sparse steps"))?;
        return Ok(Some(DeviceSparseRows {
            ids,
            probs,
            vocab_size,
        }));
    }
    let id_refs: Vec<&MxArray> = steps.iter().map(|(i, _)| i).collect();
    let prob_refs: Vec<&MxArray> = steps.iter().map(|(_, p)| p).collect();
    let ids = MxArray::concatenate_many(id_refs, Some(0))?;
    let probs = MxArray::concatenate_many(prob_refs, Some(0))?;
    Ok(Some(DeviceSparseRows {
        ids,
        probs,
        vocab_size,
    }))
}

const INVALID_DRAFT_DIST_MSG: &str =
    "Qwen4 inline MTP draft distribution had no finite positive probability mass";

fn validate_draft_ids(ids: &[i32], vocab_size: usize) -> Result<()> {
    if ids.iter().any(|&id| id < 0 || (id as usize) >= vocab_size) {
        return Err(Error::from_reason(INVALID_DRAFT_DIST_MSG));
    }
    Ok(())
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_FAIL_BATCH_CHAIN_STEP: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct FailBatchChainStepGuard(Option<usize>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for FailBatchChainStepGuard {
    fn drop(&mut self) {
        TEST_FAIL_BATCH_CHAIN_STEP.with(|cell| cell.set(self.0));
    }
}

/// Test-only guard: injects a build error on GPU-chained `propose_mtp_batch`
/// continuation step `step` (1-based) so heterogeneous-depth step isolation can
/// be verified deterministically without tripping decoder cancellation.
#[cfg(any(test, feature = "test-hooks"))]
pub fn fail_batch_chain_step(step: usize) -> FailBatchChainStepGuard {
    let prev = TEST_FAIL_BATCH_CHAIN_STEP.with(|cell| {
        let prev = cell.get();
        cell.set(Some(step));
        prev
    });
    FailBatchChainStepGuard(prev)
}

#[cfg(any(test, feature = "test-hooks"))]
fn check_fail_batch_chain_step(step: usize) -> Result<()> {
    if TEST_FAIL_BATCH_CHAIN_STEP.with(|cell| cell.get()) == Some(step) {
        return Err(Error::from_reason(format!(
            "injected GPU-chained batch step {step} build error"
        )));
    }
    Ok(())
}

struct SparseSampleScalars {
    zero_f32: MxArray,
    one_f32: MxArray,
    inf_f32: MxArray,
    zero_i32: MxArray,
    neg_one_i32: MxArray,
    vocab_i32: MxArray,
}

impl SparseSampleScalars {
    fn new(vocab_size: usize) -> Result<Self> {
        let vocab_i32 = i32::try_from(vocab_size)
            .map_err(|_| Error::from_reason("Qwen4 MTP vocabulary exceeds Int32 range"))?;
        Ok(Self {
            zero_f32: MxArray::scalar_float(0.0)?,
            one_f32: MxArray::scalar_float(1.0)?,
            inf_f32: MxArray::scalar_float(f64::INFINITY)?,
            zero_i32: MxArray::scalar_int(0)?,
            neg_one_i32: MxArray::scalar_int(-1)?,
            vocab_i32: MxArray::scalar_int(vocab_i32)?,
        })
    }
}

struct InlineMtpLanePlan {
    greedy: bool,
    draft_cfg: crate::sampling::SamplingConfig,
    draft_greedy: bool,
    use_sparse: bool,
}

/// On-device sparse top-K (`K <= 16`) draft distribution & inverse-CDF draw for
/// sampled inline `blk.40` MTP (`inline_mtp && !greedy && !confidence`).
///
/// Returns `(sampled_id [1] Int32, sparse_ids [1, K] Int32, sparse_probs [1, K] Float32)`
/// with zero host syncs so multi-step proposals stay chained on GPU and feed
/// directly into `mlx_dflash2_sampled_rows(_batched)` or `submit_dense_sampled_lane`.
/// Emits `-1` in `sampled_id` when the draft distribution has no finite positive
/// probability mass so readback sites can reject & roll back before committing.
fn sparse_inline_mtp_sample(
    logits_1d: &MxArray,
    precomputed_topk16: Option<(&MxArray, &MxArray)>,
    draft_cfg: crate::sampling::SamplingConfig,
    rng: &mut dyn rand::Rng,
    scalars: &SparseSampleScalars,
) -> Result<(MxArray, MxArray, MxArray)> {
    sparse_inline_mtp_sample_inner(logits_1d, precomputed_topk16, draft_cfg, rng, scalars, true)
}

fn sparse_inline_mtp_sample_inner(
    logits_1d: &MxArray,
    precomputed_topk16: Option<(&MxArray, &MxArray)>,
    draft_cfg: crate::sampling::SamplingConfig,
    rng: &mut dyn rand::Rng,
    scalars: &SparseSampleScalars,
    allow_fused_topk16: bool,
) -> Result<(MxArray, MxArray, MxArray)> {
    let vocab = logits_1d.shape_at(0)? as usize;
    if vocab == 0 {
        return Err(Error::from_reason("Qwen4 MTP logits have empty vocabulary"));
    }
    // Reject any logit row containing `NaN` identically across every backend
    // (Metal/CUDA `dflash2::topk16` skips `NaN` and emits `-1` sentinels when
    // < 16 non-`NaN` entries survive; CPU `argpartition` on floats containing
    // `NaN` is backend-dependent; dense `sampling_distribution` rejects any
    // `NaN`). Real `-inf` logits (e.g. constrained decoding) have
    // `isnan == false` and remain valid on every backend.
    let no_nan = logits_1d
        .isnan()?
        .astype(DType::Int32)?
        .sum(None, Some(true))?
        .equal(&scalars.zero_i32)?;
    if crate::sampling::is_greedy_temperature(draft_cfg.temperature.unwrap_or(1.0)) {
        let raw_id = logits_1d
            .argmax(-1, None)?
            .reshape(&[1])?
            .astype(DType::Int32)?;
        let chosen_finite = logits_1d
            .take(&raw_id, 0)?
            .isfinite()?
            .logical_and(&no_nan)?;
        let sampled_id = chosen_finite
            .where_(&raw_id, &scalars.neg_one_i32)?
            .reshape(&[1])?;
        let ids = sampled_id.reshape(&[1, 1])?;
        let probs = MxArray::ones(&[1, 1], Some(DType::Float32))?;
        return Ok((sampled_id, ids, probs));
    }
    let draft_top_k = draft_cfg.top_k.unwrap_or(0).max(0) as usize;
    let eff_k = if draft_top_k > 0 {
        draft_top_k.min(16).min(vocab)
    } else {
        16.min(vocab)
    };

    let owned_topk = if allow_fused_topk16 && precomputed_topk16.is_none() && vocab >= 16 {
        let logits_3d = logits_1d.reshape(&[1, 1, vocab as i64])?;
        if let Some((ids, vals)) = crate::kernels::dflash2::topk16(&logits_3d) {
            Some((ids.reshape(&[16])?, vals.reshape(&[16])?))
        } else {
            None
        }
    } else {
        None
    };
    let topk_pair = if allow_fused_topk16 {
        precomputed_topk16.or_else(|| owned_topk.as_ref().map(|(i, v)| (i, v)))
    } else {
        None
    };
    let (top_ids, top_vals) = if let Some((ids_16, vals_16)) = topk_pair {
        if eff_k == 16 {
            (ids_16.clone(), vals_16.clone())
        } else {
            // `dflash2::topk16` emits ascending order (index 15 is largest),
            // so the top `eff_k` entries occupy `(16 - eff_k)..16`.
            let start = (16 - eff_k) as i64;
            (
                ids_16.slice(&[start], &[16])?,
                vals_16.slice(&[start], &[16])?,
            )
        }
    } else if eff_k < vocab {
        let neg_logits = logits_1d.negative()?;
        let sorted_idx = neg_logits.argpartition((eff_k - 1) as i32, Some(-1))?;
        let top_ids = sorted_idx
            .slice(&[0], &[eff_k as i64])?
            .astype(DType::Int32)?;
        let top_vals = logits_1d.take(&top_ids, 0)?;
        (top_ids, top_vals)
    } else {
        let top_ids = MxArray::arange(0.0, vocab as f64, None, Some(DType::Int32))?;
        (top_ids, logits_1d.clone())
    };

    let top_vals_f32 = if top_vals.dtype()? == DType::Float32 {
        top_vals
    } else {
        top_vals.astype(DType::Float32)?
    };
    let mut cfg_no_topk = draft_cfg;
    cfg_no_topk.top_k = None;
    let top_p = crate::sampling::sampling_distribution(&top_vals_f32, Some(cfg_no_topk))?
        .astype(DType::Float32)?;
    let raw_sum = top_p.sum(None, Some(true))?;
    let elem_valid = top_p
        .greater_equal(&scalars.zero_f32)?
        .logical_and(&top_p.less(&scalars.inf_f32)?)?;
    let all_elems_valid = elem_valid
        .logical_not()?
        .astype(DType::Int32)?
        .sum(None, Some(true))?
        .equal(&scalars.zero_i32)?;
    let sum_valid = raw_sum
        .greater(&scalars.zero_f32)?
        .logical_and(&raw_sum.less(&scalars.inf_f32)?)?;
    let valid_top = sum_valid.logical_and(&all_elems_valid)?;
    let safe_sum = valid_top.where_(&raw_sum, &scalars.one_f32)?;
    let norm_p = top_p.div(&safe_sum)?;
    let norm_sum = norm_p.sum(None, Some(true))?;
    let norm_valid = norm_sum
        .greater(&scalars.zero_f32)?
        .logical_and(&norm_sum.less(&scalars.inf_f32)?)?;
    // Defense-in-depth: also guarantee every published `top_ids` slot lies in
    // `[0, vocab)` so `-1` never reaches `DeviceSparseRows` / `put_along_axis`.
    let ids_in_range = top_ids
        .greater_equal(&scalars.zero_i32)?
        .logical_and(&top_ids.less(&scalars.vocab_i32)?)?;
    let all_ids_valid = ids_in_range
        .logical_not()?
        .astype(DType::Int32)?
        .sum(None, Some(true))?
        .equal(&scalars.zero_i32)?;
    let valid_row = valid_top
        .logical_and(&norm_valid)?
        .logical_and(&no_nan)?
        .logical_and(&all_ids_valid)?;

    use rand::RngExt;
    let u = rng.random::<f32>();
    let u_arr = MxArray::from_float32(&[u], &[1])?;
    let cdf = norm_p.cumsum(-1)?;
    let gt_i32 = cdf.greater(&u_arr)?.astype(DType::Int32)?;
    let any_gt = gt_i32.sum(None, Some(false))?.greater(&scalars.zero_i32)?;
    let raw_slot = gt_i32.argmax(0, Some(false))?;
    let fallback_slot = norm_p.argmax(0, Some(false))?;
    let slot = any_gt.where_(&raw_slot, &fallback_slot)?.reshape(&[1])?;
    let chosen_raw = top_ids.take(&slot, 0)?.astype(DType::Int32)?;
    let chosen = valid_row
        .where_(&chosen_raw, &scalars.neg_one_i32)?
        .reshape(&[1])?;
    Ok((
        chosen,
        top_ids.reshape(&[1, eff_k as i64])?,
        norm_p.reshape(&[1, eff_k as i64])?,
    ))
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn test_sparse_inline_mtp_sample(
    logits_1d: &MxArray,
    draft_cfg: crate::sampling::SamplingConfig,
    rng: &mut dyn rand::Rng,
    allow_fused_topk16: bool,
) -> Result<(MxArray, MxArray, MxArray)> {
    let vocab = logits_1d.shape_at(0)? as usize;
    let scalars = SparseSampleScalars::new(vocab)?;
    sparse_inline_mtp_sample_inner(
        logits_1d,
        None,
        draft_cfg,
        rng,
        &scalars,
        allow_fused_topk16,
    )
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
    /// given: a prefill builds its per-token views only then. Always `false`
    /// while exclusive `SsdKvPool` is active (SSD-KV turns bypass native MTP).
    pub(super) fn mtp_tracking(&self, seq: u32) -> bool {
        self.decoder.ssd_kv.is_none()
            && self
                .mtp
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
    fn run_inline_mtp_solo_step(
        &mut self,
        hidden: &MxArray,
        host_tokens: Option<&[u32]>,
        device_token: Option<&MxArray>,
        position: usize,
        cache: &mut LayerCache,
        plan: &InlineMtpLanePlan,
        rng: &mut dyn rand::Rng,
        scalars: Option<&SparseSampleScalars>,
    ) -> Result<(MxArray, MxArray, LayerCache, Option<(MxArray, MxArray)>)> {
        // Only true greedy turns (`plan.greedy`) may use the fused `lm_head_greedy`
        // argmax shortcut. Sampled turns with `MLX_MTP_DRAFT_TEMPERATURE=0`
        // (`!plan.greedy && plan.draft_greedy`) MUST flow through full logits ->
        // `sparse_inline_mtp_sample` so non-finite chosen scores emit `-1` and
        // roll back before mutating `owner.cache` / `owner.rows`.
        let use_greedy_head = plan.greedy && self.decoder.supports_lm_head_greedy();
        if use_greedy_head {
            let (next, id, draft) = if let Some(dev) = device_token {
                self.decoder
                    .draft_step_greedy_window_device(hidden, dev, position, cache)?
            } else if let Some(host) = host_tokens {
                self.decoder
                    .draft_step_greedy_window(hidden, host, position, cache)?
            } else {
                return Err(Error::from_reason("Qwen4 MTP step missing token input"));
            };
            return Ok((next, id, draft, None));
        }

        let (next, logits, draft) = if let Some(dev) = device_token {
            self.decoder
                .draft_step_window_device(hidden, dev, position, cache)?
        } else if let Some(host) = host_tokens {
            self.decoder
                .draft_step_window(hidden, host, position, cache)?
        } else {
            return Err(Error::from_reason("Qwen4 MTP step missing token input"));
        };
        let logits_row = logits.reshape(&[-1])?;
        if plan.greedy {
            let id = logits_row
                .argmax(-1, None)?
                .reshape(&[1])?
                .astype(DType::Int32)?;
            return Ok((next, id, draft, None));
        }
        let owned_sc;
        let sc = match scalars {
            Some(s) => s,
            None => {
                owned_sc = SparseSampleScalars::new(self.decoder.config.vocab_size)?;
                &owned_sc
            }
        };
        let (id, sp_ids, sp_probs) =
            sparse_inline_mtp_sample(&logits_row, None, plan.draft_cfg, rng, sc)?;
        Ok((next, id, draft, Some((sp_ids, sp_probs))))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inline_mtp_batch_step(
        &mut self,
        lanes: &mut [super::decoder::InlineMtpBatchLane<'_>],
        device_tokens: Option<&MxArray>,
        step_active: &[usize],
        plans: &[InlineMtpLanePlan],
        requests: &mut [ScheduledProposalRequest<'_>],
        active_req_indices: &[usize],
        scalars: Option<&SparseSampleScalars>,
        vocab_size: usize,
        lane_step_sparse: &mut [Vec<(MxArray, MxArray)>],
    ) -> Result<(MxArray, Vec<MxArray>, Vec<LayerCache>)> {
        // Only waves where every active lane is truly greedy (`plans[k].greedy`)
        // may use the fused `lm_head_greedy` argmax shortcut; sampled lanes with
        // `MLX_MTP_DRAFT_TEMPERATURE=0` must go through logits ->
        // `sparse_inline_mtp_sample` so non-finite logits emit `-1`.
        let all_greedy_head =
            step_active.iter().all(|&k| plans[k].greedy) && self.decoder.supports_lm_head_greedy();
        if all_greedy_head {
            let (next_cat, ids, drafts) = if let Some(dev) = device_tokens {
                self.decoder
                    .draft_step_greedy_window_batch_with_device(lanes, Some(dev))?
            } else {
                self.decoder.draft_step_greedy_window_batch(lanes)?
            };
            let mut id_parts = Vec::with_capacity(step_active.len());
            for pos in 0..step_active.len() {
                id_parts.push(ids.slice(&[pos as i64], &[pos as i64 + 1])?);
            }
            return Ok((next_cat, id_parts, drafts));
        }

        let (next_cat, logits, drafts) = self
            .decoder
            .draft_step_logits_window_batch(lanes, device_tokens)?;
        let topk_step = if vocab_size >= 16
            && step_active
                .iter()
                .any(|&k| plans[k].use_sparse && !plans[k].draft_greedy)
        {
            crate::kernels::dflash2::topk16(&logits)
        } else {
            None
        };
        let mut owned_sc: Option<SparseSampleScalars> = None;
        let mut id_parts = Vec::with_capacity(step_active.len());
        for (pos, &k) in step_active.iter().enumerate() {
            let logits_row = logits
                .slice_axis(1, pos as i64, pos as i64 + 1)?
                .reshape(&[-1])?;
            let id_k = if plans[k].greedy {
                logits_row
                    .argmax(-1, None)?
                    .reshape(&[1])?
                    .astype(DType::Int32)?
            } else {
                let row_topk = if !plans[k].draft_greedy
                    && let Some((ref b_ids, ref b_vals)) = topk_step
                {
                    Some((
                        b_ids
                            .slice(&[pos as i64, 0], &[pos as i64 + 1, 16])?
                            .reshape(&[16])?,
                        b_vals
                            .slice(&[pos as i64, 0], &[pos as i64 + 1, 16])?
                            .reshape(&[16])?,
                    ))
                } else {
                    None
                };
                let sc = match scalars {
                    Some(s) => s,
                    None => {
                        if owned_sc.is_none() {
                            owned_sc = Some(SparseSampleScalars::new(vocab_size)?);
                        }
                        owned_sc.as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 MTP missing sparse sample scalars")
                        })?
                    }
                };
                let (id_k, sp_ids, sp_probs) = sparse_inline_mtp_sample(
                    &logits_row,
                    row_topk.as_ref().map(|(i, v)| (i, v)),
                    plans[k].draft_cfg,
                    requests[active_req_indices[k]].rng,
                    sc,
                )?;
                lane_step_sparse[k].push((sp_ids, sp_probs));
                id_k
            };
            id_parts.push(id_k);
        }
        Ok((next_cat, id_parts, drafts))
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
        let target_cfg = params.sampling_config.unwrap_or_default();
        let greedy = crate::sampling::is_greedy_temperature(target_cfg.temperature.unwrap_or(1.0));
        let draft_cfg = crate::engine::mtp_decode::mtp_draft_sampling_config(target_cfg);
        let draft_greedy =
            crate::sampling::is_greedy_temperature(draft_cfg.temperature.unwrap_or(1.0));
        let inline_mtp = self.decoder.weights.inline_mtp_block.is_some();
        let neural_steps = if inline_mtp {
            cap.min(params.mtp_depth.max(1)).min(3)
        } else {
            cap.min(3)
        };
        owner.last_copy_extra = 0;
        if neural_steps == 0 {
            return Ok(empty_proposal(confidence));
        }

        let use_sparse = inline_mtp && !greedy && !confidence;
        let plan = InlineMtpLanePlan {
            greedy,
            draft_cfg,
            draft_greedy,
            use_sparse,
        };
        let copy_max_extra =
            if inline_mtp && greedy && !confidence && !params.mtp_adaptive_depth && cap > 1 {
                let lane_row_cap = super::decoder::DRAFT_VERIFY_ROWS
                    .min(super::decoder::lanes::verify_lane_max_total_rows() / wave_lanes.max(1));
                (cap - 1).min(lane_row_cap.saturating_sub(2))
            } else {
                0
            };
        let has_copy_candidate = copy_max_extra > 0
            && owner
                .copy_history
                .has_anchor_candidate(anchor, copy_max_extra);
        let can_chain = inline_mtp && !confidence && self.decoder.can_embed_tokens_device();
        let vocab_size = self.decoder.config.vocab_size;

        let had_waiting_rows = owner.rows.len() > 0;
        let mut hidden = owner.rows.as_window_with_tail(&seed)?;
        let mut tokens = Vec::with_capacity(owner.rows.len() + 1);
        tokens.extend_from_slice(&owner.rows.tokens);
        tokens.push(anchor);
        let mut position = start + 1 - tokens.len();

        let mut draft_ids = Vec::new();
        let mut draft_dists = Vec::new();
        let mut device_draft_sparse = None;
        let mut keep_probabilities = Vec::new();

        // Snapshot pre-pass `owner.cache` for clean rollback on error/cancel.
        // On GPU (`store_kv_pair`), appends write strictly beyond `draft_rows`
        // and return fresh alias handles without mutating `saved_cache`'s
        // `Arc<MxHandle>`, so rollback never corrupts committed rows and normal
        // execution performs zero COW full-KV copies.
        let saved_cache = owner.cache.clone();
        let mut active_cache = std::mem::take(&mut owner.cache);
        let mut step0_committed = false;

        let pass_result = (|| -> Result<()> {
            let scalars = if use_sparse {
                Some(SparseSampleScalars::new(vocab_size)?)
            } else {
                None
            };

            // Fast GPU-chained single-eval path: when `token_embd` is a resident
            // row bank and no `CopyHistory` candidate exists, chain all
            // `0..neural_steps` on GPU with ONE final eval and atomic commit.
            if can_chain && !has_copy_candidate {
                let mut step_ids: Vec<MxArray> = Vec::with_capacity(neural_steps);
                let mut sparse_steps: Vec<(MxArray, MxArray)> = if use_sparse {
                    Vec::with_capacity(neural_steps)
                } else {
                    Vec::new()
                };
                let mut step0_cache: Option<LayerCache> = None;
                let mut prev_id: Option<MxArray> = None;

                for i in 0..neural_steps {
                    self.decoder.check_cancelled()?;
                    let (next, id, draft, sp_opt) = if i == 0 {
                        self.run_inline_mtp_solo_step(
                            &hidden,
                            Some(&tokens),
                            None,
                            position,
                            &mut active_cache,
                            &plan,
                            rng,
                            scalars.as_ref(),
                        )?
                    } else {
                        let prev = prev_id.as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 MTP chained step missing device token")
                        })?;
                        self.run_inline_mtp_solo_step(
                            &hidden,
                            None,
                            Some(prev),
                            start + i,
                            &mut active_cache,
                            &plan,
                            rng,
                            scalars.as_ref(),
                        )?
                    };
                    if let Some(sp) = sp_opt {
                        sparse_steps.push(sp);
                    }
                    if i == 0 {
                        step0_cache = Some(active_cache);
                    }
                    active_cache = draft;
                    step_ids.push(id.clone());
                    if i + 1 < neural_steps {
                        hidden = next;
                        prev_id = Some(id);
                    }
                }

                let all_ids = concat_axis0(&step_ids)?;
                let sparse = build_device_sparse_rows(sparse_steps, vocab_size)?;
                let mut ready: Vec<&MxArray> = vec![&all_ids];
                if had_waiting_rows && let Some(ref c0) = step0_cache {
                    ready.extend(c0.arrays());
                }
                if let Some(ref sp) = sparse {
                    ready.push(&sp.ids);
                    ready.push(&sp.probs);
                }
                MxArray::eval_arrays_with_context(&ready, "qwen4::mtp::draft")?;
                let ids_host = all_ids.to_int32()?.to_vec();
                self.decoder.check_cancelled()?;
                validate_draft_ids(&ids_host, vocab_size)?;
                owner.cache = step0_cache.unwrap_or_default();
                step0_committed = true;
                owner.rows.clear();
                owner.aligned = false;
                owner.segments.clear();
                draft_ids = ids_host;
                device_draft_sparse = sparse;
                return Ok(());
            }

            // Two-phase GPU-chained path when greedy + `CopyHistory` candidate:
            // evaluate step 0 to test `CopyHistory`, short-circuit on hit, or
            // GPU-chain remaining steps `1..neural_steps` in ONE eval on miss.
            if can_chain && has_copy_candidate {
                self.decoder.check_cancelled()?;
                let (next0, id0, draft0, _) = self.run_inline_mtp_solo_step(
                    &hidden,
                    Some(&tokens),
                    None,
                    position,
                    &mut active_cache,
                    &plan,
                    rng,
                    scalars.as_ref(),
                )?;
                let mut ready0 = vec![&id0];
                if neural_steps > 1 {
                    ready0.push(&next0);
                }
                if had_waiting_rows {
                    ready0.extend(active_cache.arrays());
                }
                MxArray::eval_arrays_with_context(&ready0, "qwen4::mtp::draft")?;
                let token0_i32 = id0.item_at_int32(0)?;
                self.decoder.check_cancelled()?;
                validate_draft_ids(&[token0_i32], vocab_size)?;
                let token0 = token0_i32 as u32;
                let step0_cache = active_cache;
                active_cache = draft0;

                draft_ids.push(token0_i32);
                let extra = owner
                    .copy_history
                    .extend_from_mtp(anchor, token0, copy_max_extra);
                if !extra.is_empty() {
                    owner.cache = step0_cache;
                    step0_committed = true;
                    owner.rows.clear();
                    owner.aligned = false;
                    owner.segments.clear();
                    owner.last_copy_extra = extra.len();
                    draft_ids.extend(extra);
                    return Ok(());
                }

                if neural_steps > 1 {
                    let mut rem_ids: Vec<MxArray> = Vec::with_capacity(neural_steps - 1);
                    let mut cur_hidden = next0;
                    let mut prev_id = id0;
                    for i in 1..neural_steps {
                        self.decoder.check_cancelled()?;
                        let (next, id, draft, _) = self.run_inline_mtp_solo_step(
                            &cur_hidden,
                            None,
                            Some(&prev_id),
                            start + i,
                            &mut active_cache,
                            &plan,
                            rng,
                            scalars.as_ref(),
                        )?;
                        rem_ids.push(id.clone());
                        if i + 1 < neural_steps {
                            cur_hidden = next;
                            prev_id = id;
                            active_cache = draft;
                        }
                    }
                    let all_rem = concat_axis0(&rem_ids)?;
                    MxArray::eval_arrays_with_context(&[&all_rem], "qwen4::mtp::draft")?;
                    let rem_host = all_rem.to_int32()?.to_vec();
                    self.decoder.check_cancelled()?;
                    validate_draft_ids(&rem_host, vocab_size)?;
                    draft_ids.extend(rem_host);
                }
                owner.cache = step0_cache;
                step0_committed = true;
                owner.rows.clear();
                owner.aligned = false;
                owner.segments.clear();
                return Ok(());
            }

            // Non-chained fallback: auxiliary MTP (`!inline_mtp`), confidence
            // mode, or non-resident embedding tables.
            let mut sparse_steps: Vec<(MxArray, MxArray)> = if use_sparse {
                Vec::with_capacity(neural_steps)
            } else {
                Vec::new()
            };
            let mut step0_cache: Option<LayerCache> = None;
            let mut copy_extra_len = 0usize;
            for i in 0..neural_steps {
                self.decoder.check_cancelled()?;
                let last_step = i + 1 == neural_steps;
                let (next, id, draft, probabilities) = if inline_mtp && !confidence {
                    let (next, id, draft, sp_opt) = self.run_inline_mtp_solo_step(
                        &hidden,
                        Some(&tokens),
                        None,
                        position,
                        &mut active_cache,
                        &plan,
                        rng,
                        scalars.as_ref(),
                    )?;
                    if let Some(sp) = sp_opt {
                        sparse_steps.push(sp);
                    }
                    (next, id, draft, None)
                } else if greedy && !confidence && self.decoder.supports_lm_head_greedy() {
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
                        logits
                            .argmax(-1, None)?
                            .reshape(&[1])?
                            .astype(DType::Int32)?
                    } else {
                        let dist =
                            crate::sampling::sampling_distribution(&logits, Some(draft_cfg))?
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
                if use_sparse
                    && last_step
                    && sparse_steps.len() == 1
                    && let Some((sp_ids, sp_probs)) = sparse_steps.first()
                {
                    ready.push(sp_ids);
                    ready.push(sp_probs);
                }
                MxArray::eval_arrays_with_context(&ready, "qwen4::mtp::draft")?;
                let token_i32 = id.item_at_int32(0)?;
                validate_draft_ids(&[token_i32], vocab_size)?;
                let token = token_i32 as u32;
                if i == 0 {
                    // Retain the trusted step-0 cache and commit atomically once
                    // every draft step validates cleanly.
                    step0_cache = Some(active_cache);
                }
                active_cache = draft;
                if let Some(probabilities) = &probabilities {
                    keep_probabilities.push(probabilities.item_at_float32(token as usize)?);
                }
                draft_ids.push(token_i32);
                if i == 0 && copy_max_extra > 0 {
                    let extra = owner
                        .copy_history
                        .extend_from_mtp(anchor, token, copy_max_extra);
                    if !extra.is_empty() {
                        copy_extra_len = extra.len();
                        draft_ids.extend(extra);
                        break;
                    }
                }
                if !last_step {
                    hidden = next;
                    tokens = vec![token];
                    position = start + i + 1;
                }
            }
            if use_sparse {
                let needs_concat_eval = sparse_steps.len() > 1;
                device_draft_sparse = build_device_sparse_rows(sparse_steps, vocab_size)?;
                if needs_concat_eval && let Some(ref sp) = device_draft_sparse {
                    MxArray::eval_arrays_with_context(
                        &[&sp.ids, &sp.probs],
                        "qwen4::mtp::draft_sparse",
                    )?;
                }
            }
            owner.cache = step0_cache.unwrap_or_default();
            step0_committed = true;
            owner.rows.clear();
            // A proposal's first pass wrote rows no prefill writes: no state is
            // taken from this owner again.
            owner.aligned = false;
            owner.segments.clear();
            owner.last_copy_extra = copy_extra_len;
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
            device_draft_sparse,
            draft_dists,
            draft_sparse_dists: Vec::new(),
            keep_probabilities: confidence.then_some(keep_probabilities),
        })
    }

    /// Batched inline MTP proposal for `W = 2..=8` concurrent lanes at
    /// `depth = 1..=3`, supporting all-greedy, all-sampled (`DeviceSparseRows`),
    /// and mixed greedy+sampled waves.
    ///
    /// Partitions `max_drafts == 0` lanes out up front into empty proposals so
    /// they never force peer lanes onto serial fallback. When `token_embd` is a
    /// resident row bank and no lane has a `CopyHistory` anchor candidate,
    /// chains steps `0..max_neural_steps` on GPU with ONE single final eval and
    /// atomic rollback across all lanes. Otherwise evaluates step 0 for
    /// `CopyHistory` short-circuiting and chains (or runs) remaining steps
    /// across only the still-active lanes.
    pub fn propose_mtp_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        let wave_lanes = requests.len();
        let mut results: Vec<Option<Result<DsparkProposal>>> =
            (0..wave_lanes).map(|_| None).collect();
        let mut active_req_indices: Vec<usize> = Vec::with_capacity(wave_lanes);

        // Partition `max_drafts == 0` lanes out up front so they return empty
        // proposals without touching `owner.cache`/`owner.rows` or forcing peer
        // lanes onto serial fallback.
        for (orig_idx, req) in requests.iter().enumerate() {
            if req.max_drafts == 0 {
                let res = (|| -> Result<DsparkProposal> {
                    self.decoder.check_tree_commit_failed(req.seq_id)?;
                    let owner = self
                        .mtp
                        .owners
                        .get_mut(&req.seq_id)
                        .ok_or_else(|| Error::from_reason("Qwen4 MTP missing owner"))?;
                    if owner.hidden.is_none() {
                        return Err(Error::from_reason("Qwen4 MTP missing target HC seed"));
                    }
                    if owner.frontier == 0 {
                        return Err(Error::from_reason("Qwen4 MTP empty frontier"));
                    }
                    owner.last_copy_extra = 0;
                    Ok(empty_proposal(req.confidence))
                })();
                results[orig_idx] = Some(res);
            } else {
                active_req_indices.push(orig_idx);
            }
        }
        let finalize_results = |res: Vec<Option<Result<DsparkProposal>>>| {
            res.into_iter()
                .map(|r| {
                    r.unwrap_or_else(|| Err(Error::from_reason("Qwen4 MTP missing batch slot")))
                })
                .collect()
        };
        if active_req_indices.is_empty() {
            return finalize_results(results);
        }

        let active_n = active_req_indices.len();
        let mut total_rows = 0usize;
        let batch_eligible = active_n >= 2
            && self.decoder.weights.inline_mtp_block.is_some()
            && self.decoder.weights.mtp_banks_ready()
            && {
                let mut seen = std::collections::HashSet::with_capacity(active_n);
                active_req_indices.iter().all(|&orig_idx| {
                    let req = &requests[orig_idx];
                    let neural_steps = req.max_drafts.min(req.params.mtp_depth.max(1)).min(3);
                    let Some(owner) = self.mtp.owners.get(&req.seq_id) else {
                        return false;
                    };
                    let lane_rows = owner.rows.len().saturating_add(1);
                    total_rows = total_rows.saturating_add(lane_rows);
                    seen.insert(req.seq_id)
                        && (1..=3).contains(&neural_steps)
                        && !req.confidence
                        && owner.hidden.is_some()
                        && owner.frontier >= 1
                        && self.decoder.check_tree_commit_failed(req.seq_id).is_ok()
                }) && total_rows <= self.decoder.prefill_chunk_size
            };

        if !batch_eligible {
            for &orig_idx in &active_req_indices {
                let req = &mut requests[orig_idx];
                let res = (|| -> Result<DsparkProposal> {
                    self.decoder.check_tree_commit_failed(req.seq_id)?;
                    self.activate_paged_seq(req.seq_id)?;
                    let mut owner = self
                        .mtp
                        .owners
                        .remove(&req.seq_id)
                        .ok_or_else(|| Error::from_reason("Qwen4 MTP missing owner"))?;
                    let outcome = self.propose_mtp_owner(
                        &mut owner,
                        req.anchor,
                        req.max_drafts,
                        req.params,
                        req.rng,
                        req.confidence,
                        wave_lanes,
                    );
                    self.mtp.owners.insert(req.seq_id, owner);
                    outcome
                })();
                results[orig_idx] = Some(res);
            }
            return finalize_results(results);
        }

        let seqs: Vec<u32> = active_req_indices
            .iter()
            .map(|&idx| requests[idx].seq_id)
            .collect();
        let lane_neural_steps: Vec<usize> = active_req_indices
            .iter()
            .map(|&idx| {
                let r = &requests[idx];
                r.max_drafts.min(r.params.mtp_depth.max(1)).min(3)
            })
            .collect();
        let plans: Vec<InlineMtpLanePlan> = active_req_indices
            .iter()
            .map(|&idx| {
                let target_cfg = requests[idx].params.sampling_config.unwrap_or_default();
                let greedy =
                    crate::sampling::is_greedy_temperature(target_cfg.temperature.unwrap_or(1.0));
                let draft_cfg = crate::engine::mtp_decode::mtp_draft_sampling_config(target_cfg);
                let draft_greedy =
                    crate::sampling::is_greedy_temperature(draft_cfg.temperature.unwrap_or(1.0));
                InlineMtpLanePlan {
                    greedy,
                    draft_cfg,
                    draft_greedy,
                    use_sparse: !greedy,
                }
            })
            .collect();
        let max_neural_steps = lane_neural_steps.iter().copied().max().unwrap_or(1);
        let lane_row_cap = super::decoder::DRAFT_VERIFY_ROWS
            .min(super::decoder::lanes::verify_lane_max_total_rows() / wave_lanes.max(1));
        let lane_copy_max_extra: Vec<usize> = active_req_indices
            .iter()
            .enumerate()
            .map(|(k, &idx)| {
                let r = &requests[idx];
                if plans[k].greedy && !r.params.mtp_adaptive_depth && r.max_drafts > 1 {
                    (r.max_drafts - 1).min(lane_row_cap.saturating_sub(2))
                } else {
                    0
                }
            })
            .collect();

        // Remove all participating owners and snapshot their caches for atomic
        // rollback if forward or eval fails before commit.
        let mut owners: Vec<Owner> = Vec::with_capacity(active_n);
        let mut saved_caches: Vec<LayerCache> = Vec::with_capacity(active_n);
        let mut had_waiting: Vec<bool> = Vec::with_capacity(active_n);
        for &seq in &seqs {
            let Some(owner) = self.mtp.owners.remove(&seq) else {
                for (s, o) in seqs.iter().zip(owners) {
                    self.mtp.owners.insert(*s, o);
                }
                for &orig_idx in &active_req_indices {
                    results[orig_idx] = Some(Err(Error::from_reason("Qwen4 MTP missing owner")));
                }
                return finalize_results(results);
            };
            saved_caches.push(owner.cache.clone());
            had_waiting.push(owner.rows.len() > 0);
            owners.push(owner);
        }

        let any_copy_candidate = owners.iter().enumerate().any(|(k, owner)| {
            lane_copy_max_extra[k] > 0
                && owner.copy_history.has_anchor_candidate(
                    requests[active_req_indices[k]].anchor,
                    lane_copy_max_extra[k],
                )
        });
        let can_chain = self.decoder.can_embed_tokens_device();
        let vocab_size = self.decoder.config.vocab_size;
        let needs_sparse_scalars = plans.iter().any(|p| p.use_sparse);
        let all_step0_indices: Vec<usize> = (0..active_n).collect();

        // Path 1: Fully GPU-chained single-eval batch (`can_chain && !any_copy_candidate`).
        if can_chain && !any_copy_candidate {
            let step0_result = (|| -> Result<(
                Option<SparseSampleScalars>,
                Vec<LayerCache>,
                Vec<usize>,
                Vec<Vec<MxArray>>,
                Vec<Vec<(MxArray, MxArray)>>,
                Vec<Option<MxArray>>,
                Vec<Option<MxArray>>,
                Vec<Option<LayerCache>>,
            )> {
                self.decoder.check_cancelled()?;
                let scalars = if needs_sparse_scalars {
                    Some(SparseSampleScalars::new(vocab_size)?)
                } else {
                    None
                };
                let mut step0_caches: Vec<LayerCache> = owners
                    .iter_mut()
                    .map(|o| std::mem::take(&mut o.cache))
                    .collect();
                let mut starts = Vec::with_capacity(active_n);
                let mut batch_inputs: Vec<(MxArray, Vec<u32>, usize)> =
                    Vec::with_capacity(active_n);
                for (k, owner) in owners.iter().enumerate() {
                    let req = &requests[active_req_indices[k]];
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

                let mut lane_step_ids: Vec<Vec<MxArray>> = (0..active_n)
                    .map(|k| Vec::with_capacity(lane_neural_steps[k]))
                    .collect();
                let mut lane_step_sparse: Vec<Vec<(MxArray, MxArray)>> = (0..active_n)
                    .map(|k| {
                        if plans[k].use_sparse {
                            Vec::with_capacity(lane_neural_steps[k])
                        } else {
                            Vec::new()
                        }
                    })
                    .collect();
                let mut next_hiddens: Vec<Option<MxArray>> = (0..active_n).map(|_| None).collect();
                let mut prev_device_ids: Vec<Option<MxArray>> =
                    (0..active_n).map(|_| None).collect();
                let mut step_caches: Vec<Option<LayerCache>> =
                    (0..active_n).map(|_| None).collect();

                // Step 0 across all `active_n` lanes.
                {
                    let mut lanes: Vec<super::decoder::InlineMtpBatchLane<'_>> = batch_inputs
                        .into_iter()
                        .zip(step0_caches.iter_mut())
                        .map(|((hidden, tokens, position), cache)| {
                            super::decoder::InlineMtpBatchLane {
                                hidden,
                                tokens,
                                position,
                                cache,
                            }
                        })
                        .collect();
                    let (next_cat0, id_parts0, draft_caches0) = self.run_inline_mtp_batch_step(
                        &mut lanes,
                        None,
                        &all_step0_indices,
                        &plans,
                        requests,
                        &active_req_indices,
                        scalars.as_ref(),
                        vocab_size,
                        &mut lane_step_sparse,
                    )?;
                    for (k, (id_k, draft_cache)) in
                        id_parts0.into_iter().zip(draft_caches0).enumerate()
                    {
                        lane_step_ids[k].push(id_k.clone());
                        if 1 < lane_neural_steps[k] {
                            next_hiddens[k] =
                                Some(next_cat0.slice_axis(1, k as i64, k as i64 + 1)?);
                            prev_device_ids[k] = Some(id_k);
                            step_caches[k] = Some(draft_cache);
                        }
                    }
                }

                Ok((
                    scalars,
                    step0_caches,
                    starts,
                    lane_step_ids,
                    lane_step_sparse,
                    next_hiddens,
                    prev_device_ids,
                    step_caches,
                ))
            })();

            let (
                scalars,
                step0_caches,
                starts,
                mut lane_step_ids,
                mut lane_step_sparse,
                mut next_hiddens,
                mut prev_device_ids,
                mut step_caches,
            ) = match step0_result {
                Ok(state) => state,
                Err(error) => {
                    for (((orig_idx, seq), mut owner), saved) in active_req_indices
                        .into_iter()
                        .zip(seqs)
                        .zip(owners)
                        .zip(saved_caches)
                    {
                        owner.cache = saved;
                        owner.last_copy_extra = 0;
                        self.mtp.owners.insert(seq, owner);
                        results[orig_idx] = Some(Err(Error::from_reason(error.reason.clone())));
                    }
                    return finalize_results(results);
                }
            };

            let mut lane_errors: Vec<Option<Error>> = (0..active_n).map(|_| None).collect();

            // Steps `1..max_neural_steps`: chained on GPU with zero mid-chain
            // syncs and per-step failure isolation so shorter lanes whose graphs
            // are already complete survive a deeper step's build failure.
            for step in 1..max_neural_steps {
                let step_active: Vec<usize> = (0..active_n)
                    .filter(|&k| lane_errors[k].is_none() && step < lane_neural_steps[k])
                    .collect();
                if step_active.is_empty() {
                    break;
                }
                let step_build_res = (|| -> Result<()> {
                    self.decoder.check_cancelled()?;
                    #[cfg(any(test, feature = "test-hooks"))]
                    check_fail_batch_chain_step(step)?;
                    if step_active.len() == 1 {
                        let k = step_active[0];
                        let hidden_k = next_hiddens[k].take().ok_or_else(|| {
                            Error::from_reason("Qwen4 MTP batched step missing lane hidden")
                        })?;
                        let prev_id_k = prev_device_ids[k].take().ok_or_else(|| {
                            Error::from_reason("Qwen4 MTP batched step missing device token")
                        })?;
                        let mut cache_k = step_caches[k].take().ok_or_else(|| {
                            Error::from_reason("Qwen4 MTP batched step missing lane cache")
                        })?;
                        let (next_k, id_k, draft_k, sp_opt) = self.run_inline_mtp_solo_step(
                            &hidden_k,
                            None,
                            Some(&prev_id_k),
                            starts[k] + step,
                            &mut cache_k,
                            &plans[k],
                            requests[active_req_indices[k]].rng,
                            scalars.as_ref(),
                        )?;
                        if let Some(sp) = sp_opt {
                            lane_step_sparse[k].push(sp);
                        }
                        lane_step_ids[k].push(id_k.clone());
                        if step + 1 < lane_neural_steps[k] {
                            next_hiddens[k] = Some(next_k);
                            prev_device_ids[k] = Some(id_k);
                            step_caches[k] = Some(draft_k);
                        }
                    } else {
                        let mut sub_caches = Vec::with_capacity(step_active.len());
                        let mut sub_hiddens = Vec::with_capacity(step_active.len());
                        let mut sub_prev_ids = Vec::with_capacity(step_active.len());
                        for &k in &step_active {
                            sub_hiddens.push(next_hiddens[k].take().ok_or_else(|| {
                                Error::from_reason("Qwen4 MTP batched step missing lane hidden")
                            })?);
                            sub_prev_ids.push(prev_device_ids[k].take().ok_or_else(|| {
                                Error::from_reason("Qwen4 MTP batched step missing device token")
                            })?);
                            sub_caches.push(step_caches[k].take().ok_or_else(|| {
                                Error::from_reason("Qwen4 MTP batched step missing lane cache")
                            })?);
                        }
                        let dev_ids = concat_axis0(&sub_prev_ids)?;
                        let mut lanes: Vec<super::decoder::InlineMtpBatchLane<'_>> = sub_hiddens
                            .into_iter()
                            .zip(step_active.iter())
                            .zip(sub_caches.iter_mut())
                            .map(|((hidden, &k), cache)| super::decoder::InlineMtpBatchLane {
                                hidden,
                                tokens: vec![0],
                                position: starts[k] + step,
                                cache,
                            })
                            .collect();
                        let (next_cat, id_parts, next_drafts) = self.run_inline_mtp_batch_step(
                            &mut lanes,
                            Some(&dev_ids),
                            &step_active,
                            &plans,
                            requests,
                            &active_req_indices,
                            scalars.as_ref(),
                            vocab_size,
                            &mut lane_step_sparse,
                        )?;
                        for (pos, (&k, (id_k, next_draft))) in step_active
                            .iter()
                            .zip(id_parts.into_iter().zip(next_drafts))
                            .enumerate()
                        {
                            lane_step_ids[k].push(id_k.clone());
                            if step + 1 < lane_neural_steps[k] {
                                next_hiddens[k] =
                                    Some(next_cat.slice_axis(1, pos as i64, pos as i64 + 1)?);
                                prev_device_ids[k] = Some(id_k);
                                step_caches[k] = Some(next_draft);
                            }
                        }
                    }
                    Ok(())
                })();
                if let Err(error) = step_build_res {
                    for &k in &step_active {
                        lane_step_ids[k].clear();
                        lane_step_sparse[k].clear();
                        next_hiddens[k] = None;
                        prev_device_ids[k] = None;
                        step_caches[k] = None;
                        lane_errors[k] = Some(Error::from_reason(error.reason.clone()));
                    }
                }
            }

            // Build per-lane sparse rows independently so one lane's sparse-row
            // error never fails healthy siblings.
            let mut lane_device_sparse: Vec<Option<DeviceSparseRows>> =
                (0..active_n).map(|_| None).collect();
            for k in 0..active_n {
                if lane_errors[k].is_none() && plans[k].use_sparse {
                    let steps = std::mem::take(&mut lane_step_sparse[k]);
                    match build_device_sparse_rows(steps, vocab_size) {
                        Ok(sp) => lane_device_sparse[k] = sp,
                        Err(error) => {
                            lane_step_ids[k].clear();
                            lane_errors[k] = Some(error);
                        }
                    }
                }
            }

            // Collapse surviving lanes' draft IDs and sparse rows, then run ONE
            // single GPU eval covering only healthy lanes.
            let eval_lanes: Vec<usize> = (0..active_n)
                .filter(|&k| lane_errors[k].is_none() && !lane_step_ids[k].is_empty())
                .collect();
            let mut all_draft_ids: Vec<Vec<i32>> = (0..active_n).map(|_| Vec::new()).collect();
            if !eval_lanes.is_empty() {
                let eval_res = (|| -> Result<()> {
                    let mut counts = Vec::with_capacity(eval_lanes.len());
                    let mut flat_id_parts = Vec::new();
                    for &k in &eval_lanes {
                        counts.push((k, lane_step_ids[k].len()));
                        flat_id_parts.extend(std::mem::take(&mut lane_step_ids[k]));
                    }
                    let all_ids = concat_axis0(&flat_id_parts)?;
                    let mut ready: Vec<&MxArray> = vec![&all_ids];
                    for &k in &eval_lanes {
                        if had_waiting[k] {
                            ready.extend(step0_caches[k].arrays());
                        }
                        if let Some(ref sp) = lane_device_sparse[k] {
                            ready.push(&sp.ids);
                            ready.push(&sp.probs);
                        }
                    }
                    MxArray::eval_arrays_with_context(&ready, "qwen4::mtp::draft_batch")?;

                    let flat_ids = all_ids.to_int32()?.to_vec();
                    self.decoder.check_cancelled()?;
                    let mut cursor = 0usize;
                    for (k, count) in counts {
                        all_draft_ids[k] = flat_ids[cursor..cursor + count].to_vec();
                        cursor += count;
                    }
                    Ok(())
                })();
                if let Err(error) = eval_res {
                    for &k in &eval_lanes {
                        lane_device_sparse[k] = None;
                        lane_errors[k] = Some(Error::from_reason(error.reason.clone()));
                    }
                }
            }

            for (
                (((orig_idx, seq), mut owner), (saved, cache)),
                ((draft_ids, device_draft_sparse), err),
            ) in active_req_indices
                .into_iter()
                .zip(seqs)
                .zip(owners)
                .zip(saved_caches.into_iter().zip(step0_caches))
                .zip(
                    all_draft_ids
                        .into_iter()
                        .zip(lane_device_sparse)
                        .zip(lane_errors),
                )
            {
                let lane_err = err.or_else(|| validate_draft_ids(&draft_ids, vocab_size).err());
                if let Some(error) = lane_err {
                    owner.cache = saved;
                    owner.last_copy_extra = 0;
                    self.mtp.owners.insert(seq, owner);
                    results[orig_idx] = Some(Err(error));
                } else {
                    owner.cache = cache;
                    owner.rows.clear();
                    owner.aligned = false;
                    owner.segments.clear();
                    owner.last_copy_extra = 0;
                    self.mtp.owners.insert(seq, owner);
                    results[orig_idx] = Some(Ok(DsparkProposal {
                        draft_ids,
                        device_draft_ids: None,
                        device_draft_sparse,
                        draft_dists: Vec::new(),
                        draft_sparse_dists: Vec::new(),
                        keep_probabilities: None,
                    }));
                }
            }
            return finalize_results(results);
        }

        // Path 2: Step-0 sync batch (`any_copy_candidate || !can_chain`).
        let mut saved_caches: Vec<Option<LayerCache>> =
            saved_caches.into_iter().map(Some).collect();
        let mut staged_step0_caches: Vec<Option<LayerCache>> =
            (0..active_n).map(|_| None).collect();
        let mut lane_step0_committed = vec![false; active_n];
        let scalars = if needs_sparse_scalars {
            match SparseSampleScalars::new(vocab_size) {
                Ok(sc) => Some(sc),
                Err(error) => {
                    for ((orig_idx, seq), owner) in
                        active_req_indices.into_iter().zip(seqs).zip(owners)
                    {
                        self.mtp.owners.insert(seq, owner);
                        results[orig_idx] = Some(Err(Error::from_reason(error.reason.clone())));
                    }
                    return finalize_results(results);
                }
            }
        } else {
            None
        };

        let step0_result = (|| -> Result<(
            Vec<usize>,
            Vec<Vec<i32>>,
            Vec<Vec<(MxArray, MxArray)>>,
            Vec<bool>,
            Vec<Option<Error>>,
            Vec<u32>,
            Vec<Option<MxArray>>,
            Vec<Option<MxArray>>,
            Vec<Option<LayerCache>>,
        )> {
            self.decoder.check_cancelled()?;
            let mut active_caches: Vec<LayerCache> = owners
                .iter_mut()
                .map(|o| std::mem::take(&mut o.cache))
                .collect();
            let mut starts = Vec::with_capacity(active_n);
            let mut batch_inputs: Vec<(MxArray, Vec<u32>, usize)> = Vec::with_capacity(active_n);
            for (k, owner) in owners.iter().enumerate() {
                let req = &requests[active_req_indices[k]];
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

            let mut lane_step_sparse: Vec<Vec<(MxArray, MxArray)>> = (0..active_n)
                .map(|k| {
                    if plans[k].use_sparse {
                        Vec::with_capacity(lane_neural_steps[k])
                    } else {
                        Vec::new()
                    }
                })
                .collect();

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
                let (next_cat0, id_parts0, draft_caches0) = self.run_inline_mtp_batch_step(
                    &mut lanes,
                    None,
                    &all_step0_indices,
                    &plans,
                    requests,
                    &active_req_indices,
                    scalars.as_ref(),
                    vocab_size,
                    &mut lane_step_sparse,
                )?;
                (next_cat0, concat_axis0(&id_parts0)?, draft_caches0)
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
            for k in 0..active_n {
                if plans[k].use_sparse
                    && lane_neural_steps[k] == 1
                    && let Some((sp_ids, sp_probs)) = lane_step_sparse[k].first()
                {
                    ready0.push(sp_ids);
                    ready0.push(sp_probs);
                }
            }
            MxArray::eval_arrays_with_context(&ready0, "qwen4::mtp::draft_batch")?;
            let ids0_host = ids0.to_int32()?.to_vec();
            self.decoder.check_cancelled()?;

            let mut all_draft_ids: Vec<Vec<i32>> =
                (0..active_n).map(|_| Vec::with_capacity(7)).collect();
            let mut lane_done = vec![false; active_n];
            let mut lane_errors: Vec<Option<Error>> = (0..active_n).map(|_| None).collect();
            let mut lane_copy_extras: Vec<Vec<i32>> = vec![Vec::new(); active_n];
            let mut prev_tokens = vec![0u32; active_n];
            let mut next_hiddens: Vec<Option<MxArray>> = (0..active_n).map(|_| None).collect();
            let mut prev_device_ids: Vec<Option<MxArray>> = (0..active_n).map(|_| None).collect();
            let mut step_caches: Vec<Option<LayerCache>> = (0..active_n).map(|_| None).collect();

            // Validate every lane and prepare all fallible next-step slices
            // BEFORE committing any lane's `owner.cache` / `owner.rows`.
            for (idx, (owner, draft_cache)) in owners.iter().zip(draft_caches0).enumerate() {
                let draft1 = ids0_host[idx];
                if let Err(err) = validate_draft_ids(&[draft1], vocab_size) {
                    lane_done[idx] = true;
                    lane_errors[idx] = Some(err);
                    continue;
                }
                all_draft_ids[idx].push(draft1);
                prev_tokens[idx] = draft1 as u32;

                if lane_copy_max_extra[idx] > 0 {
                    let req = &requests[active_req_indices[idx]];
                    let extra = owner.copy_history.extend_from_mtp(
                        req.anchor,
                        draft1 as u32,
                        lane_copy_max_extra[idx],
                    );
                    if !extra.is_empty() {
                        lane_copy_extras[idx] = extra;
                        lane_done[idx] = true;
                    }
                }
                if all_draft_ids[idx].len() + lane_copy_extras[idx].len() >= lane_neural_steps[idx]
                {
                    lane_done[idx] = true;
                }
                if !lane_done[idx] {
                    next_hiddens[idx] =
                        Some(next_cat0.slice_axis(1, idx as i64, idx as i64 + 1)?);
                    if can_chain {
                        prev_device_ids[idx] =
                            Some(ids0.slice(&[idx as i64], &[idx as i64 + 1])?);
                    }
                    step_caches[idx] = Some(draft_cache);
                }
            }

            // Infallible per-lane step-0 commit / staging / rollback:
            // - Invalid lanes restore `saved_caches` and keep `owner.rows` untouched.
            // - Valid greedy lanes commit their trusted waiting rows immediately
            //   (preserving step-0 commit across later step-1+ cancel/errors).
            // - Valid sampled lanes (`!plans[idx].greedy`) stage their step-0
            //   cache and keep `saved_caches` + `owner.rows`/`aligned`/`segments`
            //   untouched until ALL draft steps `0..depth` validate cleanly.
            for (idx, (owner, cache)) in owners.iter_mut().zip(active_caches).enumerate() {
                if lane_errors[idx].is_some() {
                    if let Some(saved) = saved_caches[idx].take() {
                        owner.cache = saved;
                    }
                    owner.last_copy_extra = 0;
                    lane_step_sparse[idx].clear();
                } else if plans[idx].greedy {
                    owner.cache = cache;
                    owner.rows.clear();
                    owner.aligned = false;
                    owner.segments.clear();
                    let extra = std::mem::take(&mut lane_copy_extras[idx]);
                    owner.last_copy_extra = extra.len();
                    all_draft_ids[idx].extend(extra);
                    lane_step0_committed[idx] = true;
                } else {
                    staged_step0_caches[idx] = Some(cache);
                }
            }

            Ok((
                starts,
                all_draft_ids,
                lane_step_sparse,
                lane_done,
                lane_errors,
                prev_tokens,
                next_hiddens,
                prev_device_ids,
                step_caches,
            ))
        })();

        let (
            starts,
            mut all_draft_ids,
            mut lane_step_sparse,
            mut lane_done,
            mut lane_errors,
            mut prev_tokens,
            mut next_hiddens,
            mut prev_device_ids,
            mut step_caches,
        ) = match step0_result {
            Ok(state) => state,
            Err(error) => {
                for ((((orig_idx, seq), mut owner), saved), committed) in active_req_indices
                    .into_iter()
                    .zip(seqs)
                    .zip(owners)
                    .zip(saved_caches)
                    .zip(lane_step0_committed)
                {
                    if !committed && let Some(saved) = saved {
                        owner.cache = saved;
                    }
                    owner.last_copy_extra = 0;
                    self.mtp.owners.insert(seq, owner);
                    results[orig_idx] = Some(Err(Error::from_reason(error.reason.clone())));
                }
                return finalize_results(results);
            }
        };

        let mut lane_device_sparse: Vec<Option<DeviceSparseRows>> =
            (0..active_n).map(|_| None).collect();

        if can_chain {
            let rem_participants: Vec<usize> = (0..active_n)
                .filter(|&j| {
                    !lane_done[j]
                        && lane_errors[j].is_none()
                        && all_draft_ids[j].len() < lane_neural_steps[j]
                })
                .collect();
            if !rem_participants.is_empty() {
                let mut rem_step_ids: Vec<Vec<MxArray>> = (0..active_n)
                    .map(|_| Vec::with_capacity(max_neural_steps.saturating_sub(1)))
                    .collect();

                // Build steps `1..max_neural_steps` with per-step failure
                // isolation: if step `s` fails to build (e.g. only for deeper
                // lanes in `active_indices`), shorter lanes whose graphs
                // `1..lane_neural_steps[j]` are already complete survive and
                // proceed to eval/validation/commit.
                for step in 1..max_neural_steps {
                    let active_indices: Vec<usize> = rem_participants
                        .iter()
                        .copied()
                        .filter(|&j| lane_errors[j].is_none() && step < lane_neural_steps[j])
                        .collect();
                    if active_indices.is_empty() {
                        break;
                    }
                    let step_build_res = (|| -> Result<()> {
                        self.decoder.check_cancelled()?;
                        #[cfg(any(test, feature = "test-hooks"))]
                        check_fail_batch_chain_step(step)?;
                        if active_indices.len() == 1 {
                            let j = active_indices[0];
                            let hidden_j = next_hiddens[j].take().ok_or_else(|| {
                                Error::from_reason("Qwen4 MTP batched step missing lane hidden")
                            })?;
                            let prev_id_j = prev_device_ids[j].take().ok_or_else(|| {
                                Error::from_reason("Qwen4 MTP batched step missing device token")
                            })?;
                            let mut cache_j = step_caches[j].take().ok_or_else(|| {
                                Error::from_reason("Qwen4 MTP batched step missing lane cache")
                            })?;
                            let (next_j, id_j, draft_j, sp_opt) = self.run_inline_mtp_solo_step(
                                &hidden_j,
                                None,
                                Some(&prev_id_j),
                                starts[j] + step,
                                &mut cache_j,
                                &plans[j],
                                requests[active_req_indices[j]].rng,
                                scalars.as_ref(),
                            )?;
                            if let Some(sp) = sp_opt {
                                lane_step_sparse[j].push(sp);
                            }
                            rem_step_ids[j].push(id_j.clone());
                            if step + 1 < lane_neural_steps[j] {
                                next_hiddens[j] = Some(next_j);
                                prev_device_ids[j] = Some(id_j);
                                step_caches[j] = Some(draft_j);
                            }
                        } else {
                            let mut sub_caches = Vec::with_capacity(active_indices.len());
                            let mut sub_hiddens = Vec::with_capacity(active_indices.len());
                            let mut sub_prev_ids = Vec::with_capacity(active_indices.len());
                            for &j in &active_indices {
                                sub_hiddens.push(next_hiddens[j].take().ok_or_else(|| {
                                    Error::from_reason("Qwen4 MTP batched step missing lane hidden")
                                })?);
                                sub_prev_ids.push(prev_device_ids[j].take().ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 MTP batched step missing device token",
                                    )
                                })?);
                                sub_caches.push(step_caches[j].take().ok_or_else(|| {
                                    Error::from_reason("Qwen4 MTP batched step missing lane cache")
                                })?);
                            }
                            let dev_ids = concat_axis0(&sub_prev_ids)?;
                            let mut lanes: Vec<super::decoder::InlineMtpBatchLane<'_>> =
                                sub_hiddens
                                    .into_iter()
                                    .zip(active_indices.iter())
                                    .zip(sub_caches.iter_mut())
                                    .map(|((hidden, &j), cache)| {
                                        super::decoder::InlineMtpBatchLane {
                                            hidden,
                                            tokens: vec![0],
                                            position: starts[j] + step,
                                            cache,
                                        }
                                    })
                                    .collect();
                            let (next_cat, id_parts, next_drafts) = self
                                .run_inline_mtp_batch_step(
                                    &mut lanes,
                                    Some(&dev_ids),
                                    &active_indices,
                                    &plans,
                                    requests,
                                    &active_req_indices,
                                    scalars.as_ref(),
                                    vocab_size,
                                    &mut lane_step_sparse,
                                )?;
                            for (pos, (&j, (id_j, next_draft))) in active_indices
                                .iter()
                                .zip(id_parts.into_iter().zip(next_drafts))
                                .enumerate()
                            {
                                rem_step_ids[j].push(id_j.clone());
                                if step + 1 < lane_neural_steps[j] {
                                    next_hiddens[j] =
                                        Some(next_cat.slice_axis(1, pos as i64, pos as i64 + 1)?);
                                    prev_device_ids[j] = Some(id_j);
                                    step_caches[j] = Some(next_draft);
                                }
                            }
                        }
                        Ok(())
                    })();
                    if let Err(error) = step_build_res {
                        for &j in &active_indices {
                            owners[j].last_copy_extra = 0;
                            rem_step_ids[j].clear();
                            lane_step_sparse[j].clear();
                            lane_device_sparse[j] = None;
                            next_hiddens[j] = None;
                            prev_device_ids[j] = None;
                            step_caches[j] = None;
                            lane_errors[j] = Some(Error::from_reason(error.reason.clone()));
                        }
                    }
                }

                // Build per-lane sparse rows independently so one lane's sparse-row
                // error never fails healthy siblings.
                for &j in &rem_participants {
                    if lane_errors[j].is_none() && plans[j].use_sparse {
                        let steps = std::mem::take(&mut lane_step_sparse[j]);
                        match build_device_sparse_rows(steps, vocab_size) {
                            Ok(sp) => lane_device_sparse[j] = sp,
                            Err(error) => {
                                owners[j].last_copy_extra = 0;
                                rem_step_ids[j].clear();
                                lane_device_sparse[j] = None;
                                lane_errors[j] = Some(error);
                            }
                        }
                    }
                }

                let eval_participants: Vec<usize> = rem_participants
                    .iter()
                    .copied()
                    .filter(|&j| lane_errors[j].is_none() && !rem_step_ids[j].is_empty())
                    .collect();
                if !eval_participants.is_empty() {
                    let eval_res = (|| -> Result<()> {
                        let mut counts = Vec::with_capacity(eval_participants.len());
                        let mut flat_parts = Vec::new();
                        for &j in &eval_participants {
                            counts.push((j, rem_step_ids[j].len()));
                            flat_parts.extend(std::mem::take(&mut rem_step_ids[j]));
                        }
                        let all_rem = concat_axis0(&flat_parts)?;
                        let mut ready: Vec<&MxArray> = vec![&all_rem];
                        for &j in &eval_participants {
                            if let Some(ref sp) = lane_device_sparse[j] {
                                ready.push(&sp.ids);
                                ready.push(&sp.probs);
                            }
                        }
                        MxArray::eval_arrays_with_context(&ready, "qwen4::mtp::draft_batch")?;
                        let flat_vals = all_rem.to_int32()?.to_vec();
                        self.decoder.check_cancelled()?;
                        let mut cursor = 0usize;
                        for (j, count) in counts {
                            let lane_rem = &flat_vals[cursor..cursor + count];
                            cursor += count;
                            if let Err(error) = validate_draft_ids(lane_rem, vocab_size) {
                                owners[j].last_copy_extra = 0;
                                lane_device_sparse[j] = None;
                                lane_errors[j] = Some(error);
                            } else {
                                all_draft_ids[j].extend_from_slice(lane_rem);
                            }
                        }
                        Ok(())
                    })();
                    if let Err(error) = eval_res {
                        for &j in &eval_participants {
                            owners[j].last_copy_extra = 0;
                            lane_device_sparse[j] = None;
                            lane_errors[j] = Some(Error::from_reason(error.reason.clone()));
                        }
                    }
                }
            }
            for j in 0..active_n {
                if lane_errors[j].is_none()
                    && plans[j].use_sparse
                    && lane_device_sparse[j].is_none()
                {
                    let steps = std::mem::take(&mut lane_step_sparse[j]);
                    match build_device_sparse_rows(steps, vocab_size) {
                        Ok(sp) => lane_device_sparse[j] = sp,
                        Err(error) => lane_errors[j] = Some(error),
                    }
                }
            }
        } else {
            for step in 1..max_neural_steps {
                let active_indices: Vec<usize> = (0..active_n)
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
                        let (next_j, id_j, draft_j, sp_opt) = self.run_inline_mtp_solo_step(
                            &hidden_j,
                            Some(&[prev_tokens[j]]),
                            None,
                            starts[j] + step,
                            &mut cache_j,
                            &plans[j],
                            requests[active_req_indices[j]].rng,
                            scalars.as_ref(),
                        )?;
                        if let Some(sp) = sp_opt {
                            lane_step_sparse[j].push(sp);
                        }
                        let mut ready = vec![&id_j];
                        if any_need_more {
                            ready.push(&next_j);
                        }
                        MxArray::eval_arrays_with_context(&ready, "qwen4::mtp::draft")?;
                        let tok = id_j.item_at_int32(0)?;
                        self.decoder.check_cancelled()?;
                        if let Err(error) = validate_draft_ids(&[tok], vocab_size) {
                            owners[j].last_copy_extra = 0;
                            lane_step_sparse[j].clear();
                            lane_done[j] = true;
                            lane_errors[j] = Some(error);
                        } else {
                            all_draft_ids[j].push(tok);
                            prev_tokens[j] = tok as u32;
                            if all_draft_ids[j].len() >= lane_neural_steps[j] {
                                lane_done[j] = true;
                            } else {
                                next_hiddens[j] = Some(next_j);
                                step_caches[j] = Some(draft_j);
                            }
                        }
                    } else {
                        let mut sub_caches: Vec<LayerCache> =
                            Vec::with_capacity(active_indices.len());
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
                        let (next_cat, id_parts, next_drafts) = self.run_inline_mtp_batch_step(
                            &mut lanes,
                            None,
                            &active_indices,
                            &plans,
                            requests,
                            &active_req_indices,
                            scalars.as_ref(),
                            vocab_size,
                            &mut lane_step_sparse,
                        )?;
                        let ids = concat_axis0(&id_parts)?;
                        let mut ready: Vec<&MxArray> = vec![&ids];
                        if any_need_more {
                            ready.push(&next_cat);
                        }
                        MxArray::eval_arrays_with_context(&ready, "qwen4::mtp::draft_batch")?;
                        let step_ids = ids.to_int32()?.to_vec();
                        self.decoder.check_cancelled()?;
                        for (pos, (&j, next_draft)) in
                            active_indices.iter().zip(next_drafts).enumerate()
                        {
                            let tok = step_ids[pos];
                            if let Err(error) = validate_draft_ids(&[tok], vocab_size) {
                                owners[j].last_copy_extra = 0;
                                lane_step_sparse[j].clear();
                                lane_done[j] = true;
                                lane_errors[j] = Some(error);
                                continue;
                            }
                            all_draft_ids[j].push(tok);
                            prev_tokens[j] = tok as u32;
                            if all_draft_ids[j].len() >= lane_neural_steps[j] {
                                lane_done[j] = true;
                            } else {
                                next_hiddens[j] =
                                    Some(next_cat.slice_axis(1, pos as i64, pos as i64 + 1)?);
                                step_caches[j] = Some(next_draft);
                            }
                        }
                    }
                    Ok(())
                })();

                if let Err(error) = step_res {
                    for &j in &active_indices {
                        if lane_errors[j].is_none() {
                            owners[j].last_copy_extra = 0;
                            lane_step_sparse[j].clear();
                            lane_errors[j] = Some(Error::from_reason(error.reason.clone()));
                        }
                    }
                    break;
                }
            }

            let mut sparse_to_eval_lanes = Vec::new();
            for j in 0..active_n {
                if lane_errors[j].is_none() && plans[j].use_sparse {
                    let needs_eval = lane_step_sparse[j].len() > 1;
                    let steps = std::mem::take(&mut lane_step_sparse[j]);
                    match build_device_sparse_rows(steps, vocab_size) {
                        Ok(sp) => {
                            lane_device_sparse[j] = sp;
                            if needs_eval {
                                sparse_to_eval_lanes.push(j);
                            }
                        }
                        Err(error) => lane_errors[j] = Some(error),
                    }
                }
            }
            if !sparse_to_eval_lanes.is_empty() {
                let mut eval_refs: Vec<&MxArray> =
                    Vec::with_capacity(sparse_to_eval_lanes.len() * 2);
                for &j in &sparse_to_eval_lanes {
                    if let Some(ref sp) = lane_device_sparse[j] {
                        eval_refs.push(&sp.ids);
                        eval_refs.push(&sp.probs);
                    }
                }
                let sparse_eval_res =
                    MxArray::eval_arrays_with_context(&eval_refs, "qwen4::mtp::draft_batch_sparse")
                        .and_then(|()| self.decoder.check_cancelled());
                if let Err(error) = sparse_eval_res {
                    for &j in &sparse_to_eval_lanes {
                        lane_device_sparse[j] = None;
                        lane_errors[j] = Some(Error::from_reason(error.reason.clone()));
                    }
                }
            }
        }

        for (
            (((orig_idx, seq), mut owner), (saved, (staged, committed))),
            ((draft_ids, device_draft_sparse), err),
        ) in active_req_indices
            .into_iter()
            .zip(seqs)
            .zip(owners)
            .zip(
                saved_caches
                    .into_iter()
                    .zip(staged_step0_caches.into_iter().zip(lane_step0_committed)),
            )
            .zip(
                all_draft_ids
                    .into_iter()
                    .zip(lane_device_sparse)
                    .zip(lane_errors),
            )
        {
            let outcome = match err {
                None => {
                    if !committed && let Some(staged_cache) = staged {
                        owner.cache = staged_cache;
                        owner.rows.clear();
                        owner.aligned = false;
                        owner.segments.clear();
                        owner.last_copy_extra = 0;
                    }
                    Ok(DsparkProposal {
                        draft_ids,
                        device_draft_ids: None,
                        device_draft_sparse,
                        draft_dists: Vec::new(),
                        draft_sparse_dists: Vec::new(),
                        keep_probabilities: None,
                    })
                }
                Some(error) => {
                    if !committed {
                        if let Some(saved_cache) = saved {
                            owner.cache = saved_cache;
                        }
                        owner.last_copy_extra = 0;
                    }
                    Err(error)
                }
            };
            self.mtp.owners.insert(seq, owner);
            results[orig_idx] = Some(outcome);
        }
        finalize_results(results)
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
        self.mtp.pending_wave_start_fault_epoch = self.decoder.paged.as_ref().map_or(
            0,
            crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::gpu_sync_fault_epoch,
        );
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
            && (self.decoder.weights.plan.direct || self.decoder.ssd_kv.is_some())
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
                                gdn_in_place_mutated: false,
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
            && (rows.len() == 1
                || self.decoder.weights.plan.direct
                || self.decoder.ssd_kv.is_some())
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
            let init_pending_gdn_counts: Vec<usize> =
                vlanes.iter().map(|l| l.state.pending_gdn_count()).collect();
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
                        let gdn_in_place_mutated =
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
                                gdn_in_place_mutated,
                                verify_failed_reason: None,
                            },
                        );
                        if gdn_in_place_mutated {
                            self.mtp.pending_wave_needs_checked_sync = true;
                        }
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
        //
        // Safety invariants across serial rows:
        // 1. Before entering row `k > 0`, if any earlier row donated GDN in-place
        //    (`needs_checked_wave_sync()`), run checked GPU stream completion
        //    BEFORE `activate_paged_seq` / `verify_lanes` can execute any
        //    unchecked stream drain that would swallow Metal's one-shot error.
        // 2. If ANY step fails (checked sync, `activate_paged_seq`, `verify_lanes`,
        //    missing ticket, or `concatenate_many`), close and roll back EVERY
        //    earlier opened row so no pending ticket leaks open in `self.mtp.pending`.
        for row in rows {
            self.validate_verify_row(row)?;
        }
        self.note_verify_wave_start(rows.len(), total_rows, max_ctx_len);
        let mut logits = Vec::with_capacity(rows.len());
        let mut opened_seqs: Vec<(u32, bool)> = Vec::with_capacity(rows.len());
        for row in rows {
            if self.mtp.needs_checked_wave_sync() {
                if let Some(gpu_err) = self.mtp.sync_open_wave_checked(
                    self.decoder.paged.as_mut(),
                    "qwen4::mtp::serial_verify_eval",
                    "qwen4::mtp::serial_verify_sync",
                ) {
                    self.abort_opened_serial_verify_rows(&opened_seqs, Some(gpu_err.clone()));
                    return Err(Error::from_reason(gpu_err));
                }
                for (_, gpu_verified_clean) in &mut opened_seqs {
                    *gpu_verified_clean = true;
                }
            }
            if capture_taps {
                let earlier = self.decoder.take_hidden_taps();
                if !earlier.is_empty() {
                    self.record_earlier_draft_taps(row.seq_id, earlier);
                }
            }
            if let Err(error) = self.activate_paged_seq(row.seq_id) {
                self.abort_opened_serial_verify_rows(&opened_seqs, None);
                return Err(error);
            }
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
                    let Some(mut ticket) = lane.ticket else {
                        self.rows.insert(lane.seq, lane.state);
                        if let Some(adapter) = self.decoder.paged.as_mut() {
                            adapter.discard_pending_pool_writes();
                            if adapter.activate_request(row.seq_id).is_ok() {
                                let _ = adapter.rollback_last_tokens(row.tokens.len() as u32);
                            }
                        }
                        self.mtp.release(row.seq_id);
                        self.abort_opened_serial_verify_rows(&opened_seqs, None);
                        return Err(Error::from_reason(
                            "Qwen4 verify_lanes did not produce a lane ticket",
                        ));
                    };
                    let gdn_in_place_mutated = lane.state.pending_gdn_count() < init_pending_cnt;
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
                            gdn_in_place_mutated,
                            verify_failed_reason: None,
                        },
                    );
                    if gdn_in_place_mutated {
                        self.mtp.pending_wave_needs_checked_sync = true;
                    }
                    opened_seqs.push((row.seq_id, !gdn_in_place_mutated));
                    logits.push(batch_logits);
                }
                Err(error) => {
                    let lane = vlanes.remove(0);
                    self.rows.insert(lane.seq, lane.state);
                    self.mtp.release(row.seq_id);
                    self.abort_opened_serial_verify_rows(&opened_seqs, None);
                    return Err(error);
                }
            }
        }
        if logits.len() == 1 {
            Ok(logits.remove(0))
        } else {
            match MxArray::concatenate_many(logits.iter().collect(), Some(0)) {
                Ok(combined) => Ok(combined),
                Err(error) => {
                    self.abort_opened_serial_verify_rows(&opened_seqs, None);
                    Err(error)
                }
            }
        }
    }

    fn abort_opened_serial_verify_rows(
        &mut self,
        opened_seqs: &[(u32, bool)],
        mut gpu_fault_reason: Option<String>,
    ) {
        if gpu_fault_reason.is_none() && self.mtp.needs_checked_wave_sync() {
            gpu_fault_reason = self.mtp.sync_open_wave_checked(
                self.decoder.paged.as_mut(),
                "qwen4::mtp::serial_verify_abort_eval",
                "qwen4::mtp::serial_verify_abort_sync",
            );
        }
        if gpu_fault_reason.is_some() {
            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                "qwen4::mtp::serial_verify_abort_drain",
            );
        } else if !opened_seqs.is_empty() {
            crate::array::synchronize();
        }
        if let Some(adapter) = self.decoder.paged.as_mut() {
            adapter.discard_pending_pool_writes();
        }
        for &(prev_seq, gpu_verified_clean) in opened_seqs {
            let Some(pending) = self.mtp.remove_pending(prev_seq) else {
                continue;
            };
            let tokens_len = pending.tokens.len();
            let should_quarantine =
                pending.gdn_in_place_mutated && !gpu_verified_clean && gpu_fault_reason.is_some();
            drop(pending);
            if self.activate_paged_seq(prev_seq).is_ok() {
                if let Some(adapter) = self.decoder.paged.as_mut() {
                    let _ = adapter.rollback_last_tokens(tokens_len as u32);
                }
                if should_quarantine {
                    self.decoder.clear_active_gdn_caches();
                    let reason = format!(
                        "verify_mtp serial fallback rollback after failed GDN wave: {}",
                        gpu_fault_reason.as_deref().unwrap_or("GPU sync fault")
                    );
                    self.decoder.mark_tree_commit_failed(prev_seq, reason);
                }
                self.sync_saved_history_from_decoder();
            } else {
                if let Some(adapter) = self.decoder.paged.as_mut()
                    && adapter.activate_request(prev_seq).is_ok()
                {
                    let _ = adapter.rollback_last_tokens(tokens_len as u32);
                }
                if should_quarantine {
                    if let Some(state) = self.rows.get_mut(&prev_seq) {
                        state.clear_gdn_caches();
                    }
                    let reason = format!(
                        "verify_mtp serial fallback rollback after failed GDN wave: {}",
                        gpu_fault_reason.as_deref().unwrap_or("GPU sync fault")
                    );
                    self.decoder.mark_tree_commit_failed(prev_seq, reason);
                }
            }
        }
        self.clear_pending_verify();
    }
    pub(super) fn note_mtp_verify_failed(&mut self, seq_ids: &[u32], reason: &str) {
        let mut matched_any = false;
        for &seq_id in seq_ids {
            self.reset_lane_last_full_accept(seq_id);
            if let Some(pending) = self.mtp.pending.get_mut(&seq_id) {
                matched_any = true;
                if pending.verify_failed_reason.is_none() {
                    pending.verify_failed_reason = Some(reason.to_string());
                }
            }
        }
        if matched_any && self.mtp.pending_wave_failed_reason.is_none() {
            self.mtp.pending_wave_failed_reason = Some(reason.to_string());
        }
    }

    pub(super) fn sync_open_mtp_wave_before_drain(
        &mut self,
        eval_context: &str,
        sync_context: &str,
    ) {
        if self.mtp.needs_checked_wave_sync() {
            let err = self.mtp.sync_open_wave_checked(
                self.decoder.paged.as_mut(),
                eval_context,
                sync_context,
            );
            if err.is_some() {
                self.clear_pending_verify();
            }
        }
    }

    pub fn commit_mtp(&mut self, rows: &[ScheduledVerifyCommit]) -> Result<Vec<Result<()>>> {
        // Close the verify wave timer BEFORE the per-row commit loop so
        // `prepare_commit`, `cell_from_prepared_commit`, `rollback_last_tokens`,
        // and Design-B BF16 decode checkpointing are NEVER attributed to
        // `verify_ms[L][T]`.
        let any_valid_keep = (self.decoder.paged.is_some() || self.decoder.ssd_kv.is_some())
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
        // Check wave-wide in-place GDN mutation across the entire open wave
        // (not just `rows`), so a partial commit of an untouched peer lane
        // cannot bypass checked GPU stream completion for a faulted Metal wave.
        let wave_needs_sync = self.mtp.needs_checked_wave_sync();
        let existing_wave_err = self.mtp.latched_wave_failed_reason();
        if !wave_needs_sync && existing_wave_err.is_none() {
            if any_valid_available {
                self.note_verify_wave_complete();
            } else if !any_valid_keep {
                // Empty/invalid commit or all-zero rollback after eval error: drop
                // pending timer without poisoning `verify_ms`.
                self.clear_pending_verify();
            }
        }
        let mut results = Vec::with_capacity(rows.len());
        let mut committed_taps = Vec::new();
        let mut synced = false;
        let mut any_checkpoint_queued = false;
        // Retain the first GPU completion / readback failure observed for this
        // wave BEFORE applying any row ticket: either latched on the open wave /
        // reported by the scheduler via `note_mtp_verify_failed` or a peer's
        // `release_scheduled_cache`, or detected up-front via checked GPU
        // stream completion whenever ANY lane in the open wave mutated GDN
        // state in-place (regardless of `row.keep`, partial-commit subset/order,
        // or whether output logits are already marked available).
        let wave_completion_err: Option<String> = if wave_needs_sync {
            let err = self.mtp.sync_open_wave_checked(
                self.decoder.paged.as_mut(),
                "qwen4::mtp::commit_mutated_eval",
                "qwen4::mtp::commit_mutated_sync",
            );
            synced = true;
            if err.is_some() {
                self.clear_pending_verify();
            } else if any_valid_keep {
                self.note_verify_wave_complete();
            } else {
                self.clear_pending_verify();
            }
            err
        } else {
            if let Some(ref err) = existing_wave_err {
                self.mtp.latch_wave_failed_reason(err);
                crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                    "qwen4::mtp::commit_mutated_drain",
                );
                synced = true;
                self.clear_pending_verify();
            }
            existing_wave_err
        };
        let direct_identity_ready = self
            .decoder
            .weights
            .direct_identity_ready(self.decoder.config.num_hidden_layers);
        for row in rows {
            results.push((|| {
                // Phase 1: validate pending transaction & `row.keep` BEFORE
                // removing `pending`, rolling back paged KV, or mutating decoder.
                let (base_pos, tokens_len, needs_sync, gdn_in_place_mutated, row_verify_failed) = {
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
                        pending.base_pos,
                        pending.tokens.len(),
                        needs_sync,
                        pending.gdn_in_place_mutated,
                        pending.verify_failed_reason.clone(),
                    )
                };
                if self.decoder.paged.is_none() && self.decoder.ssd_kv.is_none() {
                    return Err(Error::from_reason(
                        "Qwen4 verifier commit has no paged cache",
                    ));
                }
                // Any 1D MTP/DFlash2 verify wave (commit or rollback) invalidates
                // the previous solo-tree full-accept gate for Chain-32.
                self.reset_lane_last_full_accept(row.seq_id);
                // Rollback safety: if this wave failed GPU readback/completion
                // (reported by scheduler or detected up-front above), quarantine
                // every in-place GDN-mutated lane before applying any ticket.
                if gdn_in_place_mutated {
                    if let Some(err_reason) =
                        row_verify_failed.or_else(|| wave_completion_err.clone())
                    {
                        if !synced {
                            crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                                "qwen4::mtp::commit_mutated_drain",
                            );
                            synced = true;
                        }
                        let _ = self.activate_paged_seq(row.seq_id);
                        if let Some(adapter) = self.decoder.paged.as_mut() {
                            let _ = adapter.rollback_last_tokens(tokens_len as u32);
                        } else if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                            let _ = ssd_kv.rollback_seq_to_len(row.seq_id, base_pos);
                            self.decoder.clear_ssd_kv_prefetch_for_seq(row.seq_id);
                        }
                        self.mtp.remove_pending(row.seq_id);
                        self.decoder.clear_active_gdn_caches();
                        self.sync_saved_history_from_decoder();
                        let reason =
                            format!("commit_mtp rollback after failed GDN wave: {err_reason}");
                        self.decoder
                            .mark_tree_commit_failed(row.seq_id, reason.clone());
                        return Err(Error::from_reason(reason));
                    }
                } else if let Some(err_reason) =
                    row_verify_failed.or_else(|| wave_completion_err.clone())
                {
                    // Non-mutated peer lane (for ANY `keep`, including `keep == 0`)
                    // in a wave whose own verify failed or whose GPU stream
                    // completion failed: never call `prepare_commit` or apply
                    // tensors from a faulted wave, roll back KV tokens cleanly,
                    // and preserve the untouched lane's pre-wave caches without
                    // quarantining it.
                    if !synced {
                        crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                            "qwen4::mtp::commit_mutated_drain",
                        );
                        synced = true;
                    }
                    let _ = self.activate_paged_seq(row.seq_id);
                    if let Some(adapter) = self.decoder.paged.as_mut() {
                        let _ = adapter.rollback_last_tokens(tokens_len as u32);
                    } else if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                        let _ = ssd_kv.rollback_seq_to_len(row.seq_id, base_pos);
                        self.decoder.clear_ssd_kv_prefetch_for_seq(row.seq_id);
                    }
                    if let Some(pending) = self.mtp.remove_pending(row.seq_id)
                        && let PendingTarget::SingleStep { base, .. } = pending.target
                    {
                        self.decoder.restore_state(*base);
                    }
                    self.sync_saved_history_from_decoder();
                    let reason = format!("commit_mtp rollback after failed GPU wave: {err_reason}");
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
                let metal_int8_ckpt = self.metal_int8_decode_prefix_enabled();
                let mut boundary_capture: Option<(usize, super::prefix_state::Cell)> = None;
                let boundary_plan: Option<(usize, usize)> =
                    if row.keep > 0 && self.decode_checkpoint_enabled() {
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
                    self.preflight_bf16_decode_checkpoint_inner(row.seq_id, boundary, true)
                });
                let mut phase2_boundary_err: Option<Error> = None;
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
                            if metal_int8_ckpt {
                                match ticket
                                    .prepare_commit(
                                        &self.decoder.caches,
                                        keep_b,
                                        &self.decoder.config,
                                    )
                                    .and_then(|prep_b| {
                                        self.decoder.cell_from_prepared_commit_with_flush(
                                            prep_b, grid, false,
                                        )
                                    }) {
                                    Ok(Some(cell)) => {
                                        boundary_capture = Some((boundary, cell));
                                    }
                                    Ok(None) => {}
                                    Err(err) => {
                                        phase2_boundary_err = Some(err);
                                    }
                                }
                            } else if let Ok(prep_b) = ticket.prepare_commit(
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
                        if phase2_boundary_err.is_some() {
                            None
                        } else {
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
                    }
                };
                if let Some(err) = phase2_boundary_err {
                    if let Some(adapter) = self.decoder.paged.as_mut() {
                        let _ = adapter.rollback_last_tokens(tokens_len as u32);
                    } else if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                        let _ = ssd_kv.rollback_seq_to_len(row.seq_id, base_pos);
                        self.decoder.clear_ssd_kv_prefetch_for_seq(row.seq_id);
                    }
                    self.mtp.remove_pending(row.seq_id);
                    if gdn_in_place_mutated {
                        self.decoder.clear_active_gdn_caches();
                        self.decoder
                            .mark_tree_commit_failed(row.seq_id, err.reason.clone());
                    }
                    self.sync_saved_history_from_decoder();
                    return Err(err);
                }

                // Phase 3: roll back rejected paged / SSD KV tokens BEFORE removing
                // `pending` or mutating `self.decoder`.
                if let Some(adapter) = self.decoder.paged.as_mut() {
                    adapter
                        .rollback_last_tokens((tokens_len - row.keep) as u32)
                        .map_err(Error::from_reason)?;
                } else if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                    let _ = ssd_kv
                        .confirm_submitted_gpu_completed_checked("qwen4::mtp::commit_ssd_kv")?;
                    if row.keep == tokens_len {
                        ssd_kv.check_writer_health()?;
                    } else {
                        ssd_kv.rollback_seq_to_len(row.seq_id, base_pos + row.keep)?;
                    }
                    self.decoder.note_ssd_kv_accepted_rows_for(row.seq_id, row.keep);
                } else {
                    return Err(Error::from_reason(
                        "Qwen4 verifier commit has no paged cache",
                    ));
                }

                // Phase 4: infallible commit point — remove `pending`, apply
                // state in-place, and update `saved_history`.
                let pending = self.mtp.remove_pending(row.seq_id).ok_or_else(|| {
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
                    if metal_int8_ckpt {
                        let before_cp = self
                            .prefix_states
                            .decode_tracks
                            .get(&row.seq_id)
                            .and_then(|t| t.checkpoint);
                        if let Err(err) = self.store_bf16_decode_checkpoint_checked_inner(
                            row.seq_id, boundary, cell, true,
                        ) {
                            crate::array::synchronize();
                            self.decoder
                                .mark_tree_commit_failed(row.seq_id, err.reason.clone());
                            return Err(err);
                        }
                        let after_cp = self
                            .prefix_states
                            .decode_tracks
                            .get(&row.seq_id)
                            .and_then(|t| t.checkpoint);
                        if after_cp != before_cp {
                            any_checkpoint_queued = true;
                        }
                    } else {
                        self.store_bf16_decode_checkpoint(row.seq_id, boundary, cell);
                        any_checkpoint_queued = true;
                    }
                } else {
                    let before_cp = self
                        .prefix_states
                        .decode_tracks
                        .get(&row.seq_id)
                        .and_then(|t| t.checkpoint);
                    if metal_int8_ckpt {
                        if let Err(err) =
                            self.maybe_capture_bf16_decode_checkpoint_checked(row.seq_id)
                        {
                            crate::array::synchronize();
                            self.decoder
                                .mark_tree_commit_failed(row.seq_id, err.reason.clone());
                            return Err(err);
                        }
                    } else {
                        self.maybe_capture_bf16_decode_checkpoint(row.seq_id);
                    }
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
