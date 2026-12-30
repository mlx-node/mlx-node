//! The paged mode: Hy4 on the shared continuous-batching scheduler, as Flash
//! Next (`qwen4_exp/paged.rs`), with no `ScheduledDraftVerify`.
//!
//! ```text
//! load  ─► MLX_SERVE_FORCE_SERIAL=1 or row_cap < 2 ─► flat mode (whole turn, `chat.rs`)
//!       └► else paged mode: pool of the indexed layers + owner cells, LANES = min(lanes, row_cap)
//! open  ─► busy period: first open = bank begin_turn + wired lease; later opens reset the seed
//!          quota at the next safe point; last close = end_turn (promote, volatile, lease off)
//! step  ─► safe point (promote staged copies, seed reset, readmit every READMIT_EVERY steps)
//!       ─► wave: record rows, slot maps, `Model::wave` (Q8 fused, cores per owner), MTP lag
//! slice ─► one slice per step beside the decode rows, outside the engine's row budget,
//!          ending at the turn's grid ends (C multiples + state rows); a state row of a
//!          cold-equivalent turn registers its blocks and publishes the owner's state
//! fail  ─► a step past the window slack restores the cell's mark; a shorter one truncates
//! admit ─► live cell continues │ RAM state + cached chain resumes │ cold
//! preempt ─► blocks back unpublished, cell dropped; the replay resumes from a stored state
//! close ─► the turn state T (newest block row a decode step held) publishes under write-path keys
//! disk  ─► admission reads the deepest stored state of the prompt back (the adapter's cold walk
//!          restores its blocks); every drive pass and decode step runs the tier's pass
//! MTP   ─► reserve (decode row of each lane) ─► propose (drafts in lane order, up to
//!          row_cap, the last lanes cut) ─► verify: one wave, every lane's rows ─► commit:
//!          pool rows and cell cut to start + keep (the wave already wrote the MTP rows)
//! ```
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use rand::{Rng, RngExt};

use napi::{Error, Result};

use super::attention::{PagedPool, Projected};
use super::batch::{Core, MIN_Q8_ROWS, Owners as WaveOwners, Wave};
use super::block::Block;
use super::chat::{Inner, PREFILL_CANCELLED, SpecDrafter};
use super::dfly2::{Dfly2LaneInput, Dfly2LaneSampling, TargetLayerKv};
use super::indexer::{PagedBatchLane, PagedIndexing, PrecomputedIndexer};
use super::ladder::{Kind, RAM_STATES};
use super::model::{Logits, Model, Output, TopkCapture, Want};
use super::moe::RowKind;
use super::mtp::{DraftRollback, MtpLayer, lag, lag_chunk, lag_chunk_lazy_staged};
use super::owner::{CellLayer, OwnerCell, Owners};
use super::paged::{self, BLOCK, PageGeometry, SlotMap, create};
use super::persist::{Disk, FlatTier, PoolBlocks, Read, SEGMENT_BOUND};
use super::prefill::{BLOCK_ROWS, Grid, is_checkpoint};
use super::prefix_state::{Key, Segment, States, Turn, WRITE_TAG, prompt_keys, turn_keys};
use super::restore::Hy4RestoreTicket;
use super::sparse::{KeyRows, gather_sink_attention_rows_split_q_for};
use super::spec::{self, LOOKAHEAD_MAX, extract_ordered_topk, last_row_copy, row_slice};
use super::stats::{self, Counters, WaveLog, WaveSample};
use super::store::{SPLITK_ENV, Store, kv_per_token, ladder_bytes_for, lane_bytes, splitk_min_m};
use super::weights::LayerWeights;
use crate::array::{DType, MxArray};
use crate::cache_limit::{PoolCacheLimitGuard, coordinator};
use crate::engine::backend::{DsparkProposal, PagedBackend, PagedPrefix, PagedSpeculativeArgs};
use crate::engine::governor::governor::{
    Governor, MemoryAccounts, ModelGuard, ModelRegistration, start_under_growth_lock,
};
use crate::engine::hybrid_scheduler::{
    CachedMediaDigestLimits, CachedMediaPrefixOutcome, HybridSchedulerBackend,
    HybridSchedulerState, HybridStepExecutor, ScheduledPrefixAdmission, ScheduledProposalRequest,
    ScheduledRestoreResult, ScheduledStateCapacity, ScheduledVerifyCommit, ScheduledVerifyRow,
    SchedulerOwnerContext, StepClaims, scheduler_max_num_seqs_for,
};
use crate::engine::mtp_turn::{MtpTurnArgs, run_mtp_turn, turn_lookahead_rows};
use crate::engine::paged_epilogue::FinalTokenPolicy;
use crate::engine::paged_stepper::{EvalPolicy, PagedStepModel, PagedStepper};
use crate::engine::params::ChatParams;
use crate::engine::scheduler::{PreemptionMode, StepKind, StepPlan};
use crate::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes;
use crate::stream::{DeviceType, Stream, StreamContext};
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, RestoreUploadBudget, SeqId};

/// Steps of one busy period between two re-admission checks.
pub const READMIT_EVERY: u32 = 128;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 scheduler: {msg}"))
}

fn no_pool() -> Error {
    bad("the load runs in flat mode: no paged pool")
}

fn no_mtp() -> Error {
    bad("the load has no MTP layer")
}

/// How an admission of `len` tokens looks the pool up: never without a
/// stored state at `row` (a KV-only cold prefix has no state to resume
/// with), and never past its row: `(skip_lookup, max_hit)`.
pub fn lookup_bounds(row: Option<usize>, len: usize) -> (bool, u32) {
    let max = row.unwrap_or(len.saturating_sub(1));
    (row.is_none(), u32::try_from(max).unwrap_or(u32::MAX))
}

/// Whether a load runs in paged mode: not forced serial and a wave row cap
/// that holds a padded Q8 call.
pub fn paged_mode(serial: bool, row_cap: usize) -> bool {
    !serial && row_cap >= MIN_Q8_ROWS as usize
}

/// Sequences the scheduler runs at once: the admitted lanes, at most the
/// decode rows one wave holds.
pub fn lanes(admitted: usize, row_cap: usize) -> usize {
    admitted.min(row_cap).max(1)
}

/// RAM prefix-state capacity for a paged load of `lanes` concurrent lanes:
/// each lane gets `RAM_STATES` slots so multi-lane workloads do not evict
/// each other's un-landed states before `DELAY`.
pub fn paged_ram_states(lanes: usize) -> usize {
    RAM_STATES.saturating_mul(lanes.max(1))
}

/// `maxConcurrentSequences`: 1 under `MLX_SERVE_FORCE_SERIAL`, else the
/// engine's cap over `lanes`.
pub fn napi_concurrency(serial: bool, lanes: usize) -> u32 {
    if serial {
        1
    } else {
        u32::try_from(scheduler_max_num_seqs_for(lanes)).unwrap_or(u32::MAX)
    }
}

/// Prefill slice ends of `prompt` past `cached`: the grid's chunk ends, the
/// prompt's state rows among them; `None` when `prompt_tokens` is not the
/// prompt's length.
pub fn prefill_ends(
    grid: &Grid,
    prompt: &[u32],
    prompt_tokens: u32,
    cached: u32,
) -> Option<Vec<u32>> {
    if prompt.len() != prompt_tokens as usize {
        return None;
    }
    grid.ends(cached as usize, prompt)
        .into_iter()
        .map(|e| u32::try_from(e).ok())
        .collect()
}

/// The engine's pinned slice ends of a prompt of `prompt_tokens` past
/// `cached`: `prompt`'s grid ends when it is that prompt, else every
/// multiple of `grid`'s chunk.
pub fn slice_breaks(
    grid: &Grid,
    prompt: Option<&[u32]>,
    prompt_tokens: u32,
    cached: u32,
) -> Vec<u32> {
    if let Some(ends) = prompt.and_then(|p| prefill_ends(grid, p, prompt_tokens, cached)) {
        return ends;
    }
    let chunk = grid.chunk().max(1) as u64;
    let (from, to) = (u64::from(cached), u64::from(prompt_tokens));
    (from / chunk + 1..)
        .map(|k| k * chunk)
        .take_while(|&e| e < to)
        .filter_map(|e| u32::try_from(e).ok())
        .collect()
}

/// Per-block extra keys of `tokens` chunked at `ends` (from row 0): block
/// `i` carries the hash of the chunk that wrote it (its tokens, its start
/// and end, the grid and the ends inside it), so a cached block matches
/// only one written by the same chunk over the same tokens. Blocks of the
/// last chunk get none.
///
/// Chunks whose bounds and interior cuts are all permanent across strict
/// prompt extensions (`0`, multiples of `grid`, checkpoint rows, or
/// token-deterministic structural prefix anchors) get the canonical key
/// `[key]`. Chunks ending at or split on a transient boundary (such as a
/// prompt's non-grid `replay_row`, which disappears once a later turn extends
/// the conversation) get the deterministic write-path key `[WRITE_TAG, key]`:
/// identical cold prefills still deduplicate their blocks, while later turns
/// can still resume from the published `Kind::Prompt` state without forcing
/// cold prefills to split at every historical turn boundary.
pub fn pass_keys(tokens: &[u32], ends: &[usize], grid: usize) -> Vec<Vec<u64>> {
    pass_keys_with_anchors(tokens, ends, grid, &[])
}

/// [`pass_keys`] with token-deterministic structural prefix `anchors`
/// (`BP1`, `BP2`) treated as permanent cut rows across strict prompt
/// extensions (Turn 1..N and cross-session queries).
pub fn pass_keys_with_anchors(
    tokens: &[u32],
    ends: &[usize],
    grid: usize,
    anchors: &[usize],
) -> Vec<Vec<u64>> {
    let Some(&last) = ends.last() else {
        return Vec::new();
    };
    let permanent = |row: usize| {
        row == 0
            || (grid > 0 && row.is_multiple_of(grid))
            || is_checkpoint(row)
            || anchors.contains(&row)
    };
    let mut keys = Vec::new();
    let mut before = 0;
    let mut after = 0;
    let mut memo: Option<(usize, usize, u64, bool)> = None;
    for block in 0.. {
        let (low, high) = (block * BLOCK_ROWS, (block + 1) * BLOCK_ROWS);
        while ends.get(before).is_some_and(|&end| end <= low) {
            before += 1;
        }
        while ends.get(after).is_some_and(|&end| end < high) {
            after += 1;
        }
        let Some(&end) = ends.get(after) else {
            break;
        };
        if end == last {
            break;
        }
        let start = before.checked_sub(1).map_or(0, |i| ends[i]);
        let (key, cold_grid) = match memo {
            Some((s, e, key, cold)) if s == start && e == end => (key, cold),
            _ => {
                let mut extra = vec![grid as u64, start as u64, end as u64];
                let mut cold = permanent(start) && permanent(end);
                for &row in &ends[before..after] {
                    if row > start && row < end {
                        extra.push(row as u64);
                        cold &= permanent(row);
                    }
                }
                let key = mlx_paged_attn::hash_tokens(&tokens[start..end], 0, &extra);
                memo = Some((start, end, key, cold));
                (key, cold)
            }
        };
        keys.push(if cold_grid {
            vec![key]
        } else {
            vec![WRITE_TAG, key]
        });
    }
    keys
}

/// What a turn edge does to the busy period.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    /// The first open turn: the period begins.
    Begin,
    /// A turn joined a running period.
    Join,
    /// The last turn closed: the period ends.
    End,
    None,
}

/// The turns open on the scheduler and the exclusive lane: one busy period
/// from the first open to the last close.
#[derive(Debug, Default)]
pub struct Busy {
    open: HashSet<SeqId>,
    exclusive: bool,
    live: bool,
}

impl Busy {
    pub fn is_live(&self) -> bool {
        self.live
    }

    /// Whether `seq` currently has an open scheduled turn.
    pub fn is_open(&self, seq: SeqId) -> bool {
        self.open.contains(&seq)
    }

    /// A scheduled turn other than `seq` is open.
    pub fn others_open(&self, seq: SeqId) -> bool {
        self.open.iter().any(|&s| s != seq)
    }

    fn join_or_begin(&mut self) -> Edge {
        if self.live {
            Edge::Join
        } else {
            self.live = true;
            Edge::Begin
        }
    }

    fn settle(&mut self) -> Edge {
        if self.live && self.open.is_empty() && !self.exclusive {
            self.live = false;
            Edge::End
        } else {
            Edge::None
        }
    }

    /// The scheduler admitted `seq`.
    pub fn opened(&mut self, seq: SeqId) -> Edge {
        if self.open.insert(seq) {
            self.join_or_begin()
        } else {
            Edge::None
        }
    }

    /// `seq`'s scheduled turn ended.
    pub fn closed(&mut self, seq: SeqId) -> Edge {
        self.open.remove(&seq);
        self.settle()
    }

    /// A turn's cancel flag was set (`Some`) or cleared: with no scheduled
    /// turn open, a set flag is an exclusive turn.
    pub fn flag(&mut self, set: bool) -> Edge {
        if !set {
            self.exclusive = false;
            return self.settle();
        }
        if self.open.is_empty() && !self.exclusive {
            self.exclusive = true;
            return self.join_or_begin();
        }
        Edge::None
    }
}

/// What a safe point runs before the next step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Due {
    pub seed_reset: bool,
    pub readmit: bool,
}

/// The work due at the start of each step of a busy period: a seed reset
/// once a turn joined, a re-admission every `every` steps.
#[derive(Debug)]
pub struct SafePoint {
    seed_reset: bool,
    steps: u32,
    every: u32,
}

impl SafePoint {
    pub fn new(every: u32) -> Self {
        Self {
            seed_reset: false,
            steps: 0,
            every: every.max(1),
        }
    }

    /// A busy period began (the bank's turn start reset the seeds).
    pub fn begun(&mut self) {
        self.seed_reset = false;
        self.steps = 0;
    }

    /// A turn joined the running period.
    pub fn joined(&mut self) {
        self.seed_reset = true;
    }

    /// The next step starts.
    pub fn step(&mut self) -> Due {
        self.steps = self.steps.wrapping_add(1);
        Due {
            seed_reset: std::mem::take(&mut self.seed_reset),
            readmit: self.steps.is_multiple_of(self.every),
        }
    }
}

/// The pool operations the hooks take, so their order is testable without
/// Metal.
pub trait Requests {
    /// Whether `seq` holds a request.
    fn holds(&self, seq: SeqId) -> bool;
    fn release(&mut self, seq: SeqId) -> Result<()>;
    /// Registers `seq`'s full blocks below `upto` in the prefix cache.
    fn register(&mut self, seq: SeqId, upto: usize, keys: &[Vec<u64>], salt: u64) -> Result<()>;
}

impl Requests for PagedKVCacheAdapter {
    fn holds(&self, seq: SeqId) -> bool {
        self.block_table_for(seq).is_some()
    }

    fn release(&mut self, seq: SeqId) -> Result<()> {
        self.release_request_for(seq).map(|_| ()).map_err(bad)
    }

    fn register(&mut self, seq: SeqId, upto: usize, keys: &[Vec<u64>], salt: u64) -> Result<()> {
        self.activate_request(seq).map_err(bad)?;
        self.register_committed_blocks(upto, keys, salt)
            .map_err(bad)
    }
}

/// A preempted turn's blocks go back without publication: its rows past
/// the last stored state include decode rows, which are not what a cold
/// prefill writes.
pub fn preempt<R: Requests>(pool: &mut R, seq: SeqId) -> Result<()> {
    if pool.holds(seq) {
        pool.release(seq)?;
    }
    Ok(())
}

/// One admitted turn's prompt and how it publishes.
pub struct TurnPlan {
    pub prompt: Vec<u32>,
    /// Per-block extra keys of the prompt as this turn writes it
    /// (`prompt_keys`).
    pub keys: Vec<Vec<u64>>,
    pub salt: u64,
    /// Its state rows and its turn state publish.
    pub publish: bool,
    pub turn: Turn,
    /// The write-path keys' seed of this turn.
    pub nonce: u64,
    /// Most recently published non-checkpoint replay state id for this turn
    /// (expedited onto a persistent SSD tier on CUDA at `close_turn`).
    pub last_published_id: Option<u64>,
}

/// A refused re-admission inside a busy period `end`s its lease and fails
/// the step; the next step starts the period over through the turn start's
/// admission.
pub fn readmit(checked: Result<bool>, end: impl FnOnce()) -> Result<()> {
    match checked {
        Ok(_) => Ok(()),
        Err(e) => {
            tracing::warn!("hy_v4_flash re-admission refused: {}", e.reason);
            end();
            Err(e)
        }
    }
}

/// The rows of one verify wave: one decode row per lane that reserved,
/// then drafts in proposal order while rows are left under `row_cap`, so
/// the last lanes lose their drafts first. A reserve after a proposal
/// starts the next wave.
#[derive(Debug, Default)]
pub struct WaveBudget {
    lanes: HashSet<SeqId>,
    drafts: usize,
    proposing: bool,
    /// Drafts each decode row of the planned step may reserve pool rows
    /// for: every anchor first, then drafts in plan order under the row cap.
    allow: HashMap<SeqId, usize>,
    /// Rows each lane of the wave reserved.
    held: HashMap<SeqId, usize>,
}

impl WaveBudget {
    /// The planned step's decode rows `(seq, tokens)` under `row_cap`.
    pub fn plan(&mut self, rows: &[(SeqId, usize)], row_cap: usize) {
        self.allow.clear();
        let mut left = row_cap.saturating_sub(rows.len());
        for &(seq, tokens) in rows {
            let n = tokens.saturating_sub(1).min(left);
            left -= n;
            self.allow.insert(seq, n);
        }
    }

    /// Rows `seq` reserves of the `queries` it asks: its anchor and the
    /// drafts its plan allows.
    pub fn rows_for(&self, seq: SeqId, queries: usize) -> usize {
        self.allow
            .get(&seq)
            .map_or(queries, |&n| queries.min(n + 1))
    }

    /// `seq` holds a decode row of the wave being planned.
    pub fn reserved(&mut self, seq: SeqId) {
        if self.proposing {
            self.close();
        }
        self.lanes.insert(seq);
    }

    /// `seq` reserved `rows` pool rows for the wave being planned.
    pub fn reserved_rows(&mut self, seq: SeqId, rows: usize) {
        self.reserved(seq);
        self.held.insert(seq, rows);
    }

    /// Drafts `seq` may propose, at most `cap` and the rows it reserved.
    pub fn grant(&mut self, seq: SeqId, cap: usize, row_cap: usize) -> usize {
        self.proposing = true;
        self.lanes.insert(seq);
        let cap = self
            .held
            .get(&seq)
            .map_or(cap, |&rows| cap.min(rows.saturating_sub(1)));
        let left = row_cap.saturating_sub(self.lanes.len() + self.drafts);
        let n = cap.min(left);
        self.drafts += n;
        n
    }

    /// Rows the wave holds so far.
    pub fn rows(&self) -> usize {
        self.lanes.len() + self.drafts
    }

    /// The wave ran (or was dropped).
    pub fn close(&mut self) {
        self.lanes.clear();
        self.held.clear();
        self.drafts = 0;
        self.proposing = false;
    }
}

/// One owner's verify rows, held in the pool and its cell until the commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Open {
    pub start: usize,
    pub rows: usize,
}

/// The cell length a commit keeping `keep` rows of `open` leaves.
pub fn commit_len(open: Open, keep: usize) -> Result<usize> {
    if keep > open.rows {
        return Err(bad(format!(
            "a commit of {keep} rows of a verify of {}",
            open.rows
        )));
    }
    Ok(open.start + keep)
}

/// Effective decode-wave row cap in paged mode. With speculative lookahead
/// (`max_lookahead > 1`, e.g. `MTP_DEPTH_MAX + 1 = 4` for NativeMtp or `6` for
/// DFly2-B6) and no explicit split-K override, accommodates all admitted lanes
/// at maximum lookahead (`lanes * max_lookahead`) so multi-lane waves are not
/// throttled back.
pub fn mtp_wave_row_cap(
    base_row_cap: usize,
    lanes: usize,
    max_lookahead: usize,
    splitk_override: bool,
) -> usize {
    if max_lookahead > 1 && !splitk_override && base_row_cap >= MIN_Q8_ROWS as usize {
        base_row_cap.max(lanes.saturating_mul(max_lookahead))
    } else {
        base_row_cap
    }
}

/// Whether `rows` more rows fit an owner of `len` positions: one cut must
/// be able to drop all but the anchor, one wave must hold them, and the
/// context must.
pub fn rows_fit(rows: usize, len: usize, ctx: usize, row_cap: usize) -> bool {
    rows > 0 && rows <= LOOKAHEAD_MAX.min(row_cap) && len + rows <= ctx
}

mod dfly2_lane_vis {
    use super::MxArray;

    /// Validated per-lane DFly2 conditioning seed captured on the final prefill
    /// chunk or on commit of the previous verify wave.
    #[derive(Clone)]
    pub struct Dfly2Seed {
        pub pos: usize,
        pub block_table_gen: u64,
        pub table_identity: u64,
        /// Post-`output_norm` trunk hidden row `[1, D]` f32.
        pub h_prev: MxArray,
        /// Physical pool slot indices `[1, kmax]` i32 ordered by `target_kv_layers`.
        pub topk_slots: Vec<MxArray>,
    }

    /// Uncommitted per-lane DFly2 capture from an open `run_scheduled_verify` wave.
    pub struct Dfly2VerifyCapture {
        pub start: usize,
        pub rows: usize,
        /// Post-`output_norm` trunk hidden rows `[rows, D]` f32.
        pub hidden: MxArray,
        /// Physical pool slot indices `[rows, kmax]` i32 ordered by `target_kv_layers`.
        pub topk_slots: Vec<MxArray>,
    }

    /// Per-sequence DFly2 state in the paged scheduler.
    #[derive(Default)]
    pub struct Dfly2LaneState {
        pub seed: Option<Dfly2Seed>,
        pub pending_verify: Option<Dfly2VerifyCapture>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use dfly2_lane_vis::{Dfly2LaneState, Dfly2Seed, Dfly2VerifyCapture};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use dfly2_lane_vis::{Dfly2LaneState, Dfly2Seed, Dfly2VerifyCapture};

/// The paged mode's speculation state: the verify being planned, open verifies,
/// and per-lane DFly2 conditioning seeds.
#[derive(Default)]
pub struct Spec {
    pub budget: WaveBudget,
    pub open: HashMap<SeqId, Open>,
    pub(crate) dfly2_lanes: HashMap<SeqId, Dfly2LaneState>,
}

#[cfg(feature = "test-hooks")]
impl Spec {
    #[doc(hidden)]
    pub fn dfly2_lanes(&self) -> &HashMap<SeqId, Dfly2LaneState> {
        &self.dfly2_lanes
    }

    #[doc(hidden)]
    pub fn dfly2_lanes_mut(&mut self) -> &mut HashMap<SeqId, Dfly2LaneState> {
        &mut self.dfly2_lanes
    }
}

mod scheduled_media_vis {
    /// Per-sequence media spec stored when a follow-up turn carrying cached images
    /// is admitted onto the shared multi-lane scheduled path (without raw image
    /// payloads).
    #[derive(Debug, Clone)]
    pub struct ScheduledMediaSpec {
        pub plans: Vec<crate::models::hy_v4_flash::media::PlannedImage>,
        pub runs: Vec<(usize, usize)>,
        pub digest_words: Vec<crate::models::hy_v4_flash::media::MediaDigest>,
        pub delta: i64,
        pub last_image_end: usize,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use scheduled_media_vis::ScheduledMediaSpec;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use scheduled_media_vis::ScheduledMediaSpec;

/// The paged mode of a load.
pub struct Paged {
    pub adapter: PagedKVCacheAdapter,
    pub owners: Owners,
    /// The active owner's committed history.
    pub saved: Vec<u32>,
    pub turns: HashMap<SeqId, TurnPlan>,
    pub states: States,
    pub busy: Busy,
    pub safe: SafePoint,
    pub lanes: usize,
    pub row_cap: usize,
    pub published: u64,
    pub restored: u64,
    pub spec: Spec,
    /// The stored states' disk tier; `None` when it is off.
    pub(crate) disk: Option<Disk>,
    /// Each owner's keys of its cell's whole blocks, as its turns wrote them.
    pub lines: HashMap<SeqId, Vec<Vec<u64>>>,
    /// Per-sequence media specs for scheduled cached-media turns.
    pub(crate) media_specs: HashMap<SeqId, ScheduledMediaSpec>,
    _pool: PoolCacheLimitGuard,
    /// The model's registration with the memory governor.
    pub(crate) governor: ModelGuard<'static>,
    /// True while running inside an exclusive `execute_chat_barrier` turn,
    /// authorizing LRU eviction of idle parked owners on KV/lane pressure.
    pub(crate) in_chat_barrier: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub test_state_budget: Option<u64>,
}

impl Drop for Paged {
    /// A dispose writes the waiting states and drains the copies within one
    /// bound before the tier closes.
    fn drop(&mut self) {
        let Paged {
            disk,
            states,
            adapter,
            ..
        } = self;
        if let Some(disk) = disk.as_mut() {
            disk.dispose(states.store_mut(), &mut PoolBlocks(adapter));
        }
    }
}

impl Paged {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn model_registration(store: &Store, page: u64) -> ModelRegistration {
        Self::model_registration_inner(store, page)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn model_registration(store: &Store, page: u64) -> ModelRegistration {
        Self::model_registration_inner(store, page)
    }

    fn model_registration_inner(store: &Store, page: u64) -> ModelRegistration {
        ModelRegistration {
            model_id: crate::engine::compiled_lock::QWEN35_MODEL_ID_COUNTER
                .fetch_add(1, Ordering::Relaxed),
            hard_budget: store.hard_budget(),
            untracked: store.governor_untracked_bytes(),
            page_bytes: page,
        }
    }

    /// The pool for `store`'s admitted context (one partial block per lane
    /// on top), allocated whole at load.
    /// The model registers with the memory governor, which admits the pool
    /// as the start's runway.
    pub fn open(store: &Store) -> Result<Self> {
        let max_lookahead = if store.mtp {
            super::chat::MTP_DEPTH_MAX + 1
        } else {
            1
        };
        Self::open_with_lookahead(store, max_lookahead)
    }

    /// [`Self::open`] with an explicit speculative wave lookahead (`block_size`
    /// for DFly2, `MTP_DEPTH_MAX + 1` for NativeMtp, `1` for AR).
    pub fn open_with_lookahead(store: &Store, max_lookahead: usize) -> Result<Self> {
        let cfg = store.model.cfg();
        let g = PageGeometry::of(cfg)?;
        let lanes = lanes(store.lanes, store.row_cap);
        let splitk_override = splitk_min_m(std::env::var(SPLITK_ENV).ok().as_deref()).is_some();
        let row_cap = mtp_wave_row_cap(store.row_cap, lanes, max_lookahead, splitk_override);
        let base_blocks = store
            .ctx
            .div_ceil(BLOCK as usize)
            .saturating_add(lanes)
            .saturating_add(1);
        let base_blocks = u32::try_from(base_blocks).map_err(|_| bad("pool blocks exceed u32"))?;
        let page = g.block_bytes()?;
        let max_blocks = u32::try_from(store.paged_pool_max_blocks(lanes, page))
            .ok()
            .filter(|&mb| g.config(mb, store.ctx).is_ok())
            .unwrap_or(base_blocks);
        if max_blocks > base_blocks {
            tracing::info!(
                "hy_v4_flash paged pool ceiling expanded from {base_blocks} to {max_blocks} blocks \
                 ({} tokens, {:.2} GiB max KV) across {lanes} lanes (hard_budget {:.2} GiB)",
                u64::from(max_blocks).saturating_mul(u64::from(BLOCK)),
                (u64::from(max_blocks).saturating_mul(page)) as f64 / (1024.0 * 1024.0 * 1024.0),
                store.hard_budget() as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        let initial_blocks = if store.is_direct() {
            crate::models::qwen3_5::dflash2_decode::runway_pool_extent_blocks(page)
                .max(u32::try_from(lanes).unwrap_or(1).saturating_add(4))
                .min(max_blocks)
        } else {
            max_blocks
        };
        let pool_cfg = g.config(max_blocks, store.ctx)?;
        let projected_initial_bytes =
            mlx_paged_attn::LayerKVPool::projected_initial_resident_bytes_with_layout(
                &pool_cfg,
                initial_blocks,
                max_blocks,
                paged::PAGE_DTYPE,
                g.layout(),
            )
            .map_err(bad)?;
        let registration = Self::model_registration(store, page);
        crate::array::memory::synchronize_and_clear_cache();
        let gov: &'static Governor = crate::engine::governor::governor();
        let ceiling = if store.is_cuda_direct() {
            store.hard_budget()
        } else {
            u64::MAX
        };
        let (governor, (adapter, pool)) = start_under_growth_lock(gov, || {
            gov.load_pool(registration, projected_initial_bytes, || {
                let mut adapter = create(&g, store.ctx, initial_blocks, max_blocks, ceiling)
                    .map_err(|e| e.reason)?;
                let pool = coordinator().register_pool(adapter.pool_resident_bytes());
                crate::engine::persistence::attach_pool_live_reader(&adapter, &pool);
                if initial_blocks < max_blocks {
                    let pool_id = pool.id();
                    adapter.set_pool_growth_notifier(Some(std::sync::Arc::new(move |bytes| {
                        coordinator().update_pool(pool_id, bytes);
                    })));
                }
                Ok((adapter, pool))
            })
            .map_err(Error::from_reason)
        })?;
        Ok(Self {
            adapter,
            owners: Owners::new(),
            saved: Vec::new(),
            turns: HashMap::new(),
            states: States::with_cap(paged_ram_states(lanes)),
            busy: Busy::default(),
            safe: SafePoint::new(READMIT_EVERY),
            lanes,
            row_cap,
            published: 0,
            restored: 0,
            spec: Spec::default(),
            disk: None,
            lines: HashMap::new(),
            media_specs: HashMap::new(),
            _pool: pool,
            governor,
            in_chat_barrier: false,
            #[cfg(feature = "test-hooks")]
            test_state_budget: None,
        })
    }

    /// Idle parked owners (neither `keep_seq` nor an open scheduled turn),
    /// ordered least-recently-used first.
    pub(crate) fn evictable_idle_owners_lru(&self, keep_seq: SeqId) -> Vec<SeqId> {
        let mut victims: Vec<SeqId> = self
            .owners
            .seq_ids()
            .filter(|&id| id != keep_seq && !self.busy.is_open(id))
            .collect();
        victims.sort_by_key(|&id| (self.owners.last_used(id), id));
        victims
    }

    /// All idle owners holding a live KV block table in `self.adapter`
    /// (neither `keep_seq` nor an open scheduled turn), ordered LRU-first.
    pub(crate) fn evictable_idle_kv_victims_lru(&self, keep_seq: SeqId) -> Vec<SeqId> {
        let mut victims: Vec<SeqId> = self
            .evictable_idle_owners_lru(keep_seq)
            .into_iter()
            .filter(|&id| self.adapter.block_table_for(id).is_some())
            .collect();
        for id in self.adapter.live_seq_ids() {
            if id != keep_seq && !self.busy.is_open(id) && !victims.contains(&id) {
                victims.push(id);
            }
        }
        victims.sort_by_key(|&id| (self.owners.last_used(id), id));
        victims
    }

    /// Hands the pool's blocks and the RAM states to `disk` and takes back
    /// what a persistent tier holds.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn attach_disk(&mut self, disk: Disk) -> Result<u64> {
        self.attach_disk_with_tokenizer(disk, None)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn disk(&self) -> Option<&Disk> {
        self.disk.as_ref()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn disk_mut(&mut self) -> Option<&mut Disk> {
        self.disk.as_mut()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn split_disk_mut(&mut self) -> (&mut Option<Disk>, &mut States, &mut PagedKVCacheAdapter) {
        (&mut self.disk, &mut self.states, &mut self.adapter)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_in_chat_barrier(&mut self, value: bool) {
        self.in_chat_barrier = value;
    }

    /// Like [`Self::attach_disk`], also seeding `tokenizer`'s `TurnTokenHistory`
    /// with adopted non-checkpoint lineages.
    pub(crate) fn attach_disk_with_tokenizer(
        &mut self,
        disk: Disk,
        tokenizer: Option<&crate::tokenizer::Qwen3Tokenizer>,
    ) -> Result<u64> {
        disk.attach(&mut self.adapter)?;
        let mut disk = disk;
        let adopted = disk.adopt_with_tokenizer(self.states.store_mut(), tokenizer);
        self.disk = Some(disk);
        Ok(adopted)
    }

    /// The disk's landings, and at most every few steps its due states and
    /// block copies. True when a write landed.
    pub fn top_up_disk(&mut self) -> bool {
        let Paged {
            disk,
            states,
            adapter,
            ..
        } = self;
        let Some(disk) = disk.as_mut() else {
            return false;
        };
        disk.drops(states.dropped());
        disk.step(states.store_mut(), &mut PoolBlocks(adapter))
    }

    /// Non-blocking SSD landing poll used on live CUDA fast mode while a turn
    /// is actively running so `PrefixDisk::pass` never injects mid-decode GPU
    /// `synchronize()` + D2H KV block copy stalls.
    pub fn poll_disk_landings(&mut self) -> bool {
        let Paged {
            disk,
            states,
            adapter,
            ..
        } = self;
        let Some(disk) = disk.as_mut() else {
            return false;
        };
        disk.drops(states.dropped());
        disk.poll_landings(states.store_mut(), &mut PoolBlocks(adapter))
    }

    /// Active-turn SSD tick used on live CUDA fast mode: drains completed
    /// landings without touching open cursors, and once per `STEP_TOP_UP`
    /// cadence advances any remaining closed cursors by a small bounded batch
    /// (at most 32 blocks) so finished prompts keep draining to SSD under
    /// sustained multi-lane overlap without stalling active peers.
    pub fn tick_disk_active(&mut self) -> bool {
        let Paged {
            disk,
            states,
            adapter,
            ..
        } = self;
        let Some(disk) = disk.as_mut() else {
            return false;
        };
        disk.drops(states.dropped());
        if disk.closed_step_due() {
            disk.step_closed_bounded(states.store_mut(), &mut PoolBlocks(adapter), 32)
        } else {
            disk.poll_landings(states.store_mut(), &mut PoolBlocks(adapter))
        }
    }

    /// Immediate SSD pass once all turns are idle on live CUDA fast mode.
    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn flush_disk_when_idle(&mut self) {
        self.flush_disk_when_idle_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn flush_disk_when_idle(&mut self) {
        self.flush_disk_when_idle_inner();
    }

    fn flush_disk_when_idle_inner(&mut self) {
        let Paged {
            disk,
            states,
            adapter,
            ..
        } = self;
        let Some(disk) = disk.as_mut() else {
            return;
        };
        disk.drops(states.dropped());
        disk.step_now(states.store_mut(), &mut PoolBlocks(adapter));
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn media_specs(&self) -> &HashMap<SeqId, ScheduledMediaSpec> {
        &self.media_specs
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn media_specs_mut(&mut self) -> &mut HashMap<SeqId, ScheduledMediaSpec> {
        &mut self.media_specs
    }

    /// `[states with a RAM copy, their bytes, published, restored]`.
    pub fn counts(&self) -> [u64; 4] {
        [
            self.states.ram_len() as u64,
            self.states.held_bytes(),
            self.published,
            self.restored,
        ]
    }

    /// Bytes of the pool's blocks.
    pub fn pool_bytes(&self) -> u64 {
        block_bytes(&self.adapter)
    }

    /// Bytes outside the pool: owner cells, RAM states, open turns' held turn
    /// candidates, uncopied disk writeback cursor segments not shared with live
    /// RAM states/turns, and raw host payloads currently held in flight by async
    /// SSD restore tickets.
    pub fn state_bytes(&self) -> u64 {
        let inflight = self
            .disk
            .as_ref()
            .map_or(0, Disk::inflight_state_bytes_count);
        state_bytes_with(
            self.owners.bytes(),
            &self.states,
            &self.turns,
            self.disk
                .as_ref()
                .into_iter()
                .flat_map(|d| d.retained_cursor_segments()),
            inflight,
        )
    }

    /// Byte budget left for RAM prefix states under `total_budget`, after
    /// subtracting live owner cells, open turns' held turn candidates, and
    /// uncopied disk writeback cursor segments not already counted in live
    /// turns (before deducting `inflight_state_bytes`).
    ///
    /// Unlike [`Self::state_bytes`], this intentionally does NOT seed `seen`
    /// with `self.states` so segments shared between an evictable RAM state
    /// and a deferred disk writeback cursor remain reserved against the cursor:
    /// evicting that RAM state will not free those cursor-owned bytes.
    pub(crate) fn state_ram_budget_base(&self, total_budget: u64) -> u64 {
        state_ram_budget_base_with(
            total_budget,
            self.owners.bytes(),
            &self.turns,
            self.disk
                .as_ref()
                .into_iter()
                .flat_map(|d| d.retained_cursor_segments()),
        )
    }

    /// Byte budget left for RAM prefix states under `total_budget`, after
    /// subtracting live owner cells, open turns' held turn candidates, and
    /// live raw host payloads held in flight by async SSD restore tickets.
    pub fn state_ram_budget(&self, total_budget: u64) -> u64 {
        let inflight = self
            .disk
            .as_ref()
            .map_or(0, Disk::inflight_state_bytes_count);
        self.state_ram_budget_base(total_budget)
            .saturating_sub(inflight)
    }

    /// Byte budget left for RAM prefix states when restoring `seq` from a disk
    /// state at `row`, also reserving the extra bytes `OwnerCell::from_state`
    /// will materialize on `seq`'s live owner cell.
    pub fn restore_state_ram_budget(
        &self,
        total_budget: u64,
        seq: SeqId,
        row: usize,
        owner_base: u64,
        mtp_row: u64,
    ) -> u64 {
        restore_ram_cap(
            self.state_ram_budget(total_budget),
            self.owners.held_bytes(seq),
            row,
            owner_base,
            mtp_row,
        )
    }

    pub(super) fn live_tokens(&self, seq: SeqId) -> &[u32] {
        self.adapter.request_tokens_for(seq).unwrap_or(&[])
    }

    /// `seq`'s pool rows and cell cut to `len`, capturing any newly committed
    /// block-row turn state; an owner that cannot go there is dropped. Returns
    /// the number of rows cut.
    pub(crate) fn cut_owner(&mut self, seq: SeqId, len: usize, mtp_loaded: bool) -> Result<usize> {
        let was = self.owners.active();
        let held = self.adapter.request_tokens_for(seq).map_or(0, <[u32]>::len);
        let cell = self.owners.get(seq).map_or(0, OwnerCell::len);
        if held == len && cell == len {
            if let Some(c) = self.owners.get_mut(seq) {
                c.drop_mark();
            }
            hold_turn_state(self, seq, mtp_loaded);
            return Ok(0);
        }
        let cut = if held != cell || len > held {
            Err(bad(format!(
                "owner {seq}: a cut to {len} of {held} pool rows and a cell of {cell}"
            )))
        } else {
            forget_above(self, seq, len);
            Self::cut_rows(self, seq, held - len, len)
        };
        match &cut {
            Ok(()) => {
                if let Some(c) = self.owners.get_mut(seq) {
                    c.drop_mark();
                }
                hold_turn_state(self, seq, mtp_loaded);
            }
            Err(_) => {
                lose(self, seq, was == Some(seq));
            }
        }
        reactivate(self, was)?;
        cut.map(|()| held - len)
    }

    fn cut_rows(p: &mut Paged, seq: SeqId, back: usize, len: usize) -> Result<()> {
        let back = u32::try_from(back).map_err(|_| bad("rows exceed u32"))?;
        p.adapter.rollback_last_tokens_for(seq, back).map_err(bad)?;
        let history = p.adapter.request_tokens_for(seq).unwrap_or(&[]);
        match p.owners.get_mut(seq) {
            Some(c) => c.truncate(len, history),
            None => Err(bad(format!("owner {seq} has no cell"))),
        }
    }
}

/// Uncopied draft segment bytes retained by disk writeback cursors that are
/// not already counted in `seen` (deduplicated by `Arc<Segment>` pointer
/// identity so shared segments are never double-counted).
fn cursor_exclusive_bytes<'a>(
    cursor_segments: impl IntoIterator<Item = &'a Arc<Segment>>,
    seen: &mut HashSet<usize>,
) -> u64 {
    let mut total = 0u64;
    for seg in cursor_segments {
        if seen.insert(Arc::as_ptr(seg) as usize) {
            total = total.saturating_add(seg.nbytes() as u64);
        }
    }
    total
}

fn state_bytes_with<'a>(
    owners_bytes: u64,
    states: &States,
    turns: &HashMap<SeqId, TurnPlan>,
    cursor_segments: impl IntoIterator<Item = &'a Arc<Segment>>,
    inflight: u64,
) -> u64 {
    let mut seen = HashSet::new();
    let states_bytes = states.held_bytes_into(&mut seen);
    let mut held = 0u64;
    for t in turns.values() {
        held = held.saturating_add(t.turn.held_bytes());
        t.turn.insert_held_shared_ids(&mut seen);
    }
    let cursor_extra = cursor_exclusive_bytes(cursor_segments, &mut seen);
    owners_bytes
        .saturating_add(states_bytes)
        .saturating_add(held)
        .saturating_add(cursor_extra)
        .saturating_add(inflight)
}

fn state_ram_budget_base_with<'a>(
    total_budget: u64,
    owners_bytes: u64,
    turns: &HashMap<SeqId, TurnPlan>,
    cursor_segments: impl IntoIterator<Item = &'a Arc<Segment>>,
) -> u64 {
    let mut seen_turns = HashSet::new();
    let mut held = 0u64;
    for t in turns.values() {
        held = held.saturating_add(t.turn.held_bytes());
        t.turn.insert_held_shared_ids(&mut seen_turns);
    }
    let cursor_extra = cursor_exclusive_bytes(cursor_segments, &mut seen_turns);
    total_budget.saturating_sub(
        owners_bytes
            .saturating_add(held)
            .saturating_add(cursor_extra),
    )
}

/// Bytes of `adapter`'s blocks.
fn block_bytes(adapter: &PagedKVCacheAdapter) -> u64 {
    u64::from(adapter.block_capacity()) * adapter.bytes_per_block().unwrap_or(0)
}

/// Routed experts one row picks over the trunk's streamed layers.
fn picks_per_row(store: &Store) -> u64 {
    let cfg = store.model.cfg();
    let layers = cfg.trunk().iter().filter(|l| !l.dense_ffn).count();
    (cfg.moe.n_used * layers) as u64
}

/// A decode wave's counters at its start.
struct WaveClock {
    counters: Counters,
    evals: u64,
    t0: Instant,
}

impl WaveClock {
    fn start(store: &Store) -> Self {
        Self {
            counters: Counters::now(&store.bank, &store.table),
            evals: stats::evals(),
            t0: Instant::now(),
        }
    }

    /// The wave of `rows` into `waves`, and its line into the stats file.
    fn record(self, store: &Store, rows: &[Rows<'_>], waves: &mut stats::WaveLog) {
        let owners: Vec<(SeqId, usize)> = rows.iter().map(|r| (r.seq, r.ids.len())).collect();
        let sample = WaveSample {
            owners: &owners,
            picks_per_row: picks_per_row(store),
            counters: Counters::now(&store.bank, &store.table).since(&self.counters),
            evals: stats::evals().saturating_sub(self.evals),
            secs: self.t0.elapsed().as_secs_f64(),
        };
        waves.record(&sample);
        if std::env::var_os(stats::STATS_ENV).is_some()
            && let Err(e) = stats::emit(&sample.json())
        {
            tracing::warn!("hy_v4_flash stats: {e}");
        }
    }
}

/// An empty owner cell, with an empty draft when the MTP layer is loaded.
fn new_cell(store: &Store, mtp: Option<&MtpLayer>) -> Result<OwnerCell> {
    OwnerCell::new(store.model.cfg(), mtp.map(|m| m.new_draft(store.ctx)))
}

/// One owner's rows of a step.
pub struct Rows<'a> {
    pub seq: SeqId,
    pub ids: &'a [u32],
    pub logits: Logits,
    pub hidden: bool,
    pub topk: bool,
}

/// The wave's owners: their taken cells, the pool, their slot maps.
struct PagedOwners<'a> {
    adapter: &'a mut PagedKVCacheAdapter,
    rows: &'a [Rows<'a>],
    cells: &'a mut [OwnerCell],
    starts: &'a [usize],
    maps: &'a [SlotMap],
    run_mtp: bool,
    embeds: Option<&'a MxArray>,
    positions_3d: Option<&'a [[i64; 3]]>,
    indexer_meta: Option<super::indexer::WaveIndexerBatchMeta>,
    indexer_meta_built: bool,
}

impl WaveOwners for PagedOwners<'_> {
    fn count(&self) -> usize {
        self.rows.len()
    }

    fn ids(&self, owner: usize) -> &[u32] {
        self.rows.get(owner).map_or(&[], |r| r.ids)
    }

    fn history(&self, owner: usize) -> &[u32] {
        let (Some(r), Some(&start)) = (self.rows.get(owner), self.starts.get(owner)) else {
            return &[];
        };
        let t = self.adapter.request_tokens_for(r.seq).unwrap_or(&[]);
        &t[..start.min(t.len())]
    }

    fn want(&self, owner: usize) -> Want {
        match (self.rows.get(owner), self.cells.get(owner)) {
            (Some(r), Some(c)) => Want {
                logits: r.logits,
                hidden: r.hidden || (self.run_mtp && c.draft().is_some()),
                topk: r.topk,
            },
            _ => Want::STATE,
        }
    }

    fn embeds(&self) -> Option<&MxArray> {
        self.embeds
    }

    fn rope_delta(&self, owner: usize) -> i64 {
        self.cells.get(owner).map_or(0, OwnerCell::rope_delta)
    }

    fn positions_3d(&self) -> Option<&[[i64; 3]]> {
        self.positions_3d
    }

    fn is_paged(&self) -> bool {
        true
    }

    fn core(&mut self, owner: usize, call: Core<'_>) -> Result<MxArray> {
        let seq = self
            .rows
            .get(owner)
            .map(|r| r.seq)
            .ok_or_else(|| bad(format!("owner {owner} of the wave")))?;
        let map = self
            .maps
            .get(owner)
            .ok_or_else(|| bad(format!("no slot map for owner {owner}")))?;
        let l = call.blk.layer();
        let part = self
            .cells
            .get_mut(owner)
            .and_then(|c| c.layers_mut().get_mut(l))
            .ok_or_else(|| bad(format!("owner {owner} has no layer {l}")))?;
        let mla = call.blk.mla();
        match part {
            CellLayer::Window(ring) => {
                mla.core_sliding_for(&call.w.attn, call.p, call.start, ring, call.kind)
            }
            CellLayer::Index(state) => {
                let (Some(indexer), Some(weights)) = (call.blk.indexer(), call.w.indexer.as_ref())
                else {
                    return Err(bad(format!(
                        "layer {l}: an indexed cell on a layer without one"
                    )));
                };
                self.adapter.activate_request(seq).map_err(bad)?;
                let floor = u32::try_from(call.start).map_err(|_| bad("position exceeds u32"))?;
                let mut pool = PagedPool {
                    adapter: &mut *self.adapter,
                    floor,
                    slots: map,
                };
                let mut ix = PagedIndexing {
                    indexer,
                    weights,
                    state,
                    kind: call.kind,
                };
                mla.core_indexed_paged_with_topk_pre_pos(
                    &call.w.attn,
                    call.p,
                    call.start,
                    &mut pool,
                    &mut ix,
                    call.topk_out,
                    call.topk_last_row_only,
                    call.indexer_pre,
                    call.indexer_pos,
                )
            }
        }
    }

    fn core_indexed_wave(
        &mut self,
        wave: &Wave,
        blk: &Block,
        w: &LayerWeights,
        p: &Projected,
        pre: &PrecomputedIndexer,
        topk_sink: Option<(&mut [Option<MxArray>], bool)>,
    ) -> Result<Option<Vec<MxArray>>> {
        let n_owners = wave.owners();
        if self.positions_3d.is_some()
            || n_owners < 2
            || self.rows.len() != n_owners
            || self.cells.len() != n_owners
            || self.maps.len() != n_owners
        {
            return Ok(None);
        }
        let (Some(indexer), Some(weights)) = (blk.indexer(), w.indexer.as_ref()) else {
            return Ok(None);
        };
        let l = blk.layer();
        let mut common_pool_layer: Option<u32> = None;
        for cell in self.cells.iter() {
            let Some(CellLayer::Index(st)) = cell.layers().get(l) else {
                return Ok(None);
            };
            match common_pool_layer {
                None => common_pool_layer = Some(st.layer()),
                Some(prev) if prev == st.layer() => {}
                Some(_) => return Ok(None),
            }
        }
        let Some(pool_layer) = common_pool_layer else {
            return Ok(None);
        };

        // 1. Write each owner's latent KV rows into the shared paged pool layer.
        let mut owner_ps = Vec::with_capacity(n_owners);
        let mut owner_pres = Vec::with_capacity(n_owners);
        for (i, span) in wave.spans().iter().enumerate() {
            let po = p.owner(wave, i)?;
            let pre_i = pre.owner(wave, i)?;
            let seq = self.rows[i].seq;
            self.adapter.activate_request(seq).map_err(bad)?;
            let base = u32::try_from(span.start).map_err(|_| bad("position exceeds u32"))?;
            if let Some((k0, k1)) = &po.kv_split {
                paged::write_latent_split(self.adapter, pool_layer, k0, k1, base, base)?;
            } else {
                paged::write_latent(self.adapter, pool_layer, &po.kv, base, base)?;
            }
            owner_ps.push(po);
            owner_pres.push(pre_i);
        }

        // 2. Run batched paged indexer update + score + top-k across all owners.
        // Hoist wave-wide indexer batch metadata once on the first indexed layer
        // and reuse across all remaining indexed layers of this wave.
        let tp_ix = stats::prof_start();
        if !self.indexer_meta_built {
            let lane_specs: Vec<(SeqId, usize, usize)> = self
                .rows
                .iter()
                .zip(wave.spans())
                .map(|(r, span)| (r.seq, span.start, span.rows))
                .collect();
            self.indexer_meta = indexer.build_paged_batch_meta(&lane_specs, self.adapter)?;
            self.indexer_meta_built = true;
        }
        let slot_lists = {
            let rope_deltas: Vec<i64> = self.cells.iter().map(OwnerCell::rope_delta).collect();
            let mut batch_lanes = Vec::with_capacity(n_owners);
            for (((r, span), (po, pre_i)), (cell, map)) in self
                .rows
                .iter()
                .zip(wave.spans())
                .zip(owner_ps.iter().zip(&owner_pres))
                .zip(self.cells.iter_mut().zip(self.maps))
            {
                let Some(CellLayer::Index(state)) = cell.layers_mut().get_mut(l) else {
                    return Err(bad(format!(
                        "layer {l}: an indexed cell missing for owner {}",
                        r.seq
                    )));
                };
                batch_lanes.push(PagedBatchLane {
                    seq: r.seq,
                    x: &po.x,
                    qr: &po.qr,
                    start: span.start,
                    pre: Some(pre_i),
                    state,
                    slots: map,
                });
            }
            indexer.select_paged_slots_batch_with_meta_deltas(
                weights,
                &mut batch_lanes,
                self.adapter,
                wave.kind(),
                self.indexer_meta.as_ref(),
                Some(&rope_deltas),
            )?
        };
        if let Some((topk_slots, last_only)) = topk_sink {
            for (i, slots) in slot_lists.iter().enumerate() {
                if self.want(i).topk {
                    let captured = if last_only && slots.shape_at(0)? > 1 {
                        let r = slots.shape_at(0)?;
                        let c = slots.shape_at(1)?;
                        slots.slice(&[r - 1, 0], &[r, c])?
                    } else {
                        slots.clone()
                    };
                    topk_slots[i] = Some(captured);
                }
            }
        }
        if tp_ix.is_some() {
            let slot_refs: Vec<&MxArray> = slot_lists.iter().collect();
            stats::prof_end(stats::Phase::Indexer, tp_ix, &slot_refs)?;
        }

        // 3. Run sparse MLA attention over the shared paged KV pool planes.
        // When every owner has the same `kmax` (always true once all lanes are
        // sparse), stack `slot_lists` and execute one batched attention kernel
        // directly over `p.q [M, H, 576]` (bitwise identical per row since
        // `n_splits` depends only on `(H, kmax)` and each query row runs
        // independently).
        let tp_sp = stats::prof_start();
        let (k, v) = paged::planes(self.adapter, pool_layer)?;
        let g = blk.mla().geometry();
        let first_kmax = slot_lists[0].shape_at(1)?;
        let uniform_kmax = slot_lists
            .iter()
            .skip(1)
            .all(|s| s.shape_at(1).ok() == Some(first_kmax));
        let outs = if uniform_kmax {
            let slots_all = MxArray::concatenate_many(slot_lists.iter().collect(), Some(0))?;
            let o_all = gather_sink_attention_rows_split_q_for(
                &p.q,
                p.q_pe.as_ref(),
                KeyRows::Split(&k, &v),
                &slots_all,
                g.kv_lora as i64,
                &w.attn.sinks,
                g.scale,
                wave.kind(),
            )?;
            vec![o_all]
        } else {
            let mut outs = Vec::with_capacity(n_owners);
            for (po, slots) in owner_ps.iter().zip(&slot_lists) {
                outs.push(gather_sink_attention_rows_split_q_for(
                    &po.q,
                    po.q_pe.as_ref(),
                    KeyRows::Split(&k, &v),
                    slots,
                    g.kv_lora as i64,
                    &w.attn.sinks,
                    g.scale,
                    wave.kind(),
                )?);
            }
            outs
        };
        if tp_sp.is_some() {
            let out_refs: Vec<&MxArray> = outs.iter().collect();
            stats::prof_end(stats::Phase::Sparse, tp_sp, &out_refs)?;
        }
        Ok(Some(outs))
    }
}

/// One step's fixed inputs.
struct Run<'a> {
    model: &'a Model,
    mtp: Option<&'a MtpLayer>,
    kind: RowKind,
    row_cap: usize,
    cancel: Option<&'a dyn Fn(usize) -> bool>,
    capture_topk: Option<TopkCapture<'a>>,
    async_head: bool,
    embeds: Option<&'a MxArray>,
    positions_3d: Option<&'a [[i64; 3]]>,
}

impl Run<'_> {
    /// Records every owner's ids, runs the wave and the MTP rows it closes,
    /// advances the cells. `recorded` counts the owners whose ids the pool
    /// recorded (the caller rolls them back on error).
    fn step(
        &self,
        adapter: &mut PagedKVCacheAdapter,
        rows: &[Rows<'_>],
        cells: &mut [OwnerCell],
        starts: &[usize],
        recorded: &mut usize,
    ) -> Result<Vec<Output>> {
        for (r, &start) in rows.iter().zip(starts) {
            adapter.activate_request(r.seq).map_err(bad)?;
            if adapter.request_tokens().len() != start {
                return Err(bad(format!(
                    "owner {}: the pool holds {} rows, its cell {start}",
                    r.seq,
                    adapter.request_tokens().len()
                )));
            }
            adapter.record_tokens(r.ids).map_err(bad)?;
            *recorded += 1;
        }
        let spans: Vec<(usize, usize)> = rows
            .iter()
            .zip(starts)
            .map(|(r, &s)| (s, r.ids.len()))
            .collect();
        let cap = (self.kind == RowKind::Decode).then_some(self.row_cap);
        let wave = Wave::new(self.kind, &spans, cap)?;
        let outs = if super::cuda_forward::can_run_paged_wave_cuda(
            self.model,
            adapter,
            rows,
            cells,
            starts,
            &wave,
            self.embeds,
            self.positions_3d,
        ) {
            super::cuda_forward::forward_paged_wave_cuda(
                self.model,
                adapter,
                rows,
                cells,
                starts,
                &wave,
                self.embeds,
                self.positions_3d,
                self.mtp.is_some(),
                self.cancel,
                self.capture_topk,
                self.async_head,
            )?
        } else {
            let mut maps = Vec::with_capacity(rows.len());
            for r in rows {
                adapter.activate_request(r.seq).map_err(bad)?;
                maps.push(SlotMap::of(adapter)?);
            }
            self.model.wave_with_topk_async_head(
                &mut PagedOwners {
                    adapter: &mut *adapter,
                    rows,
                    cells: &mut *cells,
                    starts,
                    maps: &maps,
                    run_mtp: self.mtp.is_some(),
                    embeds: self.embeds,
                    positions_3d: self.positions_3d,
                    indexer_meta: None,
                    indexer_meta_built: false,
                },
                &wave,
                self.cancel,
                None,
                self.capture_topk,
                self.async_head,
            )?
        };
        let defer_sync = self.async_head
            && self.model.bank_is_direct()
            && self.kind.is_decode()
            && !stats::profiling();
        if defer_sync {
            adapter.async_eval_pending_pool_writes().map_err(bad)?;
        } else {
            adapter.eval_pending_pool_writes().map_err(bad)?;
        }
        for (cell, r) in cells.iter_mut().zip(rows) {
            cell.advance(r.ids)?;
        }
        if let Some(m) = self.mtp {
            let tp_mtp = stats::prof_start();
            let _scope = stats::DeferScope::enter();
            let use_lazy = m.cuda_fast_active();
            let mut rollbacks: Vec<(usize, DraftRollback)> = Vec::new();
            let mut staged_seeds: Vec<(usize, Vec<(usize, MxArray)>)> = Vec::new();
            let lazy_commit_lanes = if use_lazy {
                cells
                    .iter()
                    .zip(rows)
                    .zip(starts)
                    .filter(|((cell, r), start)| {
                        cell.draft().is_some() && lag(**start, r.ids.len()).rows > 0
                    })
                    .count()
            } else {
                0
            };
            let mtp_res: Result<()> = (|| {
                if use_lazy && lazy_commit_lanes >= 2 {
                    let mut pending_commits: Vec<(usize, MxArray, &[u32])> =
                        Vec::with_capacity(lazy_commit_lanes);
                    for (i, ((cell, r), (out, &start))) in cells
                        .iter()
                        .zip(rows)
                        .zip(outs.iter().zip(starts))
                        .enumerate()
                    {
                        let Some(d) = cell.draft() else {
                            continue;
                        };
                        if d.len() + 1 != start.max(1) {
                            return Err(bad(format!(
                                "owner {}: {} draft rows for a step at {start}",
                                r.seq,
                                d.len()
                            )));
                        }
                        let h = out
                            .hidden
                            .as_ref()
                            .ok_or_else(|| bad("the wave returned no hidden rows"))?;
                        let n = r.ids.len();
                        let l = lag(start, n);
                        let seeds = super::mtp::Seeds::copies(h, start)?;
                        staged_seeds.push((i, seeds));
                        if l.rows > 0 {
                            let dim = h.shape_at(1)?;
                            let body = (n > 1)
                                .then(|| h.slice(&[0, 0], &[n as i64 - 1, dim]))
                                .transpose()?;
                            let hs = match (l.seed, body) {
                                (true, body) => {
                                    let seed = d.seed(l.at).ok_or_else(|| {
                                        bad(format!("no seed for trunk row {}", l.at))
                                    })?;
                                    match body {
                                        Some(b) => MxArray::concatenate(seed, &b, 0)?,
                                        None => seed.clone(),
                                    }
                                }
                                (false, Some(b)) => b,
                                (false, None) => {
                                    return Err(bad("a lag of rows without hidden rows"));
                                }
                            };
                            rollbacks.push((i, DraftRollback::capture(d, l.rows, true)?));
                            pending_commits.push((i, hs, &r.ids[n - l.rows..]));
                        }
                    }
                    let mut drafts: Vec<&mut super::mtp::Draft> =
                        Vec::with_capacity(pending_commits.len());
                    let mut cursor = 0usize;
                    for (cell_idx, cell) in cells.iter_mut().enumerate() {
                        if cursor < pending_commits.len() && pending_commits[cursor].0 == cell_idx {
                            let d = cell
                                .draft_mut()
                                .ok_or_else(|| bad("owner lost draft during batched MTP commit"))?;
                            drafts.push(d);
                            cursor += 1;
                        }
                    }
                    let commit_hs: Vec<MxArray> = pending_commits
                        .iter()
                        .map(|(_, hs, _)| hs.clone())
                        .collect();
                    let commit_ids: Vec<&[u32]> =
                        pending_commits.iter().map(|(_, _, ids)| *ids).collect();
                    super::cuda_forward::mtp_commit_batch_cuda_with_flush(
                        m,
                        self.model,
                        &mut drafts,
                        &commit_hs,
                        &commit_ids,
                        false,
                    )?;
                } else {
                    for (i, ((cell, r), (out, &start))) in cells
                        .iter_mut()
                        .zip(rows)
                        .zip(outs.iter().zip(starts))
                        .enumerate()
                    {
                        let Some(d) = cell.draft_mut() else {
                            continue;
                        };
                        if d.len() + 1 != start.max(1) {
                            return Err(bad(format!(
                                "owner {}: {} draft rows for a step at {start}",
                                r.seq,
                                d.len()
                            )));
                        }
                        let h = out
                            .hidden
                            .as_ref()
                            .ok_or_else(|| bad("the wave returned no hidden rows"))?;
                        if use_lazy {
                            let lag_rows = lag(start, r.ids.len()).rows;
                            if lag_rows > 0 {
                                rollbacks.push((i, DraftRollback::capture(d, lag_rows, true)?));
                            }
                            let seeds = lag_chunk_lazy_staged(m, self.model, d, start, r.ids, h)?;
                            staged_seeds.push((i, seeds));
                        } else {
                            lag_chunk(m, self.model, d, start, r.ids, h)?;
                        }
                    }
                }
                if self.kind.is_decode() && !stats::profiling() {
                    stats::async_flush("hy_v4_flash MTP lag async")?;
                } else {
                    stats::flush("hy_v4_flash MTP lag")?;
                }
                Ok(())
            })();
            if let Err(e) = mtp_res {
                if !rollbacks.is_empty() {
                    crate::array::synchronize();
                    for (i, rb) in rollbacks {
                        if let Some(d) = cells[i].draft_mut() {
                            rb.restore(d);
                        }
                    }
                }
                return Err(e);
            }
            for (i, seeds) in staged_seeds {
                if let Some(d) = cells[i].draft_mut() {
                    d.seeds_mut().extend(seeds);
                }
            }
            stats::prof_end(stats::Phase::Mtp, tp_mtp, &[])?;
        }
        Ok(outs)
    }
}

/// Whether live CUDA fast mode should defer synchronous `top_up_disk` /
/// `disk.top_up` D2H KV block copies while a turn is actively running.
fn defer_active_disk_top_up(p: &Paged) -> bool {
    !cfg!(any(test, feature = "test-hooks"))
        && super::cuda_forward::cuda_fast_enabled()
        && (p.busy.is_live() || p.in_chat_barrier)
}

/// The disk learns of `seq`'s state `id` at `row` (a replay state when
/// `replay`, a persistent prompt/structural head when `head`) and copies out
/// what it owes (deferred until turn close / idle on live CUDA fast mode).
fn disk_published(p: &mut Paged, seq: SeqId, row: usize, id: u64, replay: Option<u64>, head: bool) {
    let defer = defer_active_disk_top_up(p);
    let Paged {
        disk,
        states,
        adapter,
        ..
    } = p;
    let Some(disk) = disk.as_mut() else {
        return;
    };
    disk.drops(states.dropped());
    let draft = states.get(id).and_then(|s| s.draft.as_ref());
    disk.published_with_head(states.store(), seq, row, draft, replay, head);
    if !defer {
        disk.top_up(seq, &mut PoolBlocks(adapter));
    }
}

/// `seq`'s lineage `tokens[..row]` keyed by `keys` owes the disk its
/// chain from now on.
pub(super) fn disk_start(
    p: &mut Paged,
    seq: SeqId,
    tokens: &[u32],
    keys: &[Vec<u64>],
    salt: u64,
    row: usize,
) {
    let Some(disk) = p.disk.as_mut() else {
        return;
    };
    let blocks = row / BLOCK_ROWS;
    if blocks == 0 || keys.len() < blocks || tokens.len() < row {
        return;
    }
    let hot = compute_paged_prefix_block_hashes(
        tokens,
        row as u32,
        BLOCK_ROWS as u32,
        &keys[..blocks],
        salt,
    )
    .unwrap_or_default();
    disk.start(seq, &tokens[..row], keys, &hot, salt);
}

/// Grows an extent-backed paged pool before restoring cold KV blocks below `row`
/// (a no-op when the pool is already at `max_total_blocks` or all blocks are hot).
pub(super) fn grow_for_restore(
    adapter: &mut PagedKVCacheAdapter,
    tokens: &[u32],
    keys: &[Vec<u64>],
    salt: u64,
    row: usize,
) {
    let can_grow = adapter
        .block_telemetry()
        .is_ok_and(|t| t.total_blocks < t.max_total_blocks);
    if !can_grow {
        return;
    }
    let blocks = row / BLOCK_ROWS;
    if blocks == 0 || keys.len() < blocks || tokens.len() < row {
        return;
    }
    let hot = compute_paged_prefix_block_hashes(
        tokens,
        row as u32,
        BLOCK_ROWS as u32,
        &keys[..blocks],
        salt,
    )
    .unwrap_or_default();
    let cached = hot
        .iter()
        .take_while(|&&hash| adapter.prefix_cached(hash))
        .count();
    let missing = blocks.saturating_sub(cached);
    if missing > 0 {
        adapter.grow_for(u32::try_from(missing).unwrap_or(u32::MAX));
    }
}

/// `seq`'s turn ended: its turn state publishes under write-path keys, its
/// blocks below registered under them, and the owner keeps the keys of its
/// cell's whole blocks for its next turn.
pub(super) fn publish_turn(
    p: &mut Paged,
    seq: SeqId,
    plan: &mut TurnPlan,
    state_budget: u64,
) -> Option<u64> {
    let kv_end = p.owners.get(seq).map(OwnerCell::len)?;
    let tokens = p.live_tokens(seq).to_vec();
    if tokens.len() != kv_end {
        return None;
    }
    let keys = turn_keys(&tokens, &plan.keys, kv_end, plan.nonce);
    p.lines.insert(
        seq,
        super::prefix_state::live_line_keys(&tokens, &plan.keys, kv_end, plan.nonce),
    );
    let (at, state) = plan.turn.close(kv_end)?;
    let (row, salt) = (at.row, plan.salt);
    let blocks = row / BLOCK_ROWS;
    if keys.len() < blocks {
        return None;
    }
    if let Err(e) = Requests::register(&mut p.adapter, seq, row, &keys[..blocks], salt) {
        tracing::warn!("hy_v4_flash turn state blocks below {row}: {}", e.reason);
        return None;
    }
    let key = Key {
        tokens: &tokens[..row],
        keys: &keys[..blocks],
        salt,
    };
    let cap = p.state_ram_budget(state_budget);
    match p.states.publish_within(key, state, Kind::Turn, Some(cap)) {
        Ok(Some(id)) => {
            p.published += 1;
            plan.last_published_id = Some(id);
            disk_start(p, seq, &tokens, &keys, salt, row);
            disk_published(p, seq, row, id, Some(id), false);
            Some(id)
        }
        Ok(None) => {
            tracing::debug!(
                "hy_v4_flash turn state at {row} skipped: state_ram_budget={cap} \
                 (total={state_budget}, owners={}, held={})",
                p.owners.bytes(),
                p.turns.values().map(|t| t.turn.held_bytes()).sum::<u64>(),
            );
            None
        }
        Err(e) => {
            tracing::warn!("hy_v4_flash turn state at {row}: {}", e.reason);
            None
        }
    }
}

/// Remaining RAM state byte cap during an SSD restore at `row`, after
/// reserving the extra live owner bytes `OwnerCell::from_state` will allocate
/// on top of `current_owner_bytes`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn restore_ram_cap(
    state_ram_budget: u64,
    current_owner_bytes: u64,
    row: usize,
    owner_base: u64,
    mtp_row: u64,
) -> u64 {
    restore_ram_cap_inner(
        state_ram_budget,
        current_owner_bytes,
        row,
        owner_base,
        mtp_row,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn restore_ram_cap(
    state_ram_budget: u64,
    current_owner_bytes: u64,
    row: usize,
    owner_base: u64,
    mtp_row: u64,
) -> u64 {
    restore_ram_cap_inner(
        state_ram_budget,
        current_owner_bytes,
        row,
        owner_base,
        mtp_row,
    )
}

fn restore_ram_cap_inner(
    state_ram_budget: u64,
    current_owner_bytes: u64,
    row: usize,
    owner_base: u64,
    mtp_row: u64,
) -> u64 {
    let restored_owner_extra = owner_base
        .saturating_add(mtp_row.saturating_mul(row as u64))
        .saturating_sub(current_owner_bytes);
    state_ram_budget.saturating_sub(restored_owner_extra)
}

mod restore_budget_vis {
    /// Budget terms for reserving both the restored state and live owner cell
    /// during an SSD resume.
    #[derive(Clone, Copy)]
    pub struct RestoreBudget {
        pub total: u64,
        pub owner_base: u64,
        pub mtp_row: u64,
        pub trunk_owner_base: u64,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use restore_budget_vis::RestoreBudget;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use restore_budget_vis::RestoreBudget;

impl RestoreBudget {
    /// Owner allowance `(owner_base, mtp_row)`: trunk-only (`(trunk_owner_base, 0)`)
    /// whenever the restored owner carries no MTP draft (media checkpoint or media
    /// turn), else the full native MTP owner allowance.
    pub fn owner_terms(&self, trunk_only: bool) -> (u64, u64) {
        if trunk_only {
            (self.trunk_owner_base, 0)
        } else {
            (self.owner_base, self.mtp_row)
        }
    }
}

/// The deepest state on disk only that `prompt` resumes from past `hit`,
/// whose chain is whole, read back and given its RAM copy within `budget`
/// (accounting for both the restored state and live owner cell, and never
/// evicting `hit`'s RAM fallback); at most two disk reads are attempted
/// (metadata-only discards and pre-decode budget skips do not consume read
/// attempts), and one that does not read back goes with its object. `None`
/// keeps `hit`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resume_from_disk(
    p: &mut Paged,
    seq: SeqId,
    prompt: Key<'_>,
    hit: Option<(u64, usize)>,
    budget: RestoreBudget,
    is_media_turn: bool,
) -> Option<(u64, usize)> {
    resume_from_disk_inner(p, seq, prompt, hit, budget, is_media_turn)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resume_from_disk(
    p: &mut Paged,
    seq: SeqId,
    prompt: Key<'_>,
    hit: Option<(u64, usize)>,
    budget: RestoreBudget,
    is_media_turn: bool,
) -> Option<(u64, usize)> {
    resume_from_disk_inner(p, seq, prompt, hit, budget, is_media_turn)
}

fn resume_from_disk_inner(
    p: &mut Paged,
    seq: SeqId,
    prompt: Key<'_>,
    hit: Option<(u64, usize)>,
    budget: RestoreBudget,
    is_media_turn: bool,
) -> Option<(u64, usize)> {
    let floor = hit.map_or(0, |h| h.1);
    let protect = hit.map(|h| h.0);
    let found = p.states.disk_only_above(prompt, floor);
    let mut tried_reads = 0usize;
    for (id, row) in found {
        if tried_reads >= 2 {
            break;
        }
        let (key, extra) = {
            let entry = p.states.store().get(id)?;
            (entry.disk()?.key, entry.extra_keys().to_vec())
        };
        let segments = {
            let Paged {
                disk,
                states,
                adapter,
                ..
            } = &mut *p;
            let disk = disk.as_mut()?;
            let segments = disk.chain_whole(prompt.tokens, &extra, prompt.salt, row, &|h| {
                adapter.prefix_cached(h)
            });
            let Some(segments) = segments else {
                disk.discard(states.store_mut(), id);
                continue;
            };
            segments
        };
        let is_media_state = super::prefix_state::any_image(&extra);
        let need = p.disk.as_ref()?.state_bytes_for(row, is_media_state);
        let (owner_base, mtp_row) = budget.owner_terms(is_media_turn || is_media_state);
        let cap = p.restore_state_ram_budget(budget.total, seq, row, owner_base, mtp_row);
        if !p.states.reserve_for_promote(id, need, cap, protect) {
            continue;
        }
        tried_reads += 1;
        let Paged { disk, states, .. } = &mut *p;
        let disk = disk.as_mut()?;
        match disk.read_state(
            states.store_mut(),
            key,
            row,
            &extra,
            &segments,
            SEGMENT_BOUND,
        ) {
            Read::State(s) => {
                if !states.promote_within(id, s, Some(cap), protect) {
                    continue;
                }
                tracing::debug!(
                    row,
                    prompt = prompt.tokens.len(),
                    "hy_v4_flash: read a stored state back from disk"
                );
                return Some((id, row));
            }
            Read::Busy | Read::Io => return None,
            Read::Failed => {
                states.store_mut().remove(id);
            }
        }
    }
    None
}

/// `seq` is about to be cut to `len`: its turn state past `len` goes, its
/// stored states past `len` go unless their chain stays cached, and the
/// disk stops copying blocks it no longer holds.
fn forget_above(p: &mut Paged, seq: SeqId, len: usize) {
    let Paged {
        adapter,
        states,
        turns,
        disk,
        ..
    } = p;
    if let Some(plan) = turns.get_mut(&seq) {
        plan.turn.cut(len);
        if let Some(tokens) = adapter.request_tokens_for(seq) {
            let adapter = &*adapter;
            states.cut(tokens, plan.salt, len, &|h| adapter.prefix_cached(h));
        }
    }
    if let Some(disk) = disk.as_mut() {
        disk.cut(seq, len);
    }
}

/// A publishing turn of `seq` whose cell has reached or passed a new block row
/// keeps the cell's state at that block row as its turn state candidate.
pub(super) fn hold_turn_state(p: &mut Paged, seq: SeqId, mtp_loaded: bool) {
    let target = {
        let Some(plan) = p.turns.get(&seq).filter(|t| t.publish) else {
            return;
        };
        let Some(cell) = p.owners.get(seq) else {
            return;
        };
        let target = super::prefill::turn_row(cell.len());
        if target == 0 || !plan.turn.wants(target) {
            return;
        }
        target
    };
    let Some(cell) = p.owners.get_mut(seq) else {
        return;
    };
    let state = if target == cell.len() {
        cell.state()
    } else {
        cell.state_at(target)
    };
    match state {
        Ok(Some(s)) if !mtp_loaded || s.draft.is_some() || s.is_media() => {
            if let Some(plan) = p.turns.get_mut(&seq) {
                plan.turn.hold(s);
            }
        }
        Ok(Some(_) | None) => {}
        Err(e) => tracing::warn!("hy_v4_flash turn state of owner {seq}: {}", e.reason),
    }
}

/// Flush any lazy native pool-write graphs while a sequence still owns its
/// physical pages, draining GPU streams before releasing pages back to the
/// pool so recycled blocks can never race with deferred writes.
fn drain_paged_writes_before_release(adapter: &mut PagedKVCacheAdapter) {
    Stream::generation().synchronize();
    Stream::default(DeviceType::Gpu).synchronize();
    if adapter.eval_pending_pool_writes().is_err() {
        adapter.discard_pending_pool_writes();
    }
    crate::array::synchronize();
}

/// Ensure `seq` is selected as the active request in `p.adapter`, calling
/// `begin_request` if a prior failed `prepare_turn` released its empty table.
fn ensure_adapter_active(p: &mut Paged, seq: SeqId) -> Result<()> {
    if p.adapter.block_table_for(seq).is_some() {
        p.adapter.activate_request(seq).map_err(bad)
    } else {
        if let Some(cell) = p.owners.get_mut(seq) {
            cell.bump_block_table_gen();
        }
        p.adapter.begin_request(seq).map_err(bad)
    }
}

/// Evict a single idle parked owner `victim` and release its live KV block
/// table while preserving all published prefix states (`p.states` + SSD),
/// cached KV prefix blocks, and the scheduler's history-only owner entry
/// (`owner_sequences`/`owner_states`) so a later `SessionContinue` transparently
/// restores from its published prefix checkpoint.
///
/// Returns `true` iff `victim`'s live block table (if any) was released
/// cleanly — or, when `victim` held no block table, its `OwnerCell` was
/// released. Returns `false` if `release_request_for` fails so callers never
/// spin on an unreleasable `live_seq_ids()` entry.
fn evict_idle_owner_parts(
    store: &Store,
    p: &mut Paged,
    waves: &mut WaveLog,
    victim: SeqId,
) -> bool {
    let had_table = p.adapter.block_table_for(victim).is_some();
    if had_table {
        drain_paged_writes_before_release(&mut p.adapter);
    }
    {
        let Paged { disk, adapter, .. } = p;
        if let Some(disk) = disk.as_mut() {
            disk.close(victim);
            if had_table && disk.owes_seq(victim) {
                disk.drain_seq_now(victim, &mut PoolBlocks(adapter));
            }
        }
    }
    if had_table && let Err(err) = p.adapter.release_request_for(victim) {
        tracing::warn!(
            "hy_v4_flash: could not release idle owner {victim} during barrier eviction: {err}"
        );
        return false;
    }
    if let Some(t) = p.turns.remove(&victim) {
        store.model.clear_prefill_engram_for_prompt(&t.prompt);
    }
    p.lines.remove(&victim);
    p.media_specs.remove(&victim);
    p.spec.open.remove(&victim);
    p.spec.dfly2_lanes.remove(&victim);
    if p.owners.active() == Some(victim) {
        p.saved.clear();
    }
    let had_cell = p.owners.release(victim).is_some();
    waves.forget(victim);
    had_table || had_cell
}

/// Trim idle parked owners while `p.owners.len() > p.lanes` inside an exclusive
/// barrier, keeping `keep_seq` intact.
fn evict_excess_idle_owners_parts(
    store: &Store,
    p: &mut Paged,
    waves: &mut WaveLog,
    keep_seq: SeqId,
) -> Result<()> {
    if !p.in_chat_barrier {
        return Ok(());
    }
    while p.owners.len() > p.lanes {
        let Some(victim) = p.evictable_idle_owners_lru(keep_seq).into_iter().next() else {
            return Err(bad(
                "every lane holds an owner; releaseCacheOwner or resetCaches before adding another session",
            ));
        };
        if !evict_idle_owner_parts(store, p, waves, victim) {
            return Err(bad(
                "every lane holds an owner; releaseCacheOwner or resetCaches before adding another session",
            ));
        }
    }
    if p.owners.active() == Some(keep_seq) {
        ensure_adapter_active(p, keep_seq)?;
    }
    Ok(())
}

enum BarrierHeadroom {
    /// `available >= required` (already or after growing the dynamic pool).
    Ready,
    /// Evicting this oldest LRU idle KV owner can advance toward `required`.
    Evict(SeqId),
    /// Even evicting every idle peer (plus probing minimum residual growth on
    /// a dynamic pool) cannot satisfy `required`.
    Unfulfillable,
}

/// Plan one growth-or-eviction step toward `required` available KV blocks
/// (`needed + held_blocks`).
///
/// - Tries dynamic pool growth on the first call AND whenever prior eviction
///   shrinks `shortfall` (so a smaller shortfall can fit under host headroom
///   without evicting another peer).
/// - Before evicting ANY peer, checks whether `available + reclaimable` (plus
///   minimum residual growth `try_grow_pool(min_growth)` if the pool is still
///   below `max_total_blocks`) can cover `required`. When host headroom caps
///   `total_blocks` below what is needed even after reclaiming all idle peers,
///   returns `Unfulfillable` without wiping healthy idle peers.
fn plan_barrier_kv_step(
    p: &mut Paged,
    keep_seq: SeqId,
    required: u32,
    prev_shortfall: &mut Option<u32>,
) -> BarrierHeadroom {
    let mut telemetry = p.adapter.block_telemetry().unwrap_or_default();
    let mut available = telemetry
        .free_blocks
        .saturating_add(telemetry.evictable_blocks);
    if available >= required {
        return BarrierHeadroom::Ready;
    }
    let shortfall = required.saturating_sub(available);
    if prev_shortfall.is_none_or(|prev| shortfall < prev) {
        *prev_shortfall = Some(shortfall);
        let before_total = telemetry.total_blocks;
        p.adapter.grow_for(required);
        telemetry = p.adapter.block_telemetry().unwrap_or_default();
        available = telemetry
            .free_blocks
            .saturating_add(telemetry.evictable_blocks);
        if available >= required {
            return BarrierHeadroom::Ready;
        }
        // On a dynamic pool with evictable prefix blocks, `grow_for(required)`
        // sizes growth against `free_blocks` only (preserving prefix cache).
        // If host headroom declined that larger grow, try growing by just the
        // smaller `shortfall` over `free + evictable` before evicting a live peer.
        let new_shortfall = required.saturating_sub(available);
        if telemetry.total_blocks == before_total
            && telemetry.evictable_blocks > 0
            && new_shortfall > 0
            && telemetry.total_blocks < telemetry.max_total_blocks
        {
            p.adapter.try_grow_pool(new_shortfall);
            telemetry = p.adapter.block_telemetry().unwrap_or_default();
            available = telemetry
                .free_blocks
                .saturating_add(telemetry.evictable_blocks);
            if available >= required {
                return BarrierHeadroom::Ready;
            }
        }
    }
    let victims = p.evictable_idle_kv_victims_lru(keep_seq);
    if victims.is_empty() {
        return BarrierHeadroom::Unfulfillable;
    }
    let reclaimable =
        u32::try_from(p.adapter.releasable_blocks_of(&victims).len()).unwrap_or(u32::MAX);
    let max_with_evictions = available.saturating_add(reclaimable);
    if max_with_evictions < required {
        let min_growth = required.saturating_sub(max_with_evictions);
        let grow_room = telemetry
            .max_total_blocks
            .saturating_sub(telemetry.total_blocks);
        if grow_room < min_growth || !p.adapter.try_grow_pool(min_growth) {
            return BarrierHeadroom::Unfulfillable;
        }
        telemetry = p.adapter.block_telemetry().unwrap_or_default();
        available = telemetry
            .free_blocks
            .saturating_add(telemetry.evictable_blocks);
        if available >= required {
            return BarrierHeadroom::Ready;
        }
        if available.saturating_add(reclaimable) < required {
            return BarrierHeadroom::Unfulfillable;
        }
    }
    BarrierHeadroom::Evict(victims[0])
}

/// Inside an exclusive chat barrier, ensure `keep_seq` has enough free or
/// evictable KV blocks (accounting for `held_blocks`) to cover `target_tokens`
/// BEFORE `continue_turn`, `record_tokens`, or `reserve_rows` can fail and drop
/// `keep_seq`'s live block table. Never evicts idle owners for a genuinely
/// oversize or host-headroom-unfulfillable request.
fn ensure_barrier_kv_headroom_parts(
    store: &Store,
    p: &mut Paged,
    waves: &mut WaveLog,
    keep_seq: SeqId,
    target_tokens: usize,
) -> Result<()> {
    if !p.in_chat_barrier {
        return Ok(());
    }
    let max_tokens = store.ctx.min(p.adapter.max_capacity_tokens() as usize);
    if target_tokens > max_tokens {
        return Ok(());
    }
    let mut prev_shortfall = None;
    loop {
        let have = p
            .adapter
            .block_table_for(keep_seq)
            .map_or(0, |t| t.num_blocks() as u32);
        let total = u32::try_from(target_tokens)
            .unwrap_or(u32::MAX)
            .div_ceil(p.adapter.block_size().max(1));
        let needed = total.saturating_sub(have);
        if needed == 0 {
            break;
        }
        let required = needed.saturating_add(p.adapter.held_blocks());
        match plan_barrier_kv_step(p, keep_seq, required, &mut prev_shortfall) {
            BarrierHeadroom::Ready | BarrierHeadroom::Unfulfillable => break,
            BarrierHeadroom::Evict(victim) => {
                if !evict_idle_owner_parts(store, p, waves, victim) {
                    break;
                }
                if p.adapter.block_table_for(keep_seq).is_some() {
                    p.adapter.activate_request(keep_seq).map_err(bad)?;
                }
            }
        }
    }
    Ok(())
}

/// Drops `seq`'s request, cell and plans after a step it cannot go back
/// from; `active` when it was the active owner.
fn lose(p: &mut Paged, seq: SeqId, active: bool) {
    tracing::warn!("hy_v4_flash: owner {seq} lost its cell in a failed step");
    let _ = p.adapter.release_request_for(seq);
    p.owners.release(seq);
    p.turns.remove(&seq);
    p.lines.remove(&seq);
    p.media_specs.remove(&seq);
    if let Some(disk) = p.disk.as_mut() {
        disk.close(seq);
    }
    p.spec.open.remove(&seq);
    p.spec.dfly2_lanes.remove(&seq);
    if active {
        p.saved.clear();
    }
}

/// Makes `was` the active owner again in the table and the pool.
fn reactivate(p: &mut Paged, was: Option<SeqId>) -> Result<()> {
    if let Some(seq) = was
        && p.owners.contains(seq)
    {
        p.owners
            .activate(seq, || Err(bad("the active cell vanished")))?;
        p.adapter.activate_request(seq).map_err(bad)?;
    }
    Ok(())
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

/// The flag's cancel read, per layer and per chunk.
fn cancelled(flag: &Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) -> bool {
    flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
}

impl Inner {
    pub fn paged(&self) -> Result<&Paged> {
        self.paged.as_ref().ok_or_else(no_pool)
    }

    pub fn paged_mut(&mut self) -> Result<&mut Paged> {
        self.paged.as_mut().ok_or_else(no_pool)
    }

    /// Runs one step over `rows` (distinct owners) with the cells out of the
    /// table. On error every owner goes back to its start; an owner whose
    /// cell cannot is released. A verify owner keeps its mark until its cut.
    /// `hold_turn` captures a block-row turn state candidate after the wave;
    /// speculative verify waves pass `false` and capture in [`Self::cut_owner`]
    /// once acceptance is decided.
    #[allow(clippy::too_many_arguments)]
    fn wave_rows(
        &mut self,
        rows: &[Rows<'_>],
        kind: RowKind,
        run_mtp: bool,
        hold_turn: bool,
        cancel: Option<&dyn Fn(usize) -> bool>,
        capture_topk: Option<TopkCapture<'_>>,
        async_head: bool,
    ) -> Result<Vec<Output>> {
        self.wave_rows_media(
            rows,
            kind,
            run_mtp,
            hold_turn,
            cancel,
            capture_topk,
            async_head,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn wave_rows_media(
        &mut self,
        rows: &[Rows<'_>],
        kind: RowKind,
        run_mtp: bool,
        hold_turn: bool,
        cancel: Option<&dyn Fn(usize) -> bool>,
        capture_topk: Option<TopkCapture<'_>>,
        async_head: bool,
        embeds: Option<&MxArray>,
        positions_3d: Option<&[[i64; 3]]>,
    ) -> Result<Vec<Output>> {
        let out = self.wave_once(
            rows,
            kind,
            run_mtp,
            hold_turn,
            cancel,
            capture_topk,
            async_head,
            embeds,
            positions_3d,
        );
        if kind.is_decode() {
            self.publish(None);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn wave_once(
        &mut self,
        rows: &[Rows<'_>],
        kind: RowKind,
        run_mtp: bool,
        hold_turn: bool,
        cancel: Option<&dyn Fn(usize) -> bool>,
        capture_topk: Option<TopkCapture<'_>>,
        async_head: bool,
        embeds: Option<&MxArray>,
        positions_3d: Option<&[[i64; 3]]>,
    ) -> Result<Vec<Output>> {
        let mut seen = HashSet::new();
        if rows.is_empty() || rows.iter().any(|r| !seen.insert(r.seq) || r.ids.is_empty()) {
            return Err(bad("a step needs distinct owners, each with rows"));
        }
        let Inner {
            store,
            drafter,
            paged,
            waves,
            ..
        } = self;
        let mtp = drafter.as_mtp();
        let run_mtp = run_mtp && mtp.is_some();
        let p = paged.as_mut().ok_or_else(no_pool)?;
        if p.in_chat_barrier && rows.len() == 1 {
            let seq = rows[0].seq;
            let start = p.owners.get(seq).map_or(0, OwnerCell::len);
            ensure_barrier_kv_headroom_parts(store, p, waves, seq, start + rows[0].ids.len())?;
        }
        let was = p.owners.active();
        let clock = kind.is_decode().then(|| WaveClock::start(store));
        let mut fresh = Vec::with_capacity(rows.len());
        for r in rows {
            fresh.push(if p.owners.contains(r.seq) {
                None
            } else {
                Some(new_cell(store, run_mtp.then_some(mtp).flatten())?)
            });
        }
        let mut cells = Vec::with_capacity(rows.len());
        for (r, made) in rows.iter().zip(fresh) {
            let mut cell = match made.or_else(|| p.owners.take(r.seq)) {
                Some(c) => c,
                None => return Err(bad(format!("owner {} lost its cell", r.seq))),
            };
            if !run_mtp && cell.draft().is_some() {
                cell.drop_draft();
            }
            cell.hold_mark(r.ids.len());
            cells.push(cell);
        }
        let starts: Vec<usize> = cells.iter().map(OwnerCell::len).collect();
        let run = Run {
            model: &store.model,
            mtp: if run_mtp { mtp } else { None },
            kind,
            row_cap: p.row_cap,
            cancel,
            capture_topk,
            async_head,
            embeds,
            positions_3d,
        };
        let mut recorded = 0;
        let out = run.step(&mut p.adapter, rows, &mut cells, &starts, &mut recorded);
        if out.is_err() && async_head {
            crate::array::synchronize();
        }
        let mut lost = Vec::new();
        for (i, (r, mut cell)) in rows.iter().zip(cells).enumerate() {
            if out.is_err() {
                let n = r.ids.len() as u32;
                let back = i >= recorded || p.adapter.rollback_last_tokens_for(r.seq, n).is_ok();
                if !back || !cell.rewind(starts[i], p.live_tokens(r.seq)) {
                    lost.push(r.seq);
                    continue;
                }
            } else if kind == RowKind::Prefill {
                cell.drop_mark();
            }
            p.owners.put(r.seq, cell)?;
        }
        for seq in lost {
            lose(p, seq, was == Some(seq));
        }
        if out.is_ok() && kind == RowKind::Decode && hold_turn {
            let mtp_loaded = drafter.is_mtp();
            for r in rows {
                hold_turn_state(p, r.seq, mtp_loaded);
            }
        }
        if let (Ok(_), Some(clock)) = (&out, clock) {
            clock.record(store, rows, waves);
        } else if out.is_ok() && kind == RowKind::Prefill {
            stats::emit_profile("prefill");
        }
        if let Some(seq) = was
            && p.owners.contains(seq)
        {
            p.owners
                .activate(seq, || Err(bad("the active cell vanished")))?;
            p.adapter.activate_request(seq).map_err(bad)?;
        }
        out
    }

    /// Bank and admission work due before the next step of a busy period:
    /// a period whose start was refused starts now or fails the step.
    fn safe_point(&mut self) -> Result<()> {
        let unleased = self
            .paged
            .as_ref()
            .is_some_and(|p| p.busy.is_live() && !self.in_turn);
        if unleased {
            self.begin()?;
            if let Some(p) = self.paged.as_mut() {
                p.safe.begun();
            }
        }
        if self.store.bank.is_direct() {
            return Ok(());
        }
        let Some(p) = self.paged.as_mut() else {
            return Ok(());
        };
        let due = p.safe.step();
        if let Err(e) = self.store.bank.safe_point(due.seed_reset) {
            tracing::warn!("hy_v4_flash safe point: {}", e.reason);
        }
        if !due.readmit {
            return Ok(());
        }
        let kv = p.pool_bytes() + p.state_bytes();
        let checked = self.store.recheck(kv);
        readmit(checked, || self.end())
    }

    /// Applies a busy-period edge: the lease at a begin and an end, a seed
    /// reset at the next safe point after a join.
    fn busy_edge(&mut self, edge: Edge) {
        match edge {
            Edge::Begin => {
                if let Err(e) = self.begin() {
                    tracing::warn!("hy_v4_flash busy period start: {}", e.reason);
                }
                if let Some(p) = self.paged.as_mut() {
                    p.safe.begun();
                }
            }
            Edge::Join => {
                if let Some(p) = self.paged.as_mut() {
                    p.safe.joined();
                }
            }
            Edge::End => {
                if let Some(p) = self.paged.as_mut() {
                    p.flush_disk_when_idle();
                }
                self.end();
            }
            Edge::None => {}
        }
    }

    /// The paged mode's cancel flag edge (`set_turn_cancel_flag`).
    pub(crate) fn paged_flag(&mut self, set: bool) {
        let edge = match self.paged.as_mut() {
            Some(p) => p.busy.flag(set),
            None => return,
        };
        self.busy_edge(edge);
    }

    /// Makes `seq` the active owner (a new one gets an empty cell).
    fn activate_row(&mut self, seq: SeqId) -> Result<()> {
        let Inner {
            store,
            drafter,
            paged,
            media_prefill,
            ..
        } = self;
        let p = paged.as_mut().ok_or_else(no_pool)?;
        if p.owners.active() != Some(seq) || !p.owners.contains(seq) {
            let is_media = media_prefill.is_some() || p.media_specs.contains_key(&seq);
            let mtp = if is_media { None } else { drafter.as_mtp() };
            p.owners.activate(seq, || new_cell(store, mtp))?;
            p.saved = p.live_tokens(seq).to_vec();
        }
        Ok(())
    }

    /// `seq`'s cell replaced by an empty one.
    pub(super) fn fresh_row(&mut self, seq: SeqId) -> Result<()> {
        let Inner {
            store,
            drafter,
            paged,
            media_prefill,
            ..
        } = self;
        let p = paged.as_mut().ok_or_else(no_pool)?;
        p.spec.dfly2_lanes.remove(&seq);
        p.owners.release(seq);
        let is_media = media_prefill.is_some() || p.media_specs.contains_key(&seq);
        let mtp = if is_media { None } else { drafter.as_mtp() };
        p.owners.activate(seq, || new_cell(store, mtp))?;
        Ok(())
    }

    /// Exclusive paged DFly2 prefill on `seq`: arms `dfly2_lanes[seq]` and
    /// captures `Dfly2Seed` on the final chunk.
    pub(super) fn prefill_rows_dfly2(&mut self, seq: SeqId, tokens: &[u32]) -> Result<MxArray> {
        self.paged_mut()?
            .spec
            .dfly2_lanes
            .insert(seq, Dfly2LaneState::default());
        self.prefill_rows(seq, tokens, true, true)?
            .ok_or_else(|| bad("DFly2 prefill returned no logits"))
    }

    /// Prefill of `tokens` at the end of `seq`'s cell, in chunks ending at
    /// its turn's grid ends; the last chunk's last-row logits `[vocab]`
    /// with `logits`. When `capture_dfly2` is true, the **final** chunk ONLY
    /// captures `hidden` + target `topk` (`last_row_only: true`) and seeds
    /// `p.spec.dfly2_lanes[seq]`. A cancel fails with `PREFILL_CANCELLED`.
    fn prefill_rows(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        logits: bool,
        capture_dfly2: bool,
    ) -> Result<Option<MxArray>> {
        let dfly2_target_layers: Option<Vec<usize>> = if capture_dfly2 {
            self.drafter
                .as_dfly2()
                .map(|d| d.config().target_kv_layers.clone())
        } else {
            None
        };
        let (base, ends, lookahead_prompt) = {
            let p = self.paged()?;
            let base = p.owners.get(seq).map_or(0, OwnerCell::len);
            let stop = base + tokens.len();
            let (mut ends, prompt): (Vec<usize>, Option<Vec<u32>>) = match p.turns.get(&seq) {
                Some(t) if t.prompt.len() >= stop && t.prompt[base..stop] == *tokens => (
                    self.grid
                        .ends(base, &t.prompt)
                        .into_iter()
                        .filter(|&e| e < stop)
                        .collect(),
                    Some(t.prompt[..stop].to_vec()),
                ),
                _ => (
                    (1..)
                        .map(|k| (base / self.grid.chunk() + k) * self.grid.chunk())
                        .take_while(|&e| e < stop)
                        .collect(),
                    None,
                ),
            };
            ends.push(stop);
            let prompt = if ends.len() >= 2 {
                Some(match prompt {
                    Some(pr) => pr,
                    None => {
                        let hist = p.live_tokens(seq);
                        let mut pr = Vec::with_capacity(base + tokens.len());
                        pr.extend_from_slice(&hist[..base.min(hist.len())]);
                        pr.extend_from_slice(tokens);
                        pr
                    }
                })
            } else {
                None
            };
            (base, ends, prompt)
        };
        if self.media_prefill.is_some() {
            self.prepare_media_suffix_embeddings(base, tokens)?;
        }
        let installed_lookahead = match lookahead_prompt.as_deref() {
            Some(prompt) if !self.store.model.has_prefill_engram(prompt, base) => {
                self.store.model.begin_prefill_engram(prompt, base, &ends);
                true
            }
            _ => false,
        };
        let flag = self.cancel.clone();
        let check = move |_: usize| cancelled(&flag);
        let layer_cancel: &dyn Fn(usize) -> bool = &check;
        let run_res = (|| -> Result<Option<MxArray>> {
            let mut out = None;
            let mut from = base;
            for end in ends {
                self.safe_point()?;
                if cancelled(&self.cancel) {
                    return Err(Error::from_reason(PREFILL_CANCELLED));
                }
                let last = end == base + tokens.len();
                let seed_here = last && dfly2_target_layers.is_some();
                let capture = if seed_here {
                    dfly2_target_layers.as_deref().map(|layers| TopkCapture {
                        layers,
                        last_row_only: true,
                    })
                } else {
                    None
                };
                let (chunk_embeds, chunk_pos3d, pre_meta, post_meta) =
                    if let Some(media) = &self.media_prefill {
                        let chunk_ids = &tokens[from - base..end - base];
                        let embeds = media.chunk_embeddings(
                            from,
                            end,
                            chunk_ids,
                            self.store.model.weights().token_embd(),
                        )?;
                        let pos3d = media.chunk_positions_3d(from, end).map(|s| s.to_vec());
                        // Any pure-text chunk (before, between, or after images) takes the
                        // fused 1D path with exact causal `rope_delta` at `from`.
                        let pre = pos3d.is_none().then(|| media.media_metadata_at(from));
                        let post = Some(media.media_metadata_at(end));
                        (embeds, pos3d, pre, post)
                    } else {
                        (None, None, None, None)
                    };
                if let Some((rd, digs, mpl)) = pre_meta
                    && let Some(cell) = self.paged_mut()?.owners.get_mut(seq)
                {
                    cell.set_media(rd, digs, mpl);
                }
                let rows = [Rows {
                    seq,
                    ids: &tokens[from - base..end - base],
                    logits: if last && logits {
                        Logits::Last
                    } else {
                        Logits::None
                    },
                    hidden: seed_here,
                    topk: seed_here,
                }];
                let is_media_seq = self.media_prefill.is_some()
                    || self.paged.as_ref().is_some_and(|p| {
                        p.media_specs.contains_key(&seq)
                            || p.owners.get(seq).is_some_and(OwnerCell::is_media)
                    });
                let run_mtp = !is_media_seq;
                let outs = match self.wave_rows_media(
                    &rows,
                    RowKind::Prefill,
                    run_mtp,
                    false,
                    Some(layer_cancel),
                    capture,
                    false,
                    chunk_embeds.as_ref(),
                    chunk_pos3d.as_deref(),
                ) {
                    Ok(o) => o,
                    Err(_) if cancelled(&self.cancel) => {
                        return Err(Error::from_reason(PREFILL_CANCELLED));
                    }
                    Err(e) => return Err(e),
                };
                if let Some((rd, digs, mpl)) = post_meta
                    && let Some(cell) = self.paged_mut()?.owners.get_mut(seq)
                {
                    cell.set_media(rd, digs, mpl);
                }
                self.publish_at(seq, end);
                let first_out = outs.into_iter().next();
                if seed_here
                    && let (Some(o), Some(target_layers)) =
                        (&first_out, dfly2_target_layers.as_deref())
                {
                    let hidden = o
                        .hidden
                        .as_ref()
                        .ok_or_else(|| bad("DFly2 prefill returned no hidden state"))?;
                    let h_prev = last_row_copy(hidden)?;
                    let topk_raw = extract_ordered_topk(&o.topk, target_layers, 1)?;
                    let mut topk_slots = Vec::with_capacity(topk_raw.len());
                    for t in &topk_raw {
                        topk_slots.push(t.deep_copy()?);
                    }
                    let mut to_eval: Vec<&MxArray> = Vec::with_capacity(1 + topk_slots.len());
                    to_eval.push(&h_prev);
                    to_eval.extend(topk_slots.iter());
                    MxArray::eval_arrays_with_context(&to_eval, "hy_v4_flash dfly2 prefill seed")?;
                    let p = self.paged_mut()?;
                    let cell = p
                        .owners
                        .get(seq)
                        .ok_or_else(|| bad(format!("owner {seq} missing cell after prefill")))?;
                    let table_identity = p
                        .adapter
                        .block_table_for(seq)
                        .ok_or_else(|| {
                            bad(format!("owner {seq} missing block table after prefill"))
                        })?
                        .metadata_identity();
                    let lane = p.spec.dfly2_lanes.entry(seq).or_default();
                    lane.pending_verify = None;
                    lane.seed = Some(Dfly2Seed {
                        pos: cell.len(),
                        block_table_gen: cell.block_table_gen(),
                        table_identity,
                        h_prev,
                        topk_slots,
                    });
                }
                out = first_out.and_then(|o| o.logits);
                from = end;
            }
            out.map(|l| l.reshape(&[-1])).transpose()
        })();
        if installed_lookahead {
            self.store.model.clear_prefill_engram();
        }
        run_res
    }

    /// At a prompt state row of a publishing turn: registers `seq`'s blocks
    /// below `row` and publishes its cell there. A refusal costs reuse only.
    fn publish_at(&mut self, seq: SeqId, row: usize) {
        let mtp_loaded = self.drafter.is_mtp();
        let state_budget = self.state_budget();
        let Some(p) = self.paged.as_mut() else {
            return;
        };
        let Some(plan) = p.turns.get(&seq) else {
            return;
        };
        let Some(kind) = plan.publish.then(|| plan.turn.prompt_kind(row)).flatten() else {
            return;
        };
        let blocks = row / BLOCK_ROWS;
        if plan.keys.len() < blocks || plan.prompt.len() < row {
            return;
        }
        let state = match p.owners.get_mut(seq).map(OwnerCell::state) {
            Some(Ok(Some(s))) if !mtp_loaded || s.draft.is_some() || s.is_media() => s,
            Some(Err(e)) => {
                tracing::warn!("hy_v4_flash state at {row}: {}", e.reason);
                return;
            }
            _ => return,
        };
        if let Err(e) =
            Requests::register(&mut p.adapter, seq, row, &plan.keys[..blocks], plan.salt)
        {
            tracing::warn!("hy_v4_flash blocks below {row}: {}", e.reason);
            return;
        }
        let key = Key {
            tokens: &plan.prompt[..row],
            keys: &plan.keys[..blocks],
            salt: plan.salt,
        };
        let cap = p.state_ram_budget(state_budget);
        match p.states.publish_within(key, state, kind, Some(cap)) {
            Ok(Some(id)) => {
                p.published += 1;
                let replay = (kind != Kind::Checkpoint).then_some(id);
                if let Some(replay_id) = replay
                    && let Some(plan) = p.turns.get_mut(&seq)
                {
                    plan.last_published_id = Some(replay_id);
                }
                disk_published(p, seq, row, id, replay, kind == Kind::Prompt);
            }
            Ok(None) => {
                tracing::debug!(
                    "hy_v4_flash {kind:?} state at {row} skipped: state_ram_budget={cap} \
                     (total={state_budget}, owners={}, held={})",
                    p.owners.bytes(),
                    p.turns.values().map(|t| t.turn.held_bytes()).sum::<u64>(),
                );
            }
            Err(e) => tracing::warn!("hy_v4_flash state at {row}: {}", e.reason),
        }
    }

    /// One decode row per owner; logits `[rows, 1, vocab]`.
    fn decode_rows(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        let lanes = self.paged()?.lanes;
        if rows.len() > lanes {
            return Err(bad(format!("{} decode rows for {lanes} lanes", rows.len())));
        }
        self.safe_point()?;
        let ids: Vec<[u32; 1]> = rows.iter().map(|&(_, t)| [t]).collect();
        let wave: Vec<Rows<'_>> = rows
            .iter()
            .zip(&ids)
            .map(|(&(seq, _), id)| Rows {
                seq,
                ids: id,
                logits: Logits::Last,
                hidden: false,
                topk: false,
            })
            .collect();
        let outs = self.wave_rows(&wave, RowKind::Decode, false, true, None, None, false)?;
        let mut logits = Vec::with_capacity(outs.len());
        for o in outs {
            let l = o
                .logits
                .ok_or_else(|| bad("a decode row returned no logits"))?;
            let v = l.shape_at(1)?;
            logits.push(l.reshape(&[1, 1, v])?);
        }
        match logits.len() {
            1 => Ok(logits.swap_remove(0)),
            _ => MxArray::concatenate_many(logits.iter().collect(), Some(0)),
        }
    }

    pub fn restore_budget(&self) -> RestoreBudget {
        let cfg = self.store.model.cfg();
        let mtp_on = self.drafter.is_mtp();
        let trunk_owner_base = lane_bytes(cfg, false, self.store.ctx);
        RestoreBudget {
            total: self.state_budget(),
            owner_base: lane_bytes(cfg, mtp_on, self.store.ctx),
            mtp_row: kv_per_token(cfg, mtp_on).saturating_sub(kv_per_token(cfg, false)),
            trunk_owner_base,
        }
    }

    /// Admission of `tokens` on the active owner: the live cell continues,
    /// or a stored state resumes (RAM with a cached chain, else read back
    /// from disk, its blocks restored by the adapter's cold walk), or the
    /// prompt is cold. The turn's keys say how it writes its blocks.
    pub(super) fn prime(&mut self, tokens: &[u32], reuse: bool, salt: u64) -> Result<Prefix> {
        self.prime_with_disk(tokens, reuse, salt, true)
    }

    /// Per-block pass keys for `tokens`, appending `IMAGE_TAG` image identity
    /// on every whole block overlapping an image during a multimodal turn
    /// (either exclusive `self.media_prefill` or a scheduled `spec`).
    pub(super) fn prompt_pass_keys_for(
        &self,
        tokens: &[u32],
        ends: &[usize],
        spec: Option<&ScheduledMediaSpec>,
    ) -> Result<Vec<Vec<u64>>> {
        let anchors = self.grid.structural_anchors(tokens);
        let pass = pass_keys_with_anchors(tokens, ends, self.grid.chunk(), &anchors);
        if let Some(media) = &self.media_prefill {
            super::media::build_image_block_keys(
                tokens,
                &pass,
                self.vision.fingerprint_words(),
                &media.plans,
                &media.runs,
            )
        } else if let Some(spec) = spec {
            super::media::build_image_block_keys(
                tokens,
                &pass,
                self.vision.fingerprint_words(),
                &spec.plans,
                &spec.runs,
            )
        } else {
            Ok(pass)
        }
    }

    /// Per-block pass keys for `tokens`, appending `IMAGE_TAG` image identity
    /// on every whole block overlapping an image during a multimodal turn.
    pub(super) fn prompt_pass_keys(&self, tokens: &[u32], ends: &[usize]) -> Result<Vec<Vec<u64>>> {
        let spec = self
            .paged
            .as_ref()
            .and_then(|p| p.owners.active().and_then(|seq| p.media_specs.get(&seq)));
        self.prompt_pass_keys_for(tokens, ends, spec)
    }

    /// Read-only probe for a RAM-resident covering media state matching `spec`
    /// and `cache_salt` whose entire KV block chain is hot in `p.adapter`
    /// (zero SSD reads, zero mutations).
    fn probe_stored_media_ram(
        &self,
        tokens: &[u32],
        cache_salt: u64,
        spec: &ScheduledMediaSpec,
    ) -> Option<usize> {
        if tokens.len() < BLOCK_ROWS || spec.last_image_end == 0 {
            return None;
        }
        let p = self.paged.as_ref()?;
        let ends = self.grid.ends(0, tokens);
        let pass = self.prompt_pass_keys_for(tokens, &ends, Some(spec)).ok()?;
        let prompt = Key {
            tokens,
            keys: &pass,
            salt: cache_salt,
        };
        let adapter = &p.adapter;
        p.states
            .lookup_covering_media(
                prompt,
                spec.last_image_end,
                &spec.digest_words,
                spec.delta,
                &|h| adapter.prefix_cached(h),
            )
            .map(|(_, depth)| depth)
    }

    /// Read-only covering media prefix probe: checks ONLY
    /// 1. Live warm continuation on `seq` (`cell.len() >= spec.last_image_end`
    ///    with matching salt, digests, delta, token prefix, and live block table), OR
    /// 2. RAM-resident covering hit in `p.states` (`depth >= spec.last_image_end`,
    ///    matching digests and delta, all KV blocks hot in `p.adapter`).
    ///
    /// Never reads SSD or mutates `adapter`/`owners`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn probe_covering_media_prefix(
        &self,
        seq: SeqId,
        expanded_tokens: &[u32],
        cache_salt: u64,
        spec: &ScheduledMediaSpec,
    ) -> Option<usize> {
        self.probe_covering_media_prefix_inner(seq, expanded_tokens, cache_salt, spec)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn probe_covering_media_prefix(
        &self,
        seq: SeqId,
        expanded_tokens: &[u32],
        cache_salt: u64,
        spec: &ScheduledMediaSpec,
    ) -> Option<usize> {
        self.probe_covering_media_prefix_inner(seq, expanded_tokens, cache_salt, spec)
    }

    fn probe_covering_media_prefix_inner(
        &self,
        seq: SeqId,
        expanded_tokens: &[u32],
        cache_salt: u64,
        spec: &ScheduledMediaSpec,
    ) -> Option<usize> {
        let p = self.paged.as_ref()?;
        if spec.last_image_end == 0 {
            return None;
        }
        if p.adapter.is_live_for_continue_for(seq)
            && p.adapter.request_cache_salt_for(seq) == Some(cache_salt)
            && let Some(cell) = p.owners.get(seq)
        {
            let cell_len = cell.len();
            let live = p.live_tokens(seq);
            if cell_len > 0
                && live.len() == cell_len
                && cell_len >= spec.last_image_end
                && cell.media_digests() == spec.digest_words.as_slice()
                && cell.rope_delta() == spec.delta
                && expanded_tokens.len() > cell_len
                && expanded_tokens.starts_with(live)
            {
                return Some(cell_len);
            }
        }
        self.probe_stored_media_ram(expanded_tokens, cache_salt, spec)
    }

    /// Whether `seq`'s live cell agrees with the active turn's media payloads
    /// and cache salt for warm continuation.
    pub(super) fn warm_media_matches(
        &self,
        p: &Paged,
        seq: SeqId,
        tokens: &[u32],
        salt: u64,
    ) -> bool {
        let Some(cell) = p.owners.get(seq) else {
            return false;
        };
        let cell_len = cell.len();
        if cell_len == 0 {
            return false;
        }
        let salt_ok = p.adapter.request_cache_salt_for(seq) == Some(salt);
        match &self.media_prefill {
            Some(media) => {
                if !salt_ok {
                    return false;
                }
                let (expected_delta, expected_digs, _) = media.media_metadata_at(cell_len);
                cell.media_digests() == expected_digs.as_slice()
                    && cell.rope_delta() == expected_delta
            }
            None => {
                if let Some(spec) = p.media_specs.get(&seq) {
                    p.adapter.is_live_for_continue_for(seq)
                        && salt_ok
                        && cell_len >= spec.last_image_end
                        && cell.media_digests() == spec.digest_words.as_slice()
                        && cell.rope_delta() == spec.delta
                } else if !cell.is_media() {
                    true
                } else {
                    salt_ok
                        && cell_len >= cell.media_prompt_len()
                        && !tokens[cell_len..].contains(&super::engram::IMAGE_TOKEN)
                }
            }
        }
    }

    /// Like [`Self::prime`], skipping any synchronous SSD walk when `allow_disk`
    /// is `false` (used by async restore fallback paths).
    pub fn prime_with_disk(
        &mut self,
        tokens: &[u32],
        reuse: bool,
        salt: u64,
        allow_disk: bool,
    ) -> Result<Prefix> {
        match self.prime_inner(tokens, reuse, salt, allow_disk, false)? {
            PrimeOutcome::Ready(prefix) => Ok(prefix),
            PrimeOutcome::FallbackExclusive => Err(bad(
                "scheduled cached-media turn lost its covering prefix without exclusive fallback",
            )),
        }
    }

    fn prime_inner(
        &mut self,
        tokens: &[u32],
        reuse: bool,
        salt: u64,
        allow_disk: bool,
        allow_media_fallback: bool,
    ) -> Result<PrimeOutcome> {
        let seq = self.paged()?.owners.active().unwrap_or(0);
        // Reject prompts exceeding pool/context capacity BEFORE mutating `seq`,
        // reading SSD states, or evicting any healthy idle peer owner.
        let max_tokens = self
            .store
            .ctx
            .min(self.paged()?.adapter.max_capacity_tokens() as usize);
        if tokens.len() > max_tokens {
            return Err(bad(format!(
                "context_length_exceeded: prompt ({}) exceeds paged cache capacity ({max_tokens} tokens)",
                tokens.len()
            )));
        }
        self.activate_paged_seq(seq)?;
        let media_spec = self.paged()?.media_specs.get(&seq).cloned();
        let scheduled_media = self.media_prefill.is_none() && media_spec.is_some();
        let is_media_turn = self.media_prefill.is_some() || scheduled_media;
        let (warm, cell_len) = {
            let p = self.paged()?;
            let live = p.live_tokens(seq);
            let cell_len = p.owners.get(seq).map_or(0, OwnerCell::len);
            let warm = reuse
                && cell_len > 0
                && live.len() == cell_len
                && tokens.len() > cell_len
                && tokens.starts_with(live)
                && self.warm_media_matches(p, seq, tokens, salt);
            (warm, cell_len)
        };
        if !warm && !is_media_turn && tokens.contains(&super::engram::IMAGE_TOKEN) {
            if allow_media_fallback {
                return Ok(PrimeOutcome::FallbackExclusive);
            }
            return Err(bad(
                "cannot cold-prefill image placeholder tokens without image payloads",
            ));
        }
        let ends = self.grid.ends(0, tokens);
        let pass = self.prompt_pass_keys_for(tokens, &ends, media_spec.as_ref())?;
        // For scheduled cached-media turns without a live warm continuation,
        // verify a RAM-resident covering media hit BEFORE resetting `owners`,
        // clearing `turns`, or evicting any idle peer.
        let prechecked_media_hit = if !warm && scheduled_media {
            let Some(spec) = media_spec.as_ref() else {
                return if allow_media_fallback {
                    Ok(PrimeOutcome::FallbackExclusive)
                } else {
                    Err(bad("missing scheduled media spec"))
                };
            };
            let found = if reuse {
                let p = self.paged_mut()?;
                let adapter = &p.adapter;
                p.states.prune(&|h| adapter.prefix_cached(h));
                let prompt = Key {
                    tokens,
                    keys: &pass,
                    salt,
                };
                p.states.lookup_covering_media(
                    prompt,
                    spec.last_image_end,
                    &spec.digest_words,
                    spec.delta,
                    &|h| adapter.prefix_cached(h),
                )
            } else {
                None
            };
            if found.is_none() {
                if allow_media_fallback {
                    return Ok(PrimeOutcome::FallbackExclusive);
                }
                return Err(bad(
                    "scheduled cached-media turn lost its covering prefix and cannot cold-prefill image placeholders without image payloads",
                ));
            }
            found
        } else {
            None
        };
        {
            let p = self.paged_mut()?;
            p.turns.remove(&seq);
            p.spec.dfly2_lanes.remove(&seq);
        }
        {
            let Inner {
                store,
                paged,
                waves,
                ..
            } = self;
            let p = paged.as_mut().ok_or_else(no_pool)?;
            evict_excess_idle_owners_parts(store, p, waves, seq)?;
        }
        if !warm {
            self.fresh_row(seq)?;
            let p = self.paged_mut()?;
            p.saved.clear();
            p.lines.remove(&seq);
        }
        let nonce = rand::random::<u64>();
        let restore_budget = self.restore_budget();
        let Inner {
            store,
            drafter,
            paged,
            grid,
            waves,
            ..
        } = self;
        let mtp = if is_media_turn {
            None
        } else {
            drafter.as_mtp()
        };
        let p = paged.as_mut().ok_or_else(no_pool)?;
        let prompt = Key {
            tokens,
            keys: &pass,
            salt,
        };
        let hit = if !warm && scheduled_media {
            prechecked_media_hit.filter(|&(id, _)| p.states.get(id).is_some())
        } else if reuse && !warm {
            let adapter = &p.adapter;
            p.states.prune(&|h| adapter.prefix_cached(h));
            p.states.lookup(prompt, &|h| adapter.prefix_cached(h))
        } else {
            None
        };
        if !warm && scheduled_media && hit.is_none() {
            if allow_media_fallback {
                return Ok(PrimeOutcome::FallbackExclusive);
            }
            return Err(bad(
                "scheduled cached-media turn lost its covering prefix and cannot cold-prefill image placeholders without image payloads",
            ));
        }
        let skip_disk = if allow_disk && !scheduled_media {
            p.disk.as_mut().is_some_and(Disk::take_skip)
        } else {
            true
        };
        let mut from_disk = None;
        let hit = if reuse && !warm && !skip_disk && p.disk.is_some() {
            match resume_from_disk(p, seq, prompt, hit, restore_budget, is_media_turn) {
                Some(deeper) => {
                    from_disk = Some(deeper.0);
                    Some(deeper)
                }
                None => hit.filter(|&(id, _)| p.states.get(id).is_some()),
            }
        } else {
            hit
        };
        let (from, line) = match hit {
            Some((id, row)) => (row, p.states.keys_of(id).unwrap_or_default()),
            None if warm => (cell_len, p.lines.get(&seq).cloned().unwrap_or_default()),
            None => (0, Vec::new()),
        };
        let keys = prompt_keys(tokens, from, &line, &pass, ends.contains(&from), nonce);
        let (skip_lookup, max_hit) = lookup_bounds(hit.map(|h| h.1), tokens.len());
        // For a warm continuation inside an exclusive barrier, ensure enough
        // free/evictable KV blocks BEFORE `prepare_turn` runs `continue_turn`:
        // if `continue_turn` fails on KV exhaustion, the adapter drops `seq`'s
        // live block table before returning `Err`.
        if warm && p.in_chat_barrier {
            ensure_barrier_kv_headroom_parts(store, p, waves, seq, tokens.len())?;
        }
        let mut grew_restore = false;
        let mut prev_shortfall = None;
        let mut retried_ready = false;
        let plan = loop {
            ensure_adapter_active(p, seq)?;
            if let Some((_, depth)) = hit
                && allow_disk
            {
                if from_disk.is_some() && !grew_restore {
                    grew_restore = true;
                    grow_for_restore(&mut p.adapter, tokens, &keys, salt, depth);
                }
                p.adapter
                    .arm_state_restore(u32::try_from(depth).unwrap_or(u32::MAX));
            }
            match p.adapter.prepare_turn_per_block_with_max_cache_hit_tokens(
                seq,
                tokens,
                tokens.len() as u32,
                warm,
                &keys,
                salt,
                skip_lookup,
                max_hit,
            ) {
                Ok(plan) => break plan,
                Err(err) => {
                    let refusal = p.adapter.take_block_refusal();
                    let is_kv_refusal = refusal.is_some()
                        || (err.contains("context_length_exceeded")
                            && err.contains("could not reserve"));
                    if !p.in_chat_barrier || !is_kv_refusal {
                        return Err(bad(err));
                    }
                    let needed = refusal.map_or_else(
                        || {
                            u32::try_from(tokens.len())
                                .unwrap_or(u32::MAX)
                                .div_ceil(p.adapter.block_size().max(1))
                        },
                        |r| r.additional,
                    );
                    let required = needed.saturating_add(p.adapter.held_blocks());
                    let before_blocks = p.adapter.block_telemetry().map_or(0, |t| t.total_blocks);
                    match plan_barrier_kv_step(p, seq, required, &mut prev_shortfall) {
                        BarrierHeadroom::Ready => {
                            let after_blocks =
                                p.adapter.block_telemetry().map_or(0, |t| t.total_blocks);
                            if after_blocks > before_blocks {
                                retried_ready = false;
                                continue;
                            }
                            if !retried_ready {
                                retried_ready = true;
                                continue;
                            }
                            return Err(bad(err));
                        }
                        BarrierHeadroom::Evict(victim) => {
                            if !evict_idle_owner_parts(store, p, waves, victim) {
                                return Err(bad(err));
                            }
                            retried_ready = false;
                            continue;
                        }
                        BarrierHeadroom::Unfulfillable => return Err(bad(err)),
                    }
                }
            }
        };
        let expected = hit.map_or(if warm { cell_len } else { 0 }, |h| h.1);
        let cached = if plan.cached_prefix_len as usize != expected {
            if self.media_prefill.is_none()
                && (scheduled_media
                    || (p.owners.get(seq).is_some_and(OwnerCell::is_media)
                        && tokens.contains(&super::engram::IMAGE_TOKEN)))
            {
                if let Some(id) = from_disk {
                    p.states.store_mut().drop_ram(id);
                }
                if !warm {
                    let _ = p.adapter.reset_for_new_request(seq);
                    p.owners.release(seq);
                    p.owners.activate(seq, || new_cell(store, None))?;
                }
                if allow_media_fallback {
                    return Ok(PrimeOutcome::FallbackExclusive);
                }
                return Err(bad(
                    "cannot cold-prefill image placeholder tokens after losing live or cached media prefix without image payloads",
                ));
            }
            if let Some(id) = from_disk {
                p.states.store_mut().drop_ram(id);
            }
            let mut prev_shortfall = None;
            let mut retried_ready = false;
            loop {
                ensure_adapter_active(p, seq)?;
                let attempt = p
                    .adapter
                    .reset_for_new_request(seq)
                    .and_then(|()| p.adapter.allocate_suffix_blocks(tokens.len() as u32));
                match attempt {
                    Ok(_) => break,
                    Err(err) => {
                        let refusal = p.adapter.take_block_refusal();
                        let is_kv_refusal = refusal.is_some()
                            || (err.contains("context_length_exceeded")
                                && err.contains("could not reserve"));
                        if !p.in_chat_barrier || !is_kv_refusal {
                            return Err(bad(err));
                        }
                        let needed = refusal.map_or_else(
                            || {
                                u32::try_from(tokens.len())
                                    .unwrap_or(u32::MAX)
                                    .div_ceil(p.adapter.block_size().max(1))
                            },
                            |r| r.additional,
                        );
                        let required = needed.saturating_add(p.adapter.held_blocks());
                        let before_blocks =
                            p.adapter.block_telemetry().map_or(0, |t| t.total_blocks);
                        match plan_barrier_kv_step(p, seq, required, &mut prev_shortfall) {
                            BarrierHeadroom::Ready => {
                                let after_blocks =
                                    p.adapter.block_telemetry().map_or(0, |t| t.total_blocks);
                                if after_blocks > before_blocks {
                                    retried_ready = false;
                                    continue;
                                }
                                if !retried_ready {
                                    retried_ready = true;
                                    continue;
                                }
                                return Err(bad(err));
                            }
                            BarrierHeadroom::Evict(victim) => {
                                if !evict_idle_owner_parts(store, p, waves, victim) {
                                    return Err(bad(err));
                                }
                                retried_ready = false;
                                continue;
                            }
                            BarrierHeadroom::Unfulfillable => return Err(bad(err)),
                        }
                    }
                }
            }
            p.owners.release(seq);
            p.owners.activate(seq, || new_cell(store, mtp))?;
            0
        } else if let Some((id, depth)) = hit {
            let state = p
                .states
                .get(id)
                .ok_or_else(|| bad("a stored state vanished at restore"))?;
            let cell = if is_media_turn {
                OwnerCell::from_state_trunk_only(store.model.cfg(), state, &tokens[..depth])?
            } else {
                let draft = mtp.map(|m| m.new_draft(store.ctx));
                OwnerCell::from_state(store.model.cfg(), state, &tokens[..depth], draft)?
            };
            p.owners.release(seq);
            p.owners.activate(seq, || Ok(cell))?;
            p.adapter
                .confirm_aux_prefix_primed(u32::try_from(depth).unwrap_or(u32::MAX))
                .map_err(bad)?;
            p.states.touch(id);
            p.restored += 1;
            if from_disk == Some(id)
                && let Some(disk) = p.disk.as_ref()
            {
                disk.restored();
            }
            depth
        } else {
            expected
        };
        let (keys, from) = if cached == from {
            (keys, from)
        } else {
            (prompt_keys(tokens, 0, &[], &pass, true, nonce), 0)
        };
        let partial_live_media_block = !is_media_turn
            && p.owners.get(seq).is_some_and(|c| {
                if !c.is_media() {
                    return false;
                }
                let below = cached / BLOCK_ROWS;
                c.media_prompt_len() > below * BLOCK_ROWS
                    && super::prefix_state::image_part(
                        keys.get(below).map_or(&[][..], Vec::as_slice),
                    )
                    .is_empty()
            });
        let publish = reuse && !partial_live_media_block;
        let turn = Turn::new(grid, cached, tokens);
        let last = turn.rows().last().map_or(0, |r| r.row);
        if publish && last > from {
            disk_start(p, seq, tokens, &keys, salt, last);
        }
        p.turns.insert(
            seq,
            TurnPlan {
                prompt: tokens.to_vec(),
                keys,
                salt,
                publish,
                turn,
                nonce,
                last_published_id: None,
            },
        );
        Ok(PrimeOutcome::Ready(Prefix {
            cached,
            suffix: tokens.len() - cached,
        }))
    }

    /// The active owner's turn is over: with `reuse` its turn state
    /// publishes under write-path keys and the owner keeps the keys of its
    /// cell's blocks; its plan goes.
    fn close_turn(&mut self, reuse: bool) {
        let state_budget = self.state_budget();
        let Some(p) = self.paged.as_mut() else {
            return;
        };
        let Some(seq) = p.owners.active() else {
            return;
        };
        let Some(mut plan) = p.turns.remove(&seq) else {
            p.spec.dfly2_lanes.remove(&seq);
            return;
        };
        p.spec.dfly2_lanes.remove(&seq);
        let final_id = if reuse && plan.publish {
            publish_turn(p, seq, &mut plan, state_budget).or(plan.last_published_id)
        } else {
            None
        };
        let expedite = final_id.filter(|_| {
            !cfg!(any(test, feature = "test-hooks")) && super::cuda_forward::cuda_fast_enabled()
        });
        let defer = defer_active_disk_top_up(p);
        let Paged {
            disk,
            states,
            adapter,
            ..
        } = p;
        if let Some(disk) = disk.as_mut() {
            disk.drops(states.dropped());
            if let Some(id) = expedite {
                disk.expedite_point(id);
            }
            disk.close(seq);
            if defer {
                disk.step_closed_bounded(states.store_mut(), &mut PoolBlocks(adapter), 256);
            } else {
                disk.step_now(states.store_mut(), &mut PoolBlocks(adapter));
            }
        }
    }

    /// The active owner: an empty cell, no history, its request released.
    fn drop_active(&mut self) {
        let Some(seq) = self.paged.as_ref().and_then(|p| p.owners.active()) else {
            return;
        };
        if let Some(p) = self.paged.as_mut() {
            let _ = p.adapter.release_request_for(seq);
            p.turns.remove(&seq);
            p.lines.remove(&seq);
            p.media_specs.remove(&seq);
            if let Some(disk) = p.disk.as_mut() {
                disk.close(seq);
            }
            p.spec.open.remove(&seq);
            p.spec.dfly2_lanes.remove(&seq);
            p.saved.clear();
        }
        if let Err(e) = self.fresh_row(seq) {
            tracing::warn!("hy_v4_flash owner {seq}: {}", e.reason);
        }
    }

    /// `reset_caches` in paged mode: a command drops every owner, state and
    /// cached block; a prefix miss drops the active owner's history.
    pub(crate) fn paged_reset(&mut self, command: bool) -> Result<()> {
        if !command {
            let Some(p) = self.paged.as_mut() else {
                return Ok(());
            };
            p.saved.clear();
            if let Some(seq) = p.owners.active() {
                p.turns.remove(&seq);
                p.lines.remove(&seq);
                p.media_specs.remove(&seq);
                if let Some(disk) = p.disk.as_mut() {
                    disk.close(seq);
                }
                p.spec.open.remove(&seq);
                self.fresh_row(seq)?;
            }
            return Ok(());
        }
        let p = self.paged_mut()?;
        for seq in p.adapter.live_seq_ids() {
            p.adapter.release_request_for(seq).map_err(bad)?;
        }
        p.owners.clear();
        p.states.reset(p.disk.is_some());
        if let Some(disk) = p.disk.as_mut() {
            disk.reset();
        }
        p.turns.clear();
        p.lines.clear();
        p.media_specs.clear();
        p.saved.clear();
        p.spec.open.clear();
        p.spec.dfly2_lanes.clear();
        p.spec.budget.close();
        p.adapter
            .release_request_and_purge_prefix_cache()
            .map_err(bad)?;
        self.waves.clear_open();
        Ok(())
    }

    /// `verify_cache_prefix` in paged mode: the saved history when the
    /// active owner still holds exactly it and the prompt extends it.
    pub(crate) fn paged_verify(&self, tokens: &[u32], reuse: bool) -> usize {
        let Some(p) = self.paged.as_ref() else {
            return 0;
        };
        let Some(seq) = p.owners.active() else {
            return 0;
        };
        let h = &p.saved;
        let live = p.live_tokens(seq);
        if reuse
            && !h.is_empty()
            && live == h.as_slice()
            && tokens.len() > h.len()
            && tokens.starts_with(h)
            && self.warm_media_matches(p, seq, tokens, self.turn_salt.get())
        {
            h.len()
        } else {
            0
        }
    }

    /// An exclusive turn's owner, refused only when every lane holds an open
    /// (non-evictable) owner. When all lanes hold idle parked owners, actual
    /// LRU eviction is deferred to `prime_with_disk` after prompt/media checks
    /// pass so rejected commands cannot evict a healthy idle peer.
    fn activate_exclusive_seq(&mut self, seq: SeqId) -> Result<()> {
        let p = self.paged()?;
        if !p.owners.contains(seq)
            && p.owners.len() >= p.lanes
            && p.evictable_idle_owners_lru(seq).is_empty()
        {
            return Err(bad(
                "every lane holds an owner; releaseCacheOwner or resetCaches before adding another session",
            ));
        }
        self.activate_paged_seq(seq)
    }

    /// Mode-independent bytes of the sequences' caches.
    pub(crate) fn paged_kv_bytes(&self) -> Option<u64> {
        self.paged
            .as_ref()
            .map(|p| p.pool_bytes() + p.state_bytes())
    }

    /// Bytes outside the pool the admission charged for: every lane's
    /// floor and draft keys, the RAM states, and the MTP rows scaled with the
    /// admitted KV pool token capacity.
    fn state_budget(&self) -> u64 {
        #[cfg(feature = "test-hooks")]
        if let Some(budget) = self.paged.as_ref().and_then(|p| p.test_state_budget) {
            return budget;
        }
        let cfg = self.store.model.cfg();
        let mtp = self.drafter.is_mtp();
        let lanes = self.paged.as_ref().map_or(1, |p| p.lanes);
        let max_blocks = self
            .paged
            .as_ref()
            .map(|p| p.adapter.layer_kv_pool().max_num_blocks() as usize);
        state_budget_for(cfg, mtp, self.store.ctx, lanes, max_blocks)
    }

    /// MTP rows `tokens` adds to a sequence.
    fn draft_bytes(&self, tokens: u64) -> u64 {
        let cfg = self.store.model.cfg();
        let mtp = self.drafter.is_mtp();
        kv_per_token(cfg, mtp).saturating_sub(kv_per_token(cfg, false)) * tokens
    }
}

impl Inner {
    /// Positions `seq`'s cell holds (0 without one).
    pub fn owner_len(&self, seq: SeqId) -> usize {
        self.paged
            .as_ref()
            .and_then(|p| p.owners.get(seq))
            .map_or(0, OwnerCell::len)
    }

    /// `seq`'s draft cut to the rows below its last trunk row: the drafts
    /// of a proposal go, the exact rows stay.
    pub(super) fn settle(&mut self, seq: SeqId) -> Result<()> {
        let p = self.paged_mut()?;
        let Some(cell) = p.owners.get_mut(seq) else {
            return Ok(());
        };
        let keep = cell.len().saturating_sub(1);
        match cell.draft_mut() {
            Some(d) if d.len() > keep => d.cut(keep),
            _ => Ok(()),
        }
    }

    /// Whether `seq` stands settled at `position`: a cell of that length
    /// whose draft holds the rows below it and the seed of its last row.
    fn settled_at(&self, seq: SeqId, position: usize) -> bool {
        let Some(cell) = self.paged.as_ref().and_then(|p| p.owners.get(seq)) else {
            return position == 0;
        };
        let Some(d) = cell.draft() else {
            return false;
        };
        cell.len() == position
            && match position.checked_sub(1) {
                Some(last) => d.len() == last && d.seed(last).is_some(),
                None => d.is_empty(),
            }
    }

    /// One draft row at the end of `seq`'s draft from `h` and `emb`, deferring
    /// KV/indexer eval to the caller's scope.
    pub(super) fn draft_row_lazy_with_persist(
        &mut self,
        seq: SeqId,
        h: &MxArray,
        emb: &MxArray,
        persist_state: bool,
    ) -> Result<(MxArray, MxArray)> {
        let Inner {
            store,
            drafter,
            paged,
            ..
        } = self;
        let m = drafter.as_mtp().ok_or_else(no_mtp)?;
        let p = paged.as_mut().ok_or_else(no_pool)?;
        let d = p
            .owners
            .get_mut(seq)
            .and_then(OwnerCell::draft_mut)
            .ok_or_else(|| bad(format!("owner {seq} has no draft")))?;
        m.draft_lazy_with_persist(&store.model, d, h, emb, persist_state)
    }

    /// `n` drafts after `anchor` on `seq`'s settled draft, drawn as the
    /// target samples; the draft is settled again after.
    fn propose(
        &mut self,
        seq: SeqId,
        anchor: u32,
        n: usize,
        params: &ChatParams,
        rng: &mut dyn Rng,
    ) -> Result<DsparkProposal> {
        if n == 0 {
            if let Ok(p) = self.paged() {
                let hist = p.live_tokens(seq);
                if let Ok(Some(prefetched)) = self
                    .store
                    .model
                    .prefetch_engram_tokens(&[(hist, &[anchor])])
                {
                    self.store.model.arm_decode_engram(prefetched);
                }
            }
            return Ok(empty_proposal());
        }
        self.settle(seq)?;
        let last = self
            .owner_len(seq)
            .checked_sub(1)
            .ok_or_else(|| bad(format!("owner {seq} proposes on an empty cell")))?;
        let (seed, anchor_warm) = {
            let p = self.paged()?;
            let seed = p
                .owners
                .get(seq)
                .and_then(OwnerCell::draft)
                .and_then(|d| d.seed(last))
                .cloned()
                .ok_or_else(|| bad(format!("owner {seq} has no seed for row {last}")))?;
            // Stage 1 early Engram prefetch: warm anchor token rows while MTP runs on GPU.
            let hist = p.live_tokens(seq);
            let warm = self.store.model.warm_engram_anchors(&[(hist, anchor)]).ok();
            (seed, warm)
        };
        let drawn = self.draw(seq, seed, anchor, n, params, rng);
        drop(anchor_warm);
        let settled = self.settle(seq);
        let out = drawn?;
        settled?;
        // Stage 2 early Engram prefetch: kick off [anchor, drafts..] reads before verify.
        if let Ok(p) = self.paged() {
            let mut verify_ids = Vec::with_capacity(1 + out.draft_ids.len());
            verify_ids.push(anchor);
            let mut ids_ok = true;
            for &d in &out.draft_ids {
                match u32::try_from(d) {
                    Ok(id) => verify_ids.push(id),
                    Err(_) => {
                        ids_ok = false;
                        break;
                    }
                }
            }
            if ids_ok {
                let hist = p.live_tokens(seq);
                if let Ok(Some(prefetched)) = self
                    .store
                    .model
                    .prefetch_engram_tokens(&[(hist, &verify_ids)])
                {
                    self.store.model.arm_decode_engram(prefetched);
                }
            }
        }
        Ok(out)
    }

    fn draw(
        &mut self,
        seq: SeqId,
        mut h: MxArray,
        anchor: u32,
        n: usize,
        params: &ChatParams,
        rng: &mut dyn Rng,
    ) -> Result<DsparkProposal> {
        let rb = if self.drafter.as_mtp().is_some_and(|m| m.cuda_fast_active()) {
            self.paged()
                .ok()
                .and_then(|p| p.owners.get(seq))
                .and_then(OwnerCell::draft)
                .map(|d| DraftRollback::capture_for_proposal(d, n))
        } else {
            None
        };
        let res: Result<DsparkProposal> = (|| {
            let _scope = stats::DeferScope::enter();
            let mut out = empty_proposal();
            let target = params.sampling_config.unwrap_or_default();
            let greedy = crate::sampling::is_greedy_temperature(target.temperature.unwrap_or(1.0));
            let cfg = crate::engine::mtp_decode::mtp_draft_sampling_config(target);
            let mut tok = MxArray::from_uint32(&[anchor], &[1])?;
            let mut step_ids: Vec<MxArray> = Vec::with_capacity(n);
            let mut step_dists: Vec<MxArray> = Vec::new();
            for step in 0..n {
                let emb = self.store.model.weights().token_embd().rows(&tok)?;
                let (next, logits) =
                    self.draft_row_lazy_with_persist(seq, &h, &emb, step + 1 < n)?;
                let logits = logits.reshape(&[-1])?;
                let (id, dist) = if greedy {
                    (logits.argmax(-1, None)?.astype(DType::Int32)?, None)
                } else {
                    let dist = crate::sampling::sampling_distribution(&logits, Some(cfg))?
                        .astype(DType::Float32)?;
                    let id = crate::sampling::sample_dense_distribution_array(&dist, &mut *rng)?;
                    (id, Some(dist))
                };
                let id_1d = id.reshape(&[1])?;
                if let Some(d) = dist {
                    step_dists.push(d);
                }
                if step + 1 < n {
                    tok = id_1d.clone();
                    h = next;
                }
                step_ids.push(id_1d);
            }
            if step_ids.is_empty() {
                return Ok(out);
            }
            let packed_ids = if step_ids.len() == 1 {
                step_ids[0].clone()
            } else {
                MxArray::concatenate_many(step_ids.iter().collect(), Some(0))?
            };
            let mut eval_targets: Vec<&MxArray> = Vec::with_capacity(1 + step_dists.len());
            eval_targets.push(&packed_ids);
            eval_targets.extend(step_dists.iter());
            stats::eval(&eval_targets, "hy_v4_flash MTP proposal")?;
            let host_ids = packed_ids.to_int32()?;
            if host_ids.len() != step_ids.len() {
                return Err(bad(format!(
                    "draft id count mismatch: got {}, expected {}",
                    host_ids.len(),
                    step_ids.len()
                )));
            }
            for &v in host_ids.as_ref() {
                u32::try_from(v).map_err(|_| bad(format!("draft id {v}")))?;
                out.draft_ids.push(v);
            }
            out.draft_dists = step_dists;
            Ok(out)
        })();
        if res.is_err() {
            if let Some(rb) = rb
                && let Ok(p) = self.paged_mut()
                && let Some(d) = p.owners.get_mut(seq).and_then(OwnerCell::draft_mut)
            {
                crate::array::synchronize();
                rb.restore(d);
            }
        } else {
            drop(rb);
        }
        res
    }

    /// Batched MTP proposals across all eligible lanes: shares `embed_tokens`,
    /// `eh_proj`, `mla.project_at`, `mla.finish_with_gate`, `ffn`,
    /// `shared_head_norm`, and the vocab head in one pass per depth step, with
    /// lazy GPU token-to-embedding chaining and a single `stats::eval` across
    /// all depth steps.
    fn propose_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        if requests.is_empty() {
            return Vec::new();
        }
        if !self.drafter.is_mtp() {
            return requests.iter().map(|_| Err(no_mtp())).collect();
        }
        let grants: Vec<usize> = match self.paged_mut() {
            Ok(p) => {
                let row_cap = p.row_cap;
                requests
                    .iter()
                    .map(|req| p.spec.budget.grant(req.seq_id, req.max_drafts, row_cap))
                    .collect()
            }
            Err(e) => {
                return requests
                    .iter()
                    .map(|_| Err(Error::from_reason(e.reason.clone())))
                    .collect();
            }
        };

        struct ActiveLane {
            req_idx: usize,
            seq: SeqId,
            grant: usize,
            greedy: bool,
            cfg: crate::sampling::SamplingConfig,
            h: MxArray,
            tok: MxArray,
            step_ids: Vec<MxArray>,
            step_dists: Vec<MxArray>,
        }

        let mut results: Vec<Result<DsparkProposal>> =
            (0..requests.len()).map(|_| Ok(empty_proposal())).collect();
        let mut active: Vec<ActiveLane> = Vec::with_capacity(requests.len());
        let mut seen = HashSet::with_capacity(requests.len());

        for (i, (&grant, req)) in grants.iter().zip(requests.iter()).enumerate() {
            if grant == 0 {
                continue;
            }
            if !seen.insert(req.seq_id) {
                results[i] = Err(bad(format!(
                    "duplicate owner {} in proposal batch",
                    req.seq_id
                )));
                continue;
            }
            if let Err(e) = self.settle(req.seq_id) {
                results[i] = Err(e);
                continue;
            }
            let last = match self.owner_len(req.seq_id).checked_sub(1) {
                Some(l) => l,
                None => {
                    results[i] = Err(bad(format!(
                        "owner {} proposes on an empty cell",
                        req.seq_id
                    )));
                    continue;
                }
            };
            let seed = match self
                .paged()
                .ok()
                .and_then(|p| p.owners.get(req.seq_id))
                .and_then(OwnerCell::draft)
                .and_then(|d| d.seed(last))
                .cloned()
            {
                Some(s) => s,
                None => {
                    results[i] = Err(bad(format!(
                        "owner {} has no seed for row {last}",
                        req.seq_id
                    )));
                    continue;
                }
            };
            let tok = match MxArray::from_uint32(&[req.anchor], &[1]) {
                Ok(t) => t,
                Err(e) => {
                    results[i] = Err(e);
                    continue;
                }
            };
            let target = req.params.sampling_config.unwrap_or_default();
            let greedy = crate::sampling::is_greedy_temperature(target.temperature.unwrap_or(1.0));
            let cfg = crate::engine::mtp_decode::mtp_draft_sampling_config(target);
            active.push(ActiveLane {
                req_idx: i,
                seq: req.seq_id,
                grant,
                greedy,
                cfg,
                h: seed,
                tok,
                step_ids: Vec::with_capacity(grant),
                step_dists: Vec::new(),
            });
        }

        if active.is_empty() {
            if let Ok(p) = self.paged() {
                arm_decode_engram_prefetch(&self.store, p, requests, &results);
            }
            return results;
        }

        // Stage 1 early Engram prefetch: warm anchor token rows across all
        // succeeding lanes while the MTP drafter runs on GPU.
        let anchor_warm = self.paged().ok().and_then(|p| {
            let owner_anchors: Vec<(&[u32], u32)> = requests
                .iter()
                .enumerate()
                .filter(|(i, _)| results[*i].is_ok())
                .map(|(_, req)| (p.live_tokens(req.seq_id), req.anchor))
                .collect();
            self.store.model.warm_engram_anchors(&owner_anchors).ok()
        });

        let max_depth = active.iter().map(|l| l.grant).max().unwrap_or(0);
        let dim = self.store.model.cfg().dim as i64;
        let (was, mut cells) = match self.paged_mut() {
            Ok(p) => {
                let was = p.owners.active();
                let mut cells = Vec::with_capacity(active.len());
                let mut taken_ok = true;
                for lane in &active {
                    match p.owners.take(lane.seq) {
                        Some(cell) => cells.push((lane.seq, cell)),
                        None => {
                            taken_ok = false;
                            break;
                        }
                    }
                }
                if !taken_ok {
                    for (seq, cell) in cells {
                        let _ = p.owners.put(seq, cell);
                    }
                    let _ = reactivate(p, was);
                    for lane in &active {
                        results[lane.req_idx] =
                            Err(bad(format!("owner {} lost its cell", lane.seq)));
                    }
                    return results;
                }
                (was, cells)
            }
            Err(e) => {
                for lane in &active {
                    results[lane.req_idx] = Err(Error::from_reason(e.reason.clone()));
                }
                return results;
            }
        };

        // Hold pre-proposal materialized GPU handles across the entire
        // multi-depth loop and final `stats::eval` so any late eval failure
        // restores every lane's committed draft state instead of leaving
        // poisoned unevaluated handles behind.
        let rollbacks: Vec<Option<DraftRollback>> =
            if self.drafter.as_mtp().is_some_and(|m| m.cuda_fast_active()) {
                cells
                    .iter()
                    .enumerate()
                    .map(|(idx, (_, cell))| {
                        cell.draft()
                            .map(|d| DraftRollback::capture_for_proposal(d, active[idx].grant))
                    })
                    .collect()
            } else {
                Vec::new()
            };

        let run_res: Result<Vec<i32>> = (|| {
            let tp_mtp = stats::prof_start();
            let _scope = stats::DeferScope::enter();
            let m = self.drafter.as_mtp().ok_or_else(no_mtp)?;
            let model = &self.store.model;
            let token_embd = model.weights().token_embd();

            for step in 0..max_depth {
                let step_indices: Vec<usize> = active
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, lane)| (step < lane.grant).then_some(idx))
                    .collect();
                let b = step_indices.len();
                if b == 0 {
                    break;
                }

                let tok_batch = if b == 1 {
                    active[step_indices[0]].tok.clone()
                } else {
                    let toks: Vec<&MxArray> =
                        step_indices.iter().map(|&idx| &active[idx].tok).collect();
                    MxArray::concatenate_many(toks, Some(0))?
                };
                let emb_batch = token_embd.rows(&tok_batch)?;

                let h_rows: Vec<MxArray> = step_indices
                    .iter()
                    .map(|&idx| active[idx].h.reshape(&[1, dim]))
                    .collect::<Result<_>>()?;
                let h_batch = if b == 1 {
                    h_rows[0].clone()
                } else {
                    MxArray::concatenate_many(h_rows.iter().collect(), Some(0))?
                };

                let mut step_set = vec![false; cells.len()];
                for &idx in &step_indices {
                    step_set[idx] = true;
                }
                let mut drafts: Vec<&mut super::mtp::Draft> = Vec::with_capacity(b);
                for (idx, (seq, cell)) in cells.iter_mut().enumerate() {
                    if step_set[idx] {
                        let d = cell
                            .draft_mut()
                            .ok_or_else(|| bad(format!("owner {seq} has no draft")))?;
                        drafts.push(d);
                    }
                }

                let persist_lanes: Vec<bool> = step_indices
                    .iter()
                    .map(|&idx| step + 1 < active[idx].grant)
                    .collect();
                let (h_next, logits) = m.draft_batch_with_persist(
                    model,
                    &mut drafts,
                    &h_batch,
                    &emb_batch,
                    &persist_lanes,
                )?;
                let lane_specs: Vec<(bool, crate::sampling::SamplingConfig)> = step_indices
                    .iter()
                    .map(|&idx| (active[idx].greedy, active[idx].cfg))
                    .collect();
                let mut rngs: Vec<&mut dyn Rng> = Vec::with_capacity(b);
                let mut step_cursor = 0usize;
                for (req_idx, req) in requests.iter_mut().enumerate() {
                    if step_cursor < b && active[step_indices[step_cursor]].req_idx == req_idx {
                        rngs.push(&mut *req.rng);
                        step_cursor += 1;
                    }
                }
                if rngs.len() != b {
                    return Err(bad("MTP proposal batch rng index mismatch"));
                }
                let (step_ids, step_dists) =
                    sample_mtp_step_batch(&logits, &lane_specs, &mut rngs)?;

                for (j, ((&idx, id_1d), dist)) in step_indices
                    .iter()
                    .zip(step_ids)
                    .zip(step_dists)
                    .enumerate()
                {
                    let lo = j as i64;
                    let hi = lo + 1;
                    let lane = &mut active[idx];
                    if let Some(d) = dist {
                        lane.step_dists.push(d);
                    }
                    if step + 1 < lane.grant {
                        lane.tok = id_1d.clone();
                        lane.h = if b == 1 {
                            h_next.clone()
                        } else {
                            h_next.slice(&[lo, 0], &[hi, dim])?
                        };
                    }
                    lane.step_ids.push(id_1d);
                }
            }

            let all_id_refs: Vec<&MxArray> = active
                .iter()
                .flat_map(|lane| lane.step_ids.iter())
                .collect();
            if all_id_refs.is_empty() {
                stats::prof_end(stats::Phase::Mtp, tp_mtp, &[])?;
                return Ok(Vec::new());
            }
            let packed_ids = if all_id_refs.len() == 1 {
                all_id_refs[0].clone()
            } else {
                MxArray::concatenate_many(all_id_refs, Some(0))?
            };
            let mut eval_targets: Vec<&MxArray> = Vec::new();
            eval_targets.push(&packed_ids);
            for lane in &active {
                eval_targets.extend(lane.step_dists.iter());
            }
            stats::eval(&eval_targets, "hy_v4_flash MTP proposal batch")?;
            let host_ids = packed_ids.to_int32()?;
            stats::prof_end(stats::Phase::Mtp, tp_mtp, &[])?;
            Ok(host_ids.to_vec())
        })();

        drop(anchor_warm);

        if run_res.is_err() && !rollbacks.is_empty() {
            crate::array::synchronize();
            for ((_, cell), rb) in cells.iter_mut().zip(rollbacks) {
                if let (Some(d), Some(rb)) = (cell.draft_mut(), rb) {
                    rb.restore(d);
                }
            }
        } else {
            drop(rollbacks);
        }

        if let Ok(p) = self.paged_mut() {
            for (seq, cell) in cells {
                let _ = p.owners.put(seq, cell);
            }
            let _ = reactivate(p, was);
        }

        let mut id_cursor = 0usize;
        for lane in &active {
            let count = lane.step_ids.len();
            let settle_res = self.settle(lane.seq);
            let host_ids = match &run_res {
                Ok(ids) => ids,
                Err(e) => {
                    results[lane.req_idx] = Err(Error::from_reason(e.reason.clone()));
                    id_cursor += count;
                    continue;
                }
            };
            if let Err(e) = settle_res {
                results[lane.req_idx] = Err(e);
                id_cursor += count;
                continue;
            }
            let end = id_cursor + count;
            if end > host_ids.len() {
                results[lane.req_idx] = Err(bad(format!(
                    "draft id count mismatch: need {end}, got {}",
                    host_ids.len()
                )));
                id_cursor = end;
                continue;
            }
            let mut proposal = empty_proposal();
            let mut lane_err = None;
            for &v in &host_ids[id_cursor..end] {
                if u32::try_from(v).is_ok() {
                    proposal.draft_ids.push(v);
                } else {
                    lane_err = Some(bad(format!("draft id {v}")));
                    break;
                }
            }
            id_cursor = end;
            if let Some(e) = lane_err {
                results[lane.req_idx] = Err(e);
            } else {
                proposal.draft_dists = lane.step_dists.clone();
                results[lane.req_idx] = Ok(proposal);
            }
        }
        // Stage 2 early Engram prefetch: arm verify batch tokens across all
        // succeeding lanes so SSD/mmap reads overlap with speculative setup +
        // trunk layers 0..1.
        if let Ok(p) = self.paged() {
            arm_decode_engram_prefetch(&self.store, p, requests, &results);
        }
        results
    }

    /// Maps each DFly2 `target_kv_layers` trunk index to its paged pool layer id.
    fn dfly2_target_pool_layers(&self, target_layers: &[usize]) -> Result<Vec<u32>> {
        let map = paged::pool_layers(self.store.model.cfg());
        let mut out = Vec::with_capacity(target_layers.len());
        for &layer_idx in target_layers {
            let pool_layer = map.get(layer_idx).copied().flatten().ok_or_else(|| {
                bad(format!(
                    "DFly2 target layer {layer_idx} is not an indexed trunk layer"
                ))
            })?;
            out.push(pool_layer);
        }
        Ok(out)
    }

    /// Single-lane DFly2-B6 draft proposal on paged KV caches (used by
    /// exclusive paged turns and scheduled single-lane propose).
    pub(super) fn propose_dfly2_one(
        &mut self,
        seq: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn Rng,
    ) -> Result<DsparkProposal> {
        self.propose_dfly2_one_inner(seq, anchor, max_drafts, params, rng, true)
    }

    fn propose_dfly2_one_inner(
        &mut self,
        seq: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn Rng,
        arm_engram: bool,
    ) -> Result<DsparkProposal> {
        if max_drafts == 0 {
            return Ok(empty_proposal());
        }
        #[cfg(feature = "test-hooks")]
        if let Some(err) = take_test_dfly2_solo_fault(seq) {
            return Err(err);
        }
        let target_layers = self
            .drafter
            .as_dfly2()
            .ok_or_else(|| bad("DFly2 proposal requested without DFly2 drafter"))?
            .config()
            .target_kv_layers
            .clone();
        let pool_layers = self.dfly2_target_pool_layers(&target_layers)?;
        let Inner {
            store,
            drafter,
            paged,
            ..
        } = self;
        let dfly2 = drafter
            .as_dfly2()
            .ok_or_else(|| bad("DFly2 proposal requested without DFly2 drafter"))?;
        let (prop, _anchor_warm) = {
            let p = paged.as_ref().ok_or_else(no_pool)?;
            let (pos, seed) = validate_dfly2_lane(p, seq, target_layers.len())?;

            // Stage 1 early Engram prefetch: warm anchor token rows while DFly2 runs on GPU.
            let anchor_warm = if arm_engram {
                let hist = p.live_tokens(seq);
                store.model.warm_engram_anchors(&[(hist, anchor)]).ok()
            } else {
                None
            };

            let mut planes: Vec<(MxArray, MxArray)> = Vec::with_capacity(pool_layers.len());
            if pos >= 1 {
                for &pool_layer in &pool_layers {
                    planes.push(paged::planes(&p.adapter, pool_layer)?);
                }
            }
            let kv_views: Vec<TargetLayerKv<'_>> = match seed {
                Some(s) => planes
                    .iter()
                    .zip(&s.topk_slots)
                    .map(|((k0, k1), topk)| TargetLayerKv::Present {
                        keys: KeyRows::Split(k0, k1),
                        topk,
                    })
                    .collect(),
                None => vec![TargetLayerKv::Empty; target_layers.len()],
            };
            let target_cfg = params.sampling_config.unwrap_or_default();
            let greedy =
                crate::sampling::is_greedy_temperature(target_cfg.temperature.unwrap_or(1.0));
            let sampling = if greedy {
                Dfly2LaneSampling::Greedy
            } else {
                Dfly2LaneSampling::Stochastic {
                    config: target_cfg,
                    rng,
                    sparse_top_k: spec::dfly2_sparse_top_k(params, greedy),
                }
            };
            let rope_delta = p.owners.get(seq).map_or(0, OwnerCell::rope_delta);
            let rope_pos = shifted_rope_pos(pos, rope_delta)?;
            let mut lane = Dfly2LaneInput {
                anchor,
                cache_len: pos,
                rope_pos,
                h_prev: seed.map(|s| &s.h_prev),
                target_kv: &kv_views,
                max_drafts: max_drafts.min(dfly2.max_drafts()),
                sampling,
            };
            let weights = store.model.weights();
            (
                dfly2.propose_one(weights.token_embd(), weights.output(), &mut lane),
                anchor_warm,
            )
        };
        let prop = prop?;
        // Stage 2 early Engram prefetch: kick off [anchor, drafts..] SSD reads before verify.
        if arm_engram {
            let p = paged.as_ref().ok_or_else(no_pool)?;
            let mut verify_ids = Vec::with_capacity(1 + prop.draft_ids.len());
            verify_ids.push(anchor);
            let mut ids_ok = true;
            for &d in &prop.draft_ids {
                match u32::try_from(d) {
                    Ok(id) => verify_ids.push(id),
                    Err(_) => {
                        ids_ok = false;
                        break;
                    }
                }
            }
            if ids_ok {
                let hist = p.live_tokens(seq);
                if let Ok(Some(prefetched)) =
                    store.model.prefetch_engram_tokens(&[(hist, &verify_ids)])
                {
                    store.model.arm_decode_engram(prefetched);
                }
            }
        }
        Ok(from_dfly2_proposal(prop))
    }

    /// Batched multi-lane DFly2-B6 draft proposal across all valid `cap > 0`
    /// lanes in ONE GPU pass. Any lane failing `(pos, block_table_gen,
    /// table_identity)` validation is isolated with a per-lane `Err` before
    /// batching; if the batched Metal pass fails, batch outputs are discarded
    /// (never re-eval'd) and each lane retries solo via [`Self::propose_dfly2_one_inner`].
    fn propose_dfly2_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        if requests.is_empty() {
            return Vec::new();
        }
        let target_layers = match self.drafter.as_dfly2() {
            Some(d) => d.config().target_kv_layers.clone(),
            None => {
                return requests
                    .iter()
                    .map(|_| Err(bad("DFly2 proposal requested without DFly2 drafter")))
                    .collect();
            }
        };
        let pool_layers = match self.dfly2_target_pool_layers(&target_layers) {
            Ok(v) => v,
            Err(e) => {
                return requests
                    .iter()
                    .map(|_| Err(Error::from_reason(e.reason.clone())))
                    .collect();
            }
        };
        let grants: Vec<usize> = match self.paged_mut() {
            Ok(p) => {
                let row_cap = p.row_cap;
                requests
                    .iter()
                    .map(|req| p.spec.budget.grant(req.seq_id, req.max_drafts, row_cap))
                    .collect()
            }
            Err(e) => {
                return requests
                    .iter()
                    .map(|_| Err(Error::from_reason(e.reason.clone())))
                    .collect();
            }
        };

        let mut results: Vec<Result<DsparkProposal>> =
            (0..requests.len()).map(|_| Ok(empty_proposal())).collect();
        let mut retry_list: Vec<(usize, SeqId, usize)> = Vec::new();
        let batch_err_out: Option<Error>;

        {
            let Inner {
                store,
                drafter,
                paged,
                ..
            } = self;
            let Some(dfly2) = drafter.as_dfly2() else {
                return requests
                    .iter()
                    .map(|_| Err(bad("DFly2 proposal requested without DFly2 drafter")))
                    .collect();
            };
            let p = match paged.as_ref() {
                Some(p) => p,
                None => {
                    return requests.iter().map(|_| Err(no_pool())).collect();
                }
            };

            struct ActiveDfly2<'a> {
                req_idx: usize,
                seq: SeqId,
                grant: usize,
                pos: usize,
                rope_pos: u64,
                seed: Option<&'a Dfly2Seed>,
            }

            let mut active: Vec<ActiveDfly2<'_>> = Vec::with_capacity(requests.len());
            let mut seen = HashSet::with_capacity(requests.len());
            for (i, (&grant, req)) in grants.iter().zip(requests.iter()).enumerate() {
                if grant == 0 {
                    continue;
                }
                if !seen.insert(req.seq_id) {
                    results[i] = Err(bad(format!(
                        "duplicate owner {} in DFly2 proposal batch",
                        req.seq_id
                    )));
                    continue;
                }
                match validate_dfly2_lane(p, req.seq_id, target_layers.len()).and_then(
                    |(pos, seed)| {
                        let rope_delta = p.owners.get(req.seq_id).map_or(0, OwnerCell::rope_delta);
                        let rope_pos = shifted_rope_pos(pos, rope_delta)?;
                        Ok((pos, rope_pos, seed))
                    },
                ) {
                    Ok((pos, rope_pos, seed)) => active.push(ActiveDfly2 {
                        req_idx: i,
                        seq: req.seq_id,
                        grant,
                        pos,
                        rope_pos,
                        seed,
                    }),
                    Err(e) => {
                        results[i] = Err(e);
                    }
                }
            }

            if active.is_empty() {
                arm_decode_engram_prefetch(store, p, requests, &results);
                return results;
            }

            // Stage 1 early Engram prefetch: warm anchor tokens across surviving
            // lanes while DFly2 runs on the GPU; keep handles alive through Stage 2.
            let owner_anchors: Vec<(&[u32], u32)> = requests
                .iter()
                .enumerate()
                .filter(|(i, _)| results[*i].is_ok())
                .map(|(_, req)| (p.live_tokens(req.seq_id), req.anchor))
                .collect();
            let _anchor_warm = store.model.warm_engram_anchors(&owner_anchors).ok();

            let any_pos = active.iter().any(|l| l.pos >= 1);
            let mut planes: Vec<(MxArray, MxArray)> = Vec::with_capacity(pool_layers.len());
            if any_pos {
                for &pool_layer in &pool_layers {
                    match paged::planes(&p.adapter, pool_layer) {
                        Ok(pair) => planes.push(pair),
                        Err(e) => {
                            for lane in &active {
                                results[lane.req_idx] = Err(Error::from_reason(e.reason.clone()));
                            }
                            return results;
                        }
                    }
                }
            }

            let mut kv_storage: Vec<Vec<TargetLayerKv<'_>>> = Vec::with_capacity(active.len());
            for lane in &active {
                let views = match lane.seed {
                    Some(s) => planes
                        .iter()
                        .zip(&s.topk_slots)
                        .map(|((k0, k1), topk)| TargetLayerKv::Present {
                            keys: KeyRows::Split(k0, k1),
                            topk,
                        })
                        .collect(),
                    None => vec![TargetLayerKv::Empty; target_layers.len()],
                };
                kv_storage.push(views);
            }

            let max_drafts_cap = dfly2.max_drafts();
            let mut lane_inputs: Vec<Dfly2LaneInput<'_>> = Vec::with_capacity(active.len());
            let mut req_iter = requests.iter_mut().enumerate();
            for (lane, kv_views) in active.iter().zip(&kv_storage) {
                let req = loop {
                    match req_iter.next() {
                        Some((idx, r)) if idx == lane.req_idx => break r,
                        Some(_) => continue,
                        None => {
                            for m in &active {
                                results[m.req_idx] = Err(bad("DFly2 proposal index mismatch"));
                            }
                            return results;
                        }
                    }
                };
                let target_cfg = req.params.sampling_config.unwrap_or_default();
                let greedy =
                    crate::sampling::is_greedy_temperature(target_cfg.temperature.unwrap_or(1.0));
                let sampling = if greedy {
                    Dfly2LaneSampling::Greedy
                } else {
                    Dfly2LaneSampling::Stochastic {
                        config: target_cfg,
                        rng: &mut *req.rng,
                        sparse_top_k: spec::dfly2_sparse_top_k(req.params, greedy),
                    }
                };
                lane_inputs.push(Dfly2LaneInput {
                    anchor: req.anchor,
                    cache_len: lane.pos,
                    rope_pos: lane.rope_pos,
                    h_prev: lane.seed.map(|s| &s.h_prev),
                    target_kv: kv_views.as_slice(),
                    max_drafts: lane.grant.min(max_drafts_cap),
                    sampling,
                });
            }

            let weights = store.model.weights();
            #[cfg(feature = "test-hooks")]
            let injected_err = if active.len() > 1 {
                take_test_dfly2_batch_fault()
            } else {
                None
            };
            #[cfg(not(feature = "test-hooks"))]
            let injected_err: Option<Error> = None;

            let batch_res = match injected_err {
                Some(e) => Err(e),
                None => {
                    dfly2.propose_batch(weights.token_embd(), weights.output(), &mut lane_inputs)
                }
            };
            // Release mutable borrows of `requests` before Stage 2 Engram prefetch.
            drop(lane_inputs);
            match batch_res {
                Ok(props) => {
                    for (lane, prop) in active.iter().zip(props) {
                        results[lane.req_idx] = Ok(from_dfly2_proposal(prop));
                    }
                    // Stage 2 early Engram prefetch across all succeeding lanes.
                    arm_decode_engram_prefetch(store, p, requests, &results);
                    return results;
                }
                Err(e) => {
                    batch_err_out = Some(e);
                    for lane in &active {
                        retry_list.push((lane.req_idx, lane.seq, lane.grant));
                    }
                }
            }
        }

        // Batch failed: discard batch outputs (never re-eval) and retry solo so
        // healthy peers survive cleanly.
        if retry_list.len() == 1 {
            if let Some(e) = batch_err_out {
                results[retry_list[0].0] = Err(e);
            }
            if let Some(p) = self.paged.as_ref() {
                arm_decode_engram_prefetch(&self.store, p, requests, &results);
            }
            return results;
        }
        if let Some(ref e) = batch_err_out {
            tracing::warn!(
                "hy_v4_flash DFly2 batch proposal failed across {} lanes ({}); retrying solo",
                retry_list.len(),
                e.reason
            );
        }
        for (req_idx, seq, grant) in retry_list {
            let req = &mut requests[req_idx];
            results[req_idx] = self.propose_dfly2_one_inner(
                seq,
                req.anchor,
                grant,
                req.params,
                &mut *req.rng,
                false,
            );
        }
        if let Some(p) = self.paged.as_ref() {
            arm_decode_engram_prefetch(&self.store, p, requests, &results);
        }
        results
    }

    /// One decode wave of `rows` (distinct owners) on settled drafts: every
    /// owner's trunk rows and the MTP rows they close. `hold_turn` is true for
    /// committed steps (`spec::Paged::forward_with_hidden`) and false for
    /// speculative verify waves (`verify_scheduled`, `spec::Paged::verify_step`).
    pub(super) fn mtp_wave(
        &mut self,
        rows: &[(SeqId, &[u32])],
        logits: Logits,
        hold_turn: bool,
    ) -> Result<Vec<Output>> {
        self.mtp_wave_inner(rows, logits, hold_turn, false)
    }

    fn mtp_wave_inner(
        &mut self,
        rows: &[(SeqId, &[u32])],
        logits: Logits,
        hold_turn: bool,
        async_head: bool,
    ) -> Result<Vec<Output>> {
        let lanes = self.paged()?.lanes;
        if rows.len() > lanes {
            return Err(bad(format!(
                "{} owners in a wave for {lanes} lanes",
                rows.len()
            )));
        }
        self.safe_point()?;
        for &(seq, _) in rows {
            self.settle(seq)?;
        }
        let wave: Vec<Rows<'_>> = rows
            .iter()
            .map(|&(seq, ids)| Rows {
                seq,
                ids,
                logits,
                hidden: false,
                topk: false,
            })
            .collect();
        self.wave_rows(
            &wave,
            RowKind::Decode,
            true,
            hold_turn,
            None,
            None,
            async_head,
        )
    }

    /// `seq`'s pool rows and cell cut to `len`; an owner that cannot go
    /// there is dropped.
    pub(super) fn cut_owner(&mut self, seq: SeqId, len: usize) -> Result<()> {
        let mtp_loaded = self.drafter.is_mtp();
        let cut = self.paged_mut()?.cut_owner(seq, len, mtp_loaded)?;
        if cut > 0 {
            self.waves.cut(seq, cut);
        }
        Ok(())
    }

    /// Reserves `rows` more pool rows for `seq`; false when they do not
    /// fit (`rows_fit`) or the pool refuses.
    pub fn reserve_rows(&mut self, seq: SeqId, rows: usize) -> Result<bool> {
        self.activate_paged_seq(seq)?;
        let len = self.owner_len(seq);
        let ctx = self.store.ctx;
        let Inner {
            store,
            paged,
            waves,
            ..
        } = self;
        let p = paged.as_mut().ok_or_else(no_pool)?;
        if !rows_fit(rows, len, ctx, p.row_cap) {
            return Ok(false);
        }
        ensure_barrier_kv_headroom_parts(store, p, waves, seq, len.saturating_add(rows))?;
        let rows = u32::try_from(rows).map_err(|_| bad("rows exceed u32"))?;
        Ok(p.adapter.reserve_rows(rows).is_ok())
    }

    /// The scheduled verify: every row in one wave, logits
    /// `[rows, 1, vocab]` in row order; each owner's rows stay open until
    /// its commit. Synchronous on return (used by exclusive `Dfly2Paged::verify`).
    pub fn verify_scheduled(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        self.verify_scheduled_inner(rows, false)
    }

    /// Scheduled verify with optional deferred head/pool sync (`async_head = true`
    /// for DFly2 and NativeMtp scheduled verify waves, collapsing verify + accept
    /// into one GPU sync).
    pub fn verify_scheduled_inner(
        &mut self,
        rows: &[ScheduledVerifyRow],
        async_head: bool,
    ) -> Result<MxArray> {
        let lanes = self.paged()?.lanes;
        if rows.is_empty() {
            return Err(bad("a verify of no rows"));
        }
        if rows.len() > lanes {
            return Err(bad(format!(
                "{} owners in a verify wave for {lanes} lanes",
                rows.len()
            )));
        }
        let p = self.paged_mut()?;
        p.spec.budget.close();
        if !p.spec.open.is_empty() {
            return Err(bad("a verify while another is open"));
        }
        let mut seen = HashSet::with_capacity(rows.len());
        let mut spans = Vec::with_capacity(rows.len());
        for r in rows {
            if !seen.insert(r.seq_id) {
                return Err(bad(format!("duplicate owner {} in verify wave", r.seq_id)));
            }
            let start = self.owner_len(r.seq_id);
            if r.tokens.is_empty()
                || r.tokens.len() > LOOKAHEAD_MAX
                || r.first_position as usize != start
            {
                return Err(bad(format!(
                    "owner {}: {} verify rows at {} on a cell of {start}",
                    r.seq_id,
                    r.tokens.len(),
                    r.first_position
                )));
            }
            spans.push((r.seq_id, r.tokens.as_slice()));
        }
        if let Some(dfly2) = self.drafter.as_dfly2() {
            let target_layers = dfly2.config().target_kv_layers.clone();
            self.safe_point()?;
            let any_spec = rows.iter().any(|r| r.speculative);
            let wave: Vec<Rows<'_>> = rows
                .iter()
                .map(|r| Rows {
                    seq: r.seq_id,
                    ids: r.tokens.as_slice(),
                    logits: if r.speculative || r.tokens.len() > 1 {
                        Logits::All
                    } else {
                        Logits::Last
                    },
                    hidden: r.speculative,
                    topk: r.speculative,
                })
                .collect();
            let capture = any_spec.then_some(TopkCapture {
                layers: &target_layers,
                last_row_only: false,
            });
            let outs = self.wave_rows(
                &wave,
                RowKind::Decode,
                false,
                false,
                None,
                capture,
                async_head,
            )?;
            {
                let p = self.paged_mut()?;
                for r in rows {
                    p.spec.open.insert(
                        r.seq_id,
                        Open {
                            start: r.first_position as usize,
                            rows: r.tokens.len(),
                        },
                    );
                }
            }
            let res = (|| -> Result<MxArray> {
                let mut captures: Vec<(SeqId, Dfly2VerifyCapture)> = Vec::new();
                for (o, r) in outs.iter().zip(rows) {
                    if !r.speculative {
                        continue;
                    }
                    let hidden = o
                        .hidden
                        .as_ref()
                        .ok_or_else(|| {
                            bad(format!(
                                "owner {}: DFly2 verify returned no hidden",
                                r.seq_id
                            ))
                        })?
                        .clone();
                    let topk_slots = extract_ordered_topk(&o.topk, &target_layers, r.tokens.len())?;
                    captures.push((
                        r.seq_id,
                        Dfly2VerifyCapture {
                            start: r.first_position as usize,
                            rows: r.tokens.len(),
                            hidden,
                            topk_slots,
                        },
                    ));
                }
                let joined = join_logits(outs, rows)?;
                let p = self.paged_mut()?;
                for (seq, cap) in captures {
                    p.spec.dfly2_lanes.entry(seq).or_default().pending_verify = Some(cap);
                }
                Ok(joined)
            })();
            if res.is_err() {
                if async_head {
                    crate::array::synchronize();
                }
                for r in rows {
                    let _ = self.close_verify(r.seq_id, 0);
                }
            }
            return res;
        }
        let outs = self.mtp_wave_inner(&spans, Logits::All, false, async_head)?;
        let joined = join_logits(outs, rows);
        let p = self.paged_mut()?;
        for r in rows {
            p.spec.open.insert(
                r.seq_id,
                Open {
                    start: r.first_position as usize,
                    rows: r.tokens.len(),
                },
            );
        }
        if joined.is_err() {
            if async_head {
                crate::array::synchronize();
            }
            for r in rows {
                let _ = self.close_verify(r.seq_id, 0);
            }
        }
        joined
    }

    /// Closes `seq`'s open verify keeping `keep` rows, returning an unevaluated
    /// updated [`Dfly2Seed`] when `keep > 0` and a DFly2 verify capture was open.
    fn close_verify_inner(&mut self, seq: SeqId, keep: usize) -> Result<Option<Dfly2Seed>> {
        let (open, pending) = {
            let p = self.paged_mut()?;
            let open = p
                .spec
                .open
                .remove(&seq)
                .ok_or_else(|| bad(format!("owner {seq} commits with no open verify")))?;
            let pending = p
                .spec
                .dfly2_lanes
                .get_mut(&seq)
                .and_then(|l| l.pending_verify.take());
            (open, pending)
        };
        let len = match commit_len(open, keep) {
            Ok(len) => len,
            Err(e) => {
                let _ = self.cut_owner(seq, open.start);
                return Err(e);
            }
        };
        self.cut_owner(seq, len)?;
        if keep == 0 {
            return Ok(None);
        }
        let Some(cap) = pending else {
            return Ok(None);
        };
        if cap.start != open.start || cap.rows != open.rows {
            return Err(bad(format!(
                "owner {seq}: DFly2 verify capture ({}, {}) mismatches open ({}, {})",
                cap.start, cap.rows, open.start, open.rows
            )));
        }
        let row_idx = keep - 1;
        let h_prev = row_slice(&cap.hidden, row_idx)?;
        let mut topk_slots = Vec::with_capacity(cap.topk_slots.len());
        for t in &cap.topk_slots {
            topk_slots.push(row_slice(t, row_idx)?);
        }
        let p = self.paged()?;
        let cell = p
            .owners
            .get(seq)
            .ok_or_else(|| bad(format!("owner {seq} missing cell after commit")))?;
        if cell.len() != len {
            return Err(bad(format!(
                "owner {seq}: cell len {} != expected commit len {len}",
                cell.len()
            )));
        }
        let table_identity = p
            .adapter
            .block_table_for(seq)
            .ok_or_else(|| bad(format!("owner {seq} missing block table after commit")))?
            .metadata_identity();
        Ok(Some(Dfly2Seed {
            pos: len,
            block_table_gen: cell.block_table_gen(),
            table_identity,
            h_prev,
            topk_slots,
        }))
    }

    /// Closes `seq`'s open verify keeping `keep` rows.
    pub(super) fn close_verify(&mut self, seq: SeqId, keep: usize) -> Result<()> {
        if let Some(seed) = self.close_verify_inner(seq, keep)? {
            self.paged_mut()?
                .spec
                .dfly2_lanes
                .entry(seq)
                .or_default()
                .seed = Some(seed);
        }
        Ok(())
    }

    fn commit_scheduled(&mut self, rows: &[ScheduledVerifyCommit]) -> Vec<Result<()>> {
        let mut out: Vec<Result<()>> = Vec::with_capacity(rows.len());
        for c in rows {
            match self.close_verify_inner(c.seq_id, c.keep) {
                Ok(Some(seed)) => {
                    if let Ok(p) = self.paged_mut() {
                        p.spec.dfly2_lanes.entry(c.seq_id).or_default().seed = Some(seed);
                    }
                    out.push(Ok(()));
                }
                Ok(None) => out.push(Ok(())),
                Err(e) => out.push(Err(e)),
            }
        }
        let left: Vec<SeqId> = self
            .paged
            .as_ref()
            .map(|p| p.spec.open.keys().copied().collect())
            .unwrap_or_default();
        for seq in left {
            let _ = self.close_verify(seq, 0);
        }
        out
    }
}

/// Stage-2 early Engram prefetch across all succeeding proposal lanes (DFly2
/// or NativeMtp) in `requests` order (`[anchor, draft_ids...]`), arming
/// `Model` for the upcoming verify wave.
fn arm_decode_engram_prefetch(
    store: &Store,
    p: &Paged,
    requests: &[ScheduledProposalRequest<'_>],
    results: &[Result<DsparkProposal>],
) {
    let mut token_bufs: Vec<(SeqId, Vec<u32>)> = Vec::with_capacity(requests.len());
    for (req, res) in requests.iter().zip(results) {
        let Ok(prop) = res else {
            continue;
        };
        let mut ids = Vec::with_capacity(1 + prop.draft_ids.len());
        ids.push(req.anchor);
        let mut ok = true;
        for &d in &prop.draft_ids {
            match u32::try_from(d) {
                Ok(id) => ids.push(id),
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            token_bufs.push((req.seq_id, ids));
        }
    }
    if token_bufs.is_empty() {
        return;
    }
    let owner_seqs: Vec<(&[u32], &[u32])> = token_bufs
        .iter()
        .map(|(seq, ids)| (p.live_tokens(*seq), ids.as_slice()))
        .collect();
    if let Ok(Some(prefetched)) = store.model.prefetch_engram_tokens(&owner_seqs) {
        store.model.arm_decode_engram(prefetched);
    }
}

/// Converts a DFly2 proposal into the engine's `DsparkProposal`.
fn from_dfly2_proposal(prop: super::dfly2::Dfly2LaneProposal) -> DsparkProposal {
    DsparkProposal {
        draft_ids: prop.draft_ids,
        device_draft_ids: None,
        device_draft_sparse: prop.device_draft_sparse,
        draft_dists: prop.draft_dists,
        draft_sparse_dists: prop.draft_sparse_dists,
        keep_probabilities: None,
    }
}

/// Computes the shifted 1D RoPE position (`cache_len + rope_delta`) for DFly2.
fn shifted_rope_pos(cache_len: usize, rope_delta: i64) -> Result<u64> {
    let shifted = (cache_len as i64).checked_add(rope_delta).ok_or_else(|| {
        bad(format!(
            "DFly2 rope_pos overflow at {cache_len} + {rope_delta}"
        ))
    })?;
    u64::try_from(shifted).map_err(|_| bad(format!("negative DFly2 rope_pos {shifted}")))
}

/// Validates a paged lane's `(pos, block_table_gen, table_identity)` against
/// its [`Dfly2Seed`] before entering a batched or solo DFly2 proposal.
fn validate_dfly2_lane(
    p: &Paged,
    seq: SeqId,
    n_layers: usize,
) -> Result<(usize, Option<&Dfly2Seed>)> {
    if p.spec.open.contains_key(&seq) {
        return Err(bad(format!("owner {seq} has an open verify")));
    }
    let cell = p
        .owners
        .get(seq)
        .ok_or_else(|| bad(format!("owner {seq} has no cell")))?;
    let table = p
        .adapter
        .block_table_for(seq)
        .ok_or_else(|| bad(format!("owner {seq} has no block table")))?;
    let pos = cell.len();
    if pos == 0 {
        return Ok((0, None));
    }
    let seed = p
        .spec
        .dfly2_lanes
        .get(&seq)
        .and_then(|l| l.seed.as_ref())
        .ok_or_else(|| bad(format!("owner {seq} has no DFly2 seed at pos {pos}")))?;
    if seed.pos != pos {
        return Err(bad(format!(
            "owner {seq}: stale DFly2 seed at pos {} for cell len {pos}",
            seed.pos
        )));
    }
    if seed.block_table_gen != cell.block_table_gen() {
        return Err(bad(format!(
            "owner {seq}: DFly2 seed block_table_gen {} != cell {}",
            seed.block_table_gen,
            cell.block_table_gen()
        )));
    }
    let table_id = table.metadata_identity();
    if seed.table_identity != table_id {
        return Err(bad(format!(
            "owner {seq}: DFly2 seed table_identity {} != {}",
            seed.table_identity, table_id
        )));
    }
    if seed.topk_slots.len() != n_layers {
        return Err(bad(format!(
            "owner {seq}: DFly2 seed topk len {} != {n_layers}",
            seed.topk_slots.len()
        )));
    }
    Ok((pos, Some(seed)))
}

#[cfg(feature = "test-hooks")]
thread_local! {
    static TEST_DFLY2_BATCH_FAULT: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
    static TEST_DFLY2_SOLO_FAULT: std::cell::RefCell<Option<(SeqId, String)>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(feature = "test-hooks")]
fn take_test_dfly2_batch_fault() -> Option<Error> {
    TEST_DFLY2_BATCH_FAULT.with(|slot| slot.borrow_mut().take().map(Error::from_reason))
}

#[cfg(feature = "test-hooks")]
fn take_test_dfly2_solo_fault(seq: SeqId) -> Option<Error> {
    TEST_DFLY2_SOLO_FAULT.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.as_ref().is_some_and(|(s, _)| *s == seq) {
            guard.take().map(|(_, msg)| Error::from_reason(msg))
        } else {
            None
        }
    })
}

/// Test-only RAII guard injecting a one-shot DFly2 batch (and optional solo)
/// failure to verify batch -> solo fault isolation.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub struct TestDfly2FaultGuard;

#[cfg(feature = "test-hooks")]
impl TestDfly2FaultGuard {
    pub fn arm(batch_err: Option<&str>, solo_err: Option<(SeqId, &str)>) -> Self {
        TEST_DFLY2_BATCH_FAULT.with(|slot| *slot.borrow_mut() = batch_err.map(str::to_owned));
        TEST_DFLY2_SOLO_FAULT.with(|slot| {
            *slot.borrow_mut() = solo_err.map(|(seq, msg)| (seq, msg.to_owned()));
        });
        Self
    }
}

#[cfg(feature = "test-hooks")]
impl Drop for TestDfly2FaultGuard {
    fn drop(&mut self) {
        TEST_DFLY2_BATCH_FAULT.with(|slot| *slot.borrow_mut() = None);
        TEST_DFLY2_SOLO_FAULT.with(|slot| *slot.borrow_mut() = None);
    }
}

/// The verify's per-owner logits `[n, vocab]` as `[rows, 1, vocab]`.
fn join_logits(outs: Vec<Output>, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
    let mut parts = Vec::with_capacity(outs.len());
    for (o, r) in outs.into_iter().zip(rows) {
        let l = o
            .logits
            .ok_or_else(|| bad("a verify row returned no logits"))?;
        if l.shape_at(0)? as usize != r.tokens.len() {
            return Err(bad(format!(
                "owner {}: {} logits rows for {} verify rows",
                r.seq_id,
                l.shape_at(0)?,
                r.tokens.len()
            )));
        }
        parts.push(l);
    }
    let all = match parts.len() {
        0 => return Err(bad("a verify of no rows")),
        1 => parts.swap_remove(0),
        _ => MxArray::concatenate_many(parts.iter().collect(), Some(0))?,
    };
    all.expand_dims(1)
}

pub struct Prefix {
    pub cached: usize,
    pub suffix: usize,
}

enum PrimeOutcome {
    Ready(Prefix),
    FallbackExclusive,
}

impl PagedPrefix for Prefix {
    fn effective_cached_prefix_len(&self) -> usize {
        self.cached
    }

    fn suffix_len(&self) -> usize {
        self.suffix
    }
}

/// The exclusive lane's decode step of the active owner.
mod paged_step_vis {
    use super::Inner;

    pub struct PagedStep<'a>(pub(super) &'a mut Inner);
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use paged_step_vis::PagedStep;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use paged_step_vis::PagedStep;

impl PagedStepModel for PagedStep<'_> {
    const EVAL: EvalPolicy = EvalPolicy::AsyncTokenAndForcedLogits;
    /// The cells hold only forwarded rows: a replayed step would desync the
    /// history `save_paged_history` publishes.
    const FINAL_TOKEN_POLICY: FinalTokenPolicy = FinalTokenPolicy::AlwaysDrop;

    fn paged_step(&mut self, token: u32) -> Result<MxArray> {
        let seq = self
            .0
            .paged()?
            .owners
            .active()
            .ok_or_else(|| bad("a decode step without an active owner"))?;
        self.0.decode_rows(&[(seq, token)])
    }
}

impl PagedBackend for Inner {
    type PagedDecode<'a> = PagedStepper<PagedStep<'a>>;
    type PrefixState = Prefix;

    fn prime_prefix_state(
        &mut self,
        tokens: &[u32],
        reuse: bool,
        _: usize,
        _: &[u64],
        salt: u64,
    ) -> Result<Prefix> {
        self.prime(tokens, reuse, salt)
    }

    fn paged_prefill(&mut self, tokens: &[u32], _: &Prefix, stream: Stream) -> Result<MxArray> {
        let _ctx = StreamContext::new(stream);
        let seq = self
            .paged()?
            .owners
            .active()
            .ok_or_else(|| bad("a prefill without an active owner"))?;
        let capture_dfly2 = self.drafter.is_dfly2()
            && self
                .paged
                .as_ref()
                .is_some_and(|p| p.spec.dfly2_lanes.contains_key(&seq));
        self.prefill_rows(seq, tokens, true, capture_dfly2)?
            .ok_or_else(|| bad("the prefill returned no logits"))
    }

    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
        Ok(PagedStepper(PagedStep(self)))
    }

    /// The owner stays live without publishing its blocks: rows a decode
    /// wrote are not what a cold prefill writes. States published during
    /// the prefill stay.
    fn finalize_paged_turn(&mut self, reuse: bool, _: u64) {
        self.close_turn(reuse);
        let Some(p) = self.paged.as_mut() else {
            return;
        };
        let kept = if reuse {
            p.adapter.finalize_turn_keep_live_no_prefix()
        } else {
            if let Some(cell) = p.owners.active_cell_mut() {
                cell.bump_block_table_gen();
            }
            p.adapter.release_request().map(|_| ())
        };
        if kept.is_err() {
            self.drop_active();
        }
    }

    fn save_paged_history(&mut self, _: &[u32], _: &[u32], _: bool, reuse: bool) -> Result<()> {
        if reuse {
            let p = self.paged_mut()?;
            p.saved = p.adapter.request_tokens().to_vec();
        } else {
            self.drop_active();
        }
        Ok(())
    }

    fn abort_paged_turn(&mut self) {
        self.drop_active();
    }

    /// An exclusive MTP turn on the active owner, its first cycle's rows
    /// reserved; false (AR) when they do not fit.
    fn admit_paged_speculative_decode(&mut self, params: &ChatParams) -> Result<bool> {
        if !self.drafter.is_mtp() {
            return Ok(false);
        }
        let seq = self
            .paged()?
            .owners
            .active()
            .ok_or_else(|| bad("an MTP turn without an active owner"))?;
        self.settle(seq)?;
        if !self.settled_at(seq, self.owner_len(seq)) {
            return Ok(false);
        }
        self.reserve_rows(seq, turn_lookahead_rows(spec::PAGED_PLAN, params))
    }

    fn run_paged_speculative_decode(
        &mut self,
        args: PagedSpeculativeArgs<'_, '_, '_>,
    ) -> Result<()> {
        let PagedSpeculativeArgs {
            y,
            params,
            reasoning_tracker,
            profiler,
            max_new_tokens,
            eos_id,
            generated_tokens,
            token_history,
            finish_reason,
            first_token_instant,
            report_perf,
            generation_stream,
            cancel_flag,
            streaming,
            ..
        } = args;
        MxArray::async_eval_arrays(&[&y]);
        let mut rng = rand::rng();
        run_mtp_turn(
            self,
            &mut rng,
            MtpTurnArgs {
                y,
                depth: params.mtp_depth,
                params,
                reasoning_tracker,
                profiler,
                max_new_tokens,
                eos_id,
                generated_tokens,
                token_history,
                finish_reason,
                first_token_instant,
                report_perf,
                generation_stream,
                prompt_hidden: None,
                prompt_hidden_ids: None,
                cancel_flag,
            },
            streaming,
        )
        .map(drop)
    }
}

impl HybridSchedulerBackend for Inner {
    type FamilyCommand = std::convert::Infallible;
    type RestoreTicket = Hy4RestoreTicket;
    type OwnerState = Vec<u32>;
    type StepExecutor<'a> = HybridStepExecutor<'a, Self>;
    const SCHEDULER_NAME: &'static str = "hy_v4_flash";

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        self.paged.as_ref().map(|p| &p.adapter)
    }

    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        self.paged.as_mut().map(|p| &mut p.adapter)
    }

    fn ownerless_session_in_owner_tables(&self) -> bool {
        true
    }

    fn supports_scheduled_speculation(&self) -> bool {
        self.paged.is_some() && self.drafter.is_spec()
    }

    fn scheduled_sampled_rows(&self) -> bool {
        self.drafter.is_dfly2()
    }

    fn scheduled_prefix_probe_for(&self, seq: SeqId, tokens: &[u32], cache_salt: u64) -> u32 {
        if let Some(spec) = self.paged.as_ref().and_then(|p| p.media_specs.get(&seq)) {
            return self
                .probe_stored_media_ram(tokens, cache_salt, spec)
                .map_or(0, |depth| depth as u32);
        }
        self.scheduled_prefix_probe(tokens, cache_salt)
    }

    fn supports_scheduled_cached_media(&self) -> bool {
        self.vision.available() && self.paged.is_some()
    }

    fn cached_media_digest_limit(
        &self,
        owner_seq: Option<SeqId>,
        is_continue: bool,
        last_message_has_images: bool,
        cache_salt: u64,
    ) -> Option<CachedMediaDigestLimits> {
        if !self.vision.available() {
            return None;
        }
        let p = self.paged.as_ref()?;
        if is_continue && last_message_has_images {
            return None;
        }
        let has_owner_live = owner_seq.is_some_and(|seq| {
            p.adapter.is_live_for_continue_for(seq)
                && p.adapter.request_cache_salt_for(seq) == Some(cache_salt)
                && p.owners.get(seq).is_some_and(OwnerCell::is_media)
        });
        let has_ram_media = !is_continue && p.states.has_ram_media_prefix(cache_salt);
        (has_owner_live || has_ram_media).then_some(CachedMediaDigestLimits {
            max_images: super::media::MAX_MEDIA_DIGESTS,
            max_bytes_per_image: crate::vision::validate::MAX_IMAGE_BYTES,
            max_total_bytes: super::media::MAX_MEDIA_DIGESTS
                .saturating_mul(crate::vision::validate::MAX_IMAGE_BYTES),
        })
    }

    fn live_media_prefix_compatible(&self, seq: SeqId, tokens: &[u32], cache_salt: u64) -> bool {
        let Some(p) = self.paged.as_ref() else {
            return false;
        };
        if !p.adapter.is_live_for_continue_for(seq)
            || p.adapter.request_cache_salt_for(seq) != Some(cache_salt)
        {
            return false;
        }
        let Some(cell) = p.owners.get(seq) else {
            return false;
        };
        let cell_len = cell.len();
        let live = p.live_tokens(seq);
        if cell_len == 0
            || live.len() != cell_len
            || tokens.len() <= cell_len
            || !tokens.starts_with(live)
        {
            return false;
        }
        match p.media_specs.get(&seq) {
            Some(spec) => {
                cell.media_digests() == spec.digest_words.as_slice()
                    && cell.rope_delta() == spec.delta
                    && cell_len >= spec.last_image_end
            }
            None => {
                cell.is_media()
                    && cell_len >= cell.media_prompt_len()
                    && !tokens[cell_len..].contains(&super::engram::IMAGE_TOKEN)
            }
        }
    }

    fn may_admit_cached_media(
        &self,
        owner_seq: Option<SeqId>,
        is_continue: bool,
        cache_salt: u64,
        raw_digests: &[crate::engine::cache::ImageCacheDigest],
    ) -> bool {
        if !self.vision.available()
            || raw_digests.is_empty()
            || raw_digests.len() > super::media::MAX_MEDIA_DIGESTS
        {
            return false;
        }
        let Some(p) = self.paged.as_ref() else {
            return false;
        };
        let owner_live_digests = owner_seq.and_then(|seq| {
            if !p.adapter.is_live_for_continue_for(seq)
                || p.adapter.request_cache_salt_for(seq) != Some(cache_salt)
            {
                return None;
            }
            let cell = p.owners.get(seq)?;
            cell.is_media().then(|| cell.media_digests())
        });
        let has_ram_media = !is_continue && p.states.has_ram_media_prefix(cache_salt);
        if owner_live_digests.is_none() && !has_ram_media {
            return false;
        }
        let Some(digests) = super::media::digest_words(raw_digests) else {
            return false;
        };
        if owner_live_digests == Some(digests.as_slice()) {
            return true;
        }
        has_ram_media && p.states.has_matching_media_ram(&digests, cache_salt)
    }

    fn try_prepare_cached_media_turn(
        &mut self,
        seq: SeqId,
        admitted: &mut crate::engine::session::AdmittedPagedTurn,
        streaming: bool,
    ) -> Result<bool> {
        if admitted.images.is_empty()
            || !admitted.audio.is_empty()
            || !admitted.params.reuse_cache
            || self.paged.is_none()
        {
            return Ok(false);
        }
        let Some(cfg) = self.vision.config().cloned() else {
            return Ok(false);
        };
        let Ok(plans) = super::media::plan_images_header_only(&admitted.images, &cfg) else {
            return Ok(false);
        };
        let counts: Vec<usize> = plans.iter().map(|p| p.token_count).collect();
        let Ok(expanded_tokens) = super::media::expand_image_tokens(&admitted.tokens, &counts)
        else {
            return Ok(false);
        };
        let Ok(runs) = super::media::find_image_runs(&expanded_tokens, &counts) else {
            return Ok(false);
        };
        let last_image_end = runs.last().map_or(0, |&(_, end)| end);
        if last_image_end == 0 {
            return Ok(false);
        }
        let Ok((_, delta)) = super::media::build_mrope_positions(&expanded_tokens, &plans, &runs)
        else {
            return Ok(false);
        };
        let raw_digests: Vec<crate::engine::cache::ImageCacheDigest> =
            plans.iter().map(|p| p.digest).collect();
        let Some(digest_words) = super::media::digest_words(&raw_digests) else {
            return Ok(false);
        };
        let effective_window = self.store.ctx.min(u32::MAX as usize) as u32;
        let Ok(max_output) = crate::engine::scheduler::context_output_budget(
            expanded_tokens.len(),
            effective_window,
        ) else {
            return Ok(false);
        };
        let clamped_max_new = admitted
            .params
            .max_new_tokens
            .min(i32::try_from(max_output).unwrap_or(i32::MAX));
        let spec = ScheduledMediaSpec {
            plans,
            runs,
            digest_words,
            delta,
            last_image_end,
        };
        let Some(cached_depth) = self.probe_covering_media_prefix(
            seq,
            &expanded_tokens,
            admitted.params.cache_salt,
            &spec,
        ) else {
            return Ok(false);
        };
        if cached_depth < spec.last_image_end {
            return Ok(false);
        }
        admitted.tokens = expanded_tokens;
        admitted.images.clear();
        admitted.params.max_new_tokens = clamped_max_new;
        admitted.config.max_new_tokens = Some(clamped_max_new);
        admitted.plan = crate::engine::plan::TurnPlan::resolve(
            crate::engine::backend::ChatBackend::execution_plan(self),
            crate::engine::plan::TurnRequest {
                is_delta: false,
                input_media: crate::engine::plan::MediaCapabilities::NONE,
                context_media: crate::engine::plan::MediaCapabilities::IMAGES,
                speculative_requested: admitted.params.enable_mtp,
                streaming,
            },
        );
        if let Some(p) = self.paged.as_mut() {
            p.media_specs.insert(seq, spec);
        }
        Ok(true)
    }

    fn seq_preemptible(&self, seq: SeqId) -> bool {
        self.paged.as_ref().is_none_or(|p| {
            !p.media_specs.contains_key(&seq) && !p.owners.get(seq).is_some_and(OwnerCell::is_media)
        })
    }

    fn clear_scheduled_media_spec(&mut self, seq: SeqId) {
        if let Some(p) = self.paged.as_mut() {
            p.media_specs.remove(&seq);
        }
    }

    fn cached_media_prefix_ready(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _contended: bool,
    ) -> bool {
        if let Some(spec) = self.paged.as_ref().and_then(|p| p.media_specs.get(&seq_id)) {
            return reuse_cache
                && self
                    .probe_covering_media_prefix(seq_id, tokens, cache_salt, spec)
                    .is_some();
        }
        if tokens.contains(&super::engram::IMAGE_TOKEN) {
            return reuse_cache && self.live_media_prefix_compatible(seq_id, tokens, cache_salt);
        }
        true
    }

    fn prepare_cached_media_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        _owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _block_size: u32,
        _contended: bool,
    ) -> Result<CachedMediaPrefixOutcome<Self::PrefixState, Self::RestoreTicket>> {
        let created_table = self
            .paged
            .as_ref()
            .is_some_and(|p| p.adapter.block_table_for(seq_id).is_none());
        self.activate_paged_seq(seq_id)?;
        match self.prime_inner(tokens, reuse_cache, cache_salt, false, true)? {
            PrimeOutcome::Ready(prefix) => Ok(CachedMediaPrefixOutcome::Admission(
                ScheduledPrefixAdmission::Ready(prefix),
            )),
            PrimeOutcome::FallbackExclusive => {
                if created_table && let Some(p) = self.paged.as_mut() {
                    let _ = p.adapter.release_request_for(seq_id);
                }
                Ok(CachedMediaPrefixOutcome::FallbackExclusive)
            }
        }
    }

    /// The owner speculates from its prefill when its draft stands settled
    /// at `position` (for native MTP) or its paged cell matches `position`
    /// (for DFly2, registering the lane so the final prefill slice captures
    /// `Dfly2Seed`).
    fn begin_scheduled_speculation(&mut self, seq: SeqId, position: u32) -> Result<bool> {
        if !self.supports_scheduled_speculation() {
            return Ok(false);
        }
        match &self.drafter {
            SpecDrafter::None => Ok(false),
            SpecDrafter::NativeMtp(_) => {
                self.activate_row(seq)?;
                self.settle(seq)?;
                Ok(self.settled_at(seq, position as usize))
            }
            SpecDrafter::Dfly2(_) => {
                self.activate_row(seq)?;
                let pos = position as usize;
                let p = self.paged_mut()?;
                let Some(cell) = p.owners.get(seq) else {
                    return Ok(false);
                };
                if cell.len() != pos {
                    return Ok(false);
                }
                let table_gen = cell.block_table_gen();
                let tid = p
                    .adapter
                    .block_table_for(seq)
                    .map(|t| t.metadata_identity());
                let entry = p.spec.dfly2_lanes.entry(seq).or_default();
                entry.pending_verify = None;
                let keep_seed = entry.seed.as_ref().is_some_and(|s| {
                    s.pos == pos && s.block_table_gen == table_gen && tid == Some(s.table_identity)
                });
                if !keep_seed {
                    entry.seed = None;
                }
                Ok(true)
            }
        }
    }

    fn reserve_scheduled_speculation(&mut self, seq: SeqId, queries: usize) -> Result<bool> {
        let rows = self.paged()?.spec.budget.rows_for(seq, queries);
        let fits = self.reserve_rows(seq, rows)?;
        if fits {
            self.paged_mut()?.spec.budget.reserved_rows(seq, rows);
        }
        Ok(fits)
    }

    fn propose_scheduled(
        &mut self,
        seq: SeqId,
        anchor: u32,
        cap: usize,
        params: &ChatParams,
        rng: &mut dyn Rng,
        _confidence: bool,
    ) -> Result<DsparkProposal> {
        let p = self.paged_mut()?;
        let row_cap = p.row_cap;
        let n = p.spec.budget.grant(seq, cap, row_cap);
        match &self.drafter {
            SpecDrafter::Dfly2(_) => self.propose_dfly2_one(seq, anchor, n, params, rng),
            SpecDrafter::NativeMtp(_) => self.propose(seq, anchor, n, params, rng),
            SpecDrafter::None => Err(no_mtp()),
        }
    }

    fn propose_scheduled_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        match &self.drafter {
            SpecDrafter::Dfly2(_) => self.propose_dfly2_batch(requests),
            SpecDrafter::NativeMtp(_) => self.propose_batch(requests),
            SpecDrafter::None => requests.iter().map(|_| Err(no_mtp())).collect(),
        }
    }

    fn validate_scheduled_verify_row(&mut self, row: &ScheduledVerifyRow) -> Result<()> {
        let start = self.owner_len(row.seq_id);
        if row.tokens.is_empty()
            || row.tokens.len() > LOOKAHEAD_MAX
            || row.first_position as usize != start
        {
            return Err(bad(format!(
                "owner {}: {} verify rows at {} on a cell of {start}",
                row.seq_id,
                row.tokens.len(),
                row.first_position
            )));
        }
        let p = self.paged()?;
        if p.spec.open.contains_key(&row.seq_id) {
            return Err(bad(format!(
                "owner {} already has an open verify",
                row.seq_id
            )));
        }
        if p.adapter.block_table_for(row.seq_id).is_none() {
            return Err(bad(format!("owner {} has no block table", row.seq_id)));
        }
        Ok(())
    }

    fn run_scheduled_verify(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        self.verify_scheduled_inner(rows, self.drafter.is_dfly2() || self.drafter.is_mtp())
    }

    fn commit_scheduled_verify(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        Ok(self.commit_scheduled(rows))
    }

    /// An open verify of `seq` goes back to its start and any per-lane DFly2
    /// state is cleared.
    fn release_scheduled_speculation(&mut self, seq: SeqId) {
        let open = self
            .paged
            .as_ref()
            .is_some_and(|p| p.spec.open.contains_key(&seq));
        if open && let Err(e) = self.close_verify(seq, 0) {
            tracing::warn!("hy_v4_flash owner {seq}: {}", e.reason);
        }
        if let Some(p) = self.paged.as_mut() {
            p.spec.dfly2_lanes.remove(&seq);
        }
    }

    fn scheduler_capacity(&self) -> usize {
        self.paged.as_ref().map_or(1, |p| p.lanes)
    }

    fn scheduled_turn_opened(&mut self, seq: SeqId) {
        let edge = match self.paged.as_mut() {
            Some(p) => p.busy.opened(seq),
            None => return,
        };
        self.busy_edge(edge);
    }

    /// The turn's plan stays for its finalize, which publishes its turn
    /// state, or its abort or release, which drop it.
    fn scheduled_turn_closed(&mut self, seq: SeqId) {
        let edge = match self.paged.as_mut() {
            Some(p) => {
                p.media_specs.remove(&seq);
                p.busy.closed(seq)
            }
            None => return,
        };
        self.busy_edge(edge);
    }

    fn release_scheduled_cache(&mut self, seq: SeqId) -> Result<()> {
        let Some(p) = self.paged.as_mut() else {
            return Ok(());
        };
        p.turns.remove(&seq);
        p.media_specs.remove(&seq);
        p.spec.open.remove(&seq);
        p.spec.dfly2_lanes.remove(&seq);
        let had_table = p.adapter.block_table_for(seq).is_some();
        {
            let Paged {
                disk,
                states,
                adapter,
                ..
            } = p;
            if let Some(disk) = disk.as_mut() {
                disk.close(seq);
                if had_table && disk.owes_seq(seq) {
                    disk.drain_seq_now(seq, &mut PoolBlocks(adapter));
                }
                disk.drops(states.dropped());
            }
        }
        if let Some(cell) = p.owners.get_mut(seq) {
            cell.bump_block_table_gen();
        }
        if had_table {
            p.adapter.release_request_for(seq).map_err(bad)?;
        }
        self.waves.forget(seq);
        Ok(())
    }

    fn tick_state_disk(&mut self, tick: crate::models::qwen3_5::dflash2_state::disk::Tick) -> bool {
        let Some(p) = self.paged.as_mut() else {
            return false;
        };
        if defer_active_disk_top_up(p) {
            if matches!(
                tick,
                crate::models::qwen3_5::dflash2_state::disk::Tick::Full { .. }
            ) {
                p.tick_disk_active()
            } else {
                p.poll_disk_landings()
            }
        } else {
            p.top_up_disk()
        }
    }

    fn scheduler_prefill_slice_tokens(&self) -> u32 {
        u32::try_from(self.grid.chunk()).unwrap_or(u32::MAX)
    }

    /// Keep whole-prompt pinning on in paged mode so contended prefills cut
    /// strictly on `self.grid.ends(...)` canonical chunk boundaries, preserving
    /// exact prefix-cache chunk identity across cold and contended prefills.
    fn scheduler_whole_prompt_prefill(&self, _: u32, _: u32) -> bool {
        self.paged.is_some()
    }

    fn prefill_slice_already_synchronized(&self) -> bool {
        self.paged.is_some() && super::cuda_forward::cuda_fast_enabled()
    }

    /// The slice ends of the active owner's turn: the engine reads them
    /// right after `prime_prefix_state` ran on that owner.
    fn extra_prefill_breaks(&self, prompt_tokens: u32, cached_prefix: u32) -> Vec<u32> {
        let prompt = self.paged.as_ref().and_then(|p| {
            p.owners
                .active()
                .and_then(|seq| p.turns.get(&seq))
                .map(|t| t.prompt.as_slice())
        });
        slice_breaks(&self.grid, prompt, prompt_tokens, cached_prefix)
    }

    fn extra_prefill_breaks_for(
        &self,
        seq_id: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> Vec<u32> {
        let prompt = self
            .paged
            .as_ref()
            .and_then(|p| p.turns.get(&seq_id))
            .map(|t| t.prompt.as_slice());
        slice_breaks(&self.grid, prompt, prompt_tokens, cached_prefix)
    }

    fn prepare_scheduled_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        _owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        self.prepare_hy4_scheduled_prefix(seq_id, tokens, reuse_cache, cache_salt)
    }

    fn poll_scheduled_restore(
        &mut self,
        _seq_id: SeqId,
        restore: &mut Self::RestoreTicket,
        uploads: &mut RestoreUploadBudget,
        _prompt_tokens: &[u32],
        _owner_history: &[u32],
        _is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<Self::PrefixState>>> {
        self.poll_hy4_scheduled_restore(restore, uploads)
    }

    fn scheduled_restore_lands(restore: &Self::RestoreTicket) -> bool {
        restore.lands()
    }

    fn restore_reserved_blocks(restore: &Self::RestoreTicket) -> u32 {
        restore.reserved_blocks()
    }

    fn land_scheduled_restore(
        &mut self,
        seq_id: SeqId,
        restore: &mut Self::RestoreTicket,
        prompt_tokens: &[u32],
        _owner_history: &[u32],
        _is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<Self::PrefixState>>> {
        self.land_hy4_scheduled_restore(seq_id, restore, prompt_tokens)
    }

    /// A step's rows open the next verify wave.
    fn claim_step_rows(state: &mut HybridSchedulerState<Self>, plan: &StepPlan) -> StepClaims {
        if let Some(p) = state.inner.paged.as_mut() {
            p.spec.budget.close();
            let decode: Vec<(SeqId, usize)> = plan
                .rows
                .iter()
                .filter(|r| r.kind == StepKind::Decode)
                .map(|r| (r.seq_id, r.num_tokens as usize))
                .collect();
            let row_cap = p.row_cap;
            p.spec.budget.plan(&decode, row_cap);
        }
        StepClaims::granted(plan)
    }

    fn scheduler_books_on_demand(&self) -> bool {
        true
    }

    fn planned_turn_window(&self, _speculative: bool) -> Option<u32> {
        self.paged
            .as_ref()
            .and_then(|_| u32::try_from(self.store.ctx).ok())
    }

    fn max_position_embeddings(&self) -> i32 {
        i32::try_from(self.store.ctx).unwrap_or(i32::MAX)
    }

    fn memory_accounts(&self) -> Option<MemoryAccounts> {
        let p = self.paged.as_ref()?;
        Some(MemoryAccounts {
            kv: p.pool_bytes(),
            states: p.state_bytes(),
            embeddings: 0,
        })
    }

    fn memory_model(&self) -> u64 {
        self.paged.as_ref().map_or(0, |p| p.governor.model_id())
    }

    fn memory_governor(&self) -> Option<&'static Governor> {
        self.paged.as_ref().map(|p| p.governor.governor())
    }

    /// Owner cells and RAM states: a load's warm-up must leave none.
    fn retained_state_entries(&self) -> usize {
        self.paged
            .as_ref()
            .map_or(0, |p| p.owners.len() + p.states.ram_len())
    }

    fn scheduled_state_capacity(&self) -> Option<ScheduledStateCapacity> {
        let p = self.paged.as_ref()?;
        Some(ScheduledStateCapacity {
            budget: self.state_budget(),
            held: p.state_bytes(),
        })
    }

    /// RAM states toward the shortfall, in eviction order: owner cells
    /// outrank them.
    fn reclaim_for_scheduled_state(&mut self, shortfall: u64) -> bool {
        self.paged
            .as_mut()
            .is_some_and(|p| p.states.reclaim(shortfall) > 0)
    }

    fn scheduled_state_candidate_bytes(&self, seq: SeqId, tokens: u32, _: bool) -> u64 {
        let Some(p) = self.paged.as_ref() else {
            return 0;
        };
        let cfg = self.store.model.cfg();
        let held = p.owners.get(seq).map_or(0, OwnerCell::len) as u64;
        let floor = if p.owners.contains(seq) {
            0
        } else {
            lane_bytes(cfg, self.drafter.is_mtp(), self.store.ctx)
        };
        floor + self.draft_bytes(u64::from(tokens).saturating_sub(held))
    }

    fn scheduled_state_held_bytes(&self, seq: SeqId) -> u64 {
        self.paged.as_ref().map_or(0, |p| p.owners.held_bytes(seq))
    }

    fn has_scheduled_recurrent(&self, seq: SeqId) -> bool {
        self.paged.as_ref().is_some_and(|p| p.owners.contains(seq))
    }

    fn activate_scheduled_recurrent(&mut self, seq: SeqId) -> Result<()> {
        self.activate_row(seq)
    }

    fn activate_paged_seq(&mut self, seq: SeqId) -> Result<()> {
        self.activate_row(seq)?;
        let p = self.paged_mut()?;
        if p.adapter.block_table_for(seq).is_some() {
            p.adapter.activate_request(seq)
        } else {
            if let Some(cell) = p.owners.get_mut(seq) {
                cell.bump_block_table_gen();
            }
            p.adapter.begin_request(seq)
        }
        .map_err(bad)
    }

    fn park_active_scheduled_recurrent(&mut self) -> Result<()> {
        if let Some(p) = self.paged.as_mut() {
            p.owners.park();
        }
        Ok(())
    }

    fn preempt_scheduled_cache(&mut self, seq: SeqId, _: u64, _: PreemptionMode) -> Result<()> {
        let Inner { store, paged, .. } = self;
        let p = paged.as_mut().ok_or_else(no_pool)?;
        if let Some(t) = p.turns.remove(&seq) {
            store.model.clear_prefill_engram_for_prompt(&t.prompt);
        }
        p.lines.remove(&seq);
        p.media_specs.remove(&seq);
        p.spec.open.remove(&seq);
        p.spec.dfly2_lanes.remove(&seq);
        if let Some(disk) = p.disk.as_mut() {
            disk.close(seq);
        }
        if let Some(cell) = p.owners.get_mut(seq) {
            cell.bump_block_table_gen();
        }
        preempt(&mut p.adapter, seq)
    }

    fn release_scheduled_recurrent_for(&mut self, seq: SeqId) {
        let Inner { store, paged, .. } = self;
        let Some(p) = paged.as_mut() else {
            return;
        };
        if let Some(t) = p.turns.remove(&seq) {
            store.model.clear_prefill_engram_for_prompt(&t.prompt);
        }
        p.lines.remove(&seq);
        p.media_specs.remove(&seq);
        p.spec.open.remove(&seq);
        p.spec.dfly2_lanes.remove(&seq);
        if let Some(disk) = p.disk.as_mut() {
            disk.close(seq);
        }
        if p.owners.active() == Some(seq) {
            p.saved.clear();
        }
        p.owners.release(seq);
    }

    /// The wave, then the disk's pass (Flash Next `top_up_disk` after a
    /// batched step; non-blocking landing poll while active on live CUDA fast mode).
    fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        let out = self.decode_rows(rows);
        if let Some(p) = self.paged.as_mut() {
            if defer_active_disk_top_up(p) {
                p.poll_disk_landings();
            } else {
                p.top_up_disk();
            }
        }
        out
    }

    fn run_scheduled_prefill_slice(
        &mut self,
        seq: SeqId,
        source: &[u32],
        _: &Prefix,
        start: usize,
        end: usize,
        stream: Stream,
        _: bool,
    ) -> Result<Option<MxArray>> {
        self.activate_paged_seq(seq)?;
        let held = self.paged()?.owners.get(seq).map_or(0, OwnerCell::len);
        if held != start || end > source.len() || start >= end {
            return Err(bad(format!(
                "slice {start}..{end} of {} on a cell of {held}",
                source.len()
            )));
        }
        if end < source.len() && !self.store.model.has_prefill_engram(source, start) {
            let mut all_ends = self.grid.ends(start, source);
            if !all_ends.contains(&end) {
                all_ends.push(end);
                all_ends.sort_unstable();
                all_ends.dedup();
            }
            if all_ends.len() >= 2 {
                self.store
                    .model
                    .begin_prefill_engram(source, start, &all_ends);
            }
        }
        let _ctx = StreamContext::new(stream);
        let beside = self.paged()?.busy.others_open(seq);
        let capture_dfly2 = end == source.len()
            && self.drafter.is_dfly2()
            && self
                .paged
                .as_ref()
                .is_some_and(|p| p.spec.dfly2_lanes.contains_key(&seq));
        let t0 = Instant::now();
        let out = self.prefill_rows(seq, &source[start..end], end == source.len(), capture_dfly2);
        if out.is_err() || end == source.len() {
            self.store.model.clear_prefill_engram_for_prompt(source);
        }
        if beside {
            self.waves
                .stalled(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        out
    }

    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        if let Some(p) = self.paged.as_mut() {
            p.saved = history;
        }
    }

    fn install_owner_state(&mut self, seq: SeqId, state: &Vec<u32>) {
        let _ = self.activate_row(seq);
        self.replace_cached_token_history(state.clone());
    }

    fn owner_tokens(state: &Vec<u32>) -> &[u32] {
        state
    }

    fn capture_owner_state(&mut self, _: SeqId) -> Vec<u32> {
        self.paged
            .as_ref()
            .map_or_else(Vec::new, |p| p.saved.clone())
    }

    fn build_scheduled_prefix(
        &self,
        _: &Prefix,
        cached: usize,
        suffix: usize,
        _: Vec<u32>,
        _: bool,
    ) -> Prefix {
        Prefix { cached, suffix }
    }

    /// A whole turn on its owner's cell, landing in the owner tables as a
    /// scheduled one does (Flash Next). Authorizes LRU eviction of idle parked
    /// owners on KV/lane pressure while preserving evicted owners as
    /// history-only entries in `owner_sequences`/`owner_states` (matching
    /// `HybridSchedulerState::release_owner`; `execute_barrier` drops
    /// `owner_last_used` automatically once `block_table_for` and
    /// `turn_end_stamp` are gone).
    fn execute_chat_barrier(
        &mut self,
        command: crate::engine::cmd::ChatCmd,
        owners: SchedulerOwnerContext<'_, Vec<u32>>,
    ) {
        let prior_history = crate::engine::hybrid_scheduler::chat_cmd_config(&command)
            .and_then(|cfg| {
                let owner = cfg.cache_owner_id.as_deref().unwrap_or("");
                owners.owner_states.get(owner)
            })
            .cloned();
        let barrier = ChatBarrierGuard::enter(self);
        let inner = &mut *barrier.0;
        let sub_owners = SchedulerOwnerContext {
            owner_sequences: &mut *owners.owner_sequences,
            owner_states: &mut *owners.owner_states,
            next_seq_id: &mut *owners.next_seq_id,
        };
        crate::engine::hybrid_scheduler::execute_exclusive_owner_barrier(
            inner,
            command,
            sub_owners,
            |inner, seq| {
                inner.activate_exclusive_seq(seq)?;
                if let Some(history) = prior_history
                    && let Some(p) = inner.paged.as_mut()
                    && p.saved.is_empty()
                    && !history.is_empty()
                {
                    p.saved = history;
                }
                Ok(())
            },
            |inner| {
                inner
                    .paged
                    .as_ref()
                    .map(|p| p.saved.clone())
                    .unwrap_or_default()
            },
            |inner| {
                if let Some(p) = inner.paged.as_mut() {
                    if let Some(seq) = p.owners.active()
                        && p.owners.get(seq).is_some_and(OwnerCell::is_empty)
                    {
                        let _ = p.adapter.release_request_for(seq);
                        p.owners.release(seq);
                    } else {
                        p.owners.park();
                    }
                }
            },
        );
    }

    fn step_executor(&mut self) -> Self::StepExecutor<'_> {
        HybridStepExecutor::new(self)
    }
}

/// RAII guard that sets `Paged::in_chat_barrier = true` on entry and resets it
/// on drop (including panic unwinds).
struct ChatBarrierGuard<'a>(&'a mut Inner);

impl<'a> ChatBarrierGuard<'a> {
    fn enter(inner: &'a mut Inner) -> Self {
        if let Some(p) = inner.paged.as_mut() {
            p.in_chat_barrier = true;
        }
        Self(inner)
    }
}

impl Drop for ChatBarrierGuard<'_> {
    fn drop(&mut self) {
        if let Some(p) = self.0.paged.as_mut() {
            p.in_chat_barrier = false;
        }
    }
}

#[cfg(feature = "test-hooks")]
impl Inner {
    /// Run a multimodal whole turn inside the exact same exclusive barrier
    /// lifecycle as [`HybridSchedulerBackend::execute_chat_barrier`] (for unit
    /// tests using raw expanded/unexpanded `IMAGE_TOKEN` ids).
    #[doc(hidden)]
    pub fn run_media_barrier_for_test(
        &mut self,
        owner: &str,
        args: &mut crate::engine::backend::WholeTurnArgs<'_>,
        owners: SchedulerOwnerContext<'_, Vec<u32>>,
    ) -> Result<crate::engine::backend::TurnOutput> {
        use crate::engine::backend::ChatBackend;
        let prior_history = owners.owner_states.get(owner).cloned();
        let barrier = ChatBarrierGuard::enter(self);
        let inner = &mut *barrier.0;
        let seq = if let Some(&existing) = owners.owner_sequences.get(owner) {
            existing
        } else {
            let seq = *owners.next_seq_id;
            *owners.next_seq_id = owners.next_seq_id.saturating_add(1);
            owners.owner_sequences.insert(owner.to_owned(), seq);
            seq
        };
        match inner.activate_exclusive_seq(seq) {
            Err(err) => {
                owners.owner_sequences.remove(owner);
                owners.owner_states.remove(owner);
                Err(err)
            }
            Ok(()) => {
                if let Some(history) = prior_history
                    && let Some(p) = inner.paged.as_mut()
                    && p.saved.is_empty()
                    && !history.is_empty()
                {
                    p.saved = history;
                }
                let out = inner.run_multimodal_turn(args);
                let saved = inner
                    .paged
                    .as_ref()
                    .map(|p| p.saved.clone())
                    .unwrap_or_default();
                if saved.is_empty() {
                    if let Some(p) = inner.paged.as_mut() {
                        let _ = p.adapter.release_request_for(seq);
                    }
                    inner.release_scheduled_recurrent_for(seq);
                    owners.owner_sequences.remove(owner);
                    owners.owner_states.remove(owner);
                } else {
                    owners.owner_states.insert(owner.to_owned(), saved);
                    if let Some(p) = inner.paged.as_mut() {
                        if let Some(active) = p.owners.active()
                            && p.owners.get(active).is_some_and(OwnerCell::is_empty)
                        {
                            let _ = p.adapter.release_request_for(active);
                            p.owners.release(active);
                        } else {
                            p.owners.park();
                        }
                    }
                }
                out
            }
        }
    }
}

/// Loads in paged mode get their pool.
/// The paged mode with `serial` off and a wave row cap that holds a padded
/// call, else the flat mode; `disk` serves the mode's stored states.
/// The mode's pool or the flat states over `disk`; a paged load hands its
/// disk back for [`serve`] once its warm-up ran.
pub(crate) fn attach(inner: &mut Inner, serial: bool, disk: Option<Disk>) -> Result<Option<Disk>> {
    if paged_mode(serial, inner.store.row_cap) {
        inner.paged = Some(Paged::open_with_lookahead(
            &inner.store,
            inner.drafter.max_lookahead(),
        )?);
        return Ok(disk);
    }
    if let Some(disk) = disk {
        let tokenizer = crate::engine::backend::ChatBackend::tokenizer(inner).ok();
        inner.flat = Some(FlatTier::new_with_tokenizer(
            disk,
            inner.store.model.cfg().indexer.kpool,
            tokenizer.as_deref(),
        ));
    }
    Ok(None)
}

/// The paged load after its warm-up: the counters start over, the pool's
/// blocks and RAM states go over `held`, a persistent tier's states taken
/// back.
pub(crate) fn serve(inner: &mut Inner, held: Option<Disk>) {
    inner.waves = stats::WaveLog::default();
    inner.served_from = Counters::now(&inner.store.bank, &inner.store.table);
    let tokenizer = crate::engine::backend::ChatBackend::tokenizer(inner).ok();
    if let Some(p) = inner.paged.as_mut() {
        p.published = 0;
        p.restored = 0;
        if let Err(e) = spend_cold_skip(&mut p.adapter) {
            tracing::warn!("hy_v4_flash: {}", e.reason);
        }
        if let Some(disk) = held
            && let Err(e) = p.attach_disk_with_tokenizer(disk, tokenizer.as_deref())
        {
            tracing::warn!("hy_v4_flash: stored states stay in memory: {}", e.reason);
        }
    }
    inner.publish(None);
}

/// The warm-up's command reset armed the adapter to skip its next cold
/// restore, which would drop the first stored state read back from disk:
/// one empty lookup with no request live takes that skip.
fn spend_cold_skip(adapter: &mut PagedKVCacheAdapter) -> Result<()> {
    if !adapter.live_seq_ids().is_empty() {
        return Ok(());
    }
    adapter.begin_request(0).map_err(bad)?;
    let looked = adapter.find_cached_prefix_per_block(&[], &[], 0, true);
    adapter.release_request_for(0).map_err(bad)?;
    looked.map(|_| ()).map_err(bad)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SamplingBatchKey {
    temperature_bits: u32,
    top_k: i32,
    top_p_bits: u32,
    min_p_bits: u32,
}

impl SamplingBatchKey {
    fn canonical_f32_bits(v: f64) -> u32 {
        let f = v as f32;
        if f == 0.0 {
            0.0f32.to_bits()
        } else {
            f.to_bits()
        }
    }

    fn of(cfg: crate::sampling::SamplingConfig) -> Self {
        Self {
            temperature_bits: Self::canonical_f32_bits(cfg.temperature.unwrap_or(1.0)),
            top_k: cfg.top_k.unwrap_or(0),
            top_p_bits: Self::canonical_f32_bits(cfg.top_p.unwrap_or(1.0)),
            min_p_bits: Self::canonical_f32_bits(cfg.min_p.unwrap_or(0.0)),
        }
    }
}

/// Samples one NativeMtp draft step across `B` lanes (`logits: [B, V]`):
/// - All-greedy steps run one batched `argmax(-1)`.
/// - Stochastic lanes sharing identical `(temperature, top_k, top_p, min_p)`
///   run one batched 2D `[G, V]` `sampling_distribution` call (with zero
///   gather/copy when all `B` lanes share the same config), then draw each
///   lane's `[1]` Int32 token via `sample_dense_distribution_array` using that
///   lane's own `Rng` so both token IDs and `q(x)` draft distributions match
///   single-lane sampling identically for rejection-sampling exactness.
fn sample_mtp_step_batch(
    logits: &MxArray,
    lane_specs: &[(bool, crate::sampling::SamplingConfig)],
    rngs: &mut [&mut dyn Rng],
) -> Result<(Vec<MxArray>, Vec<Option<MxArray>>)> {
    let b = lane_specs.len();
    if rngs.len() != b {
        return Err(bad(format!(
            "sample_mtp_step_batch got {} rngs for {b} lanes",
            rngs.len()
        )));
    }
    if b == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let vocab = logits.shape_at(1)?;
    let all_greedy = lane_specs.iter().all(|&(greedy, _)| greedy);
    if all_greedy {
        let argmax_all = logits.argmax(-1, None)?.astype(DType::Int32)?;
        let mut ids = Vec::with_capacity(b);
        for j in 0..b {
            let id_1d = if b == 1 {
                argmax_all.reshape(&[1])?
            } else {
                let lo = j as i64;
                argmax_all.slice(&[lo], &[lo + 1])?
            };
            ids.push(id_1d);
        }
        return Ok((ids, vec![None; b]));
    }

    // Fast path: all B >= 2 lanes are stochastic with identical sampling config
    // (common multi-lane case). Avoids gather/concat and runs one 2D [B, V]
    // sampling_distribution pass.
    if b >= 2 && !lane_specs[0].0 {
        let key0 = SamplingBatchKey::of(lane_specs[0].1);
        if lane_specs
            .iter()
            .skip(1)
            .all(|&(greedy, cfg)| !greedy && SamplingBatchKey::of(cfg) == key0)
        {
            let dists_2d = crate::sampling::sampling_distribution(logits, Some(lane_specs[0].1))?
                .astype(DType::Float32)?;
            let seeds: Vec<u64> = rngs.iter_mut().map(|rng| rng.random::<u64>()).collect();
            let keys = crate::sampling::explicit_keys_batch(&seeds)?;
            let ids_batch =
                crate::sampling::sample_dense_distribution_batch_array(&dists_2d, &keys)?;
            let mut ids = Vec::with_capacity(b);
            let mut dists = Vec::with_capacity(b);
            for j in 0..b {
                let lo = j as i64;
                let dist = dists_2d
                    .slice(&[lo, 0], &[lo + 1, vocab])?
                    .reshape(&[vocab])?;
                let id_1d = ids_batch.slice(&[lo], &[lo + 1])?;
                ids.push(id_1d);
                dists.push(Some(dist));
            }
            return Ok((ids, dists));
        }
    }

    // General heterogeneous path: group greedy lanes and matching stochastic
    // configs so any group with G >= 2 still executes one batched kernel.
    let mut greedy_pos: Vec<usize> = Vec::new();
    let mut groups: Vec<(
        SamplingBatchKey,
        crate::sampling::SamplingConfig,
        Vec<usize>,
    )> = Vec::new();
    for (j, &(greedy, cfg)) in lane_specs.iter().enumerate() {
        if greedy {
            greedy_pos.push(j);
        } else {
            let key = SamplingBatchKey::of(cfg);
            if let Some(g) = groups.iter_mut().find(|(k, _, _)| *k == key) {
                g.2.push(j);
            } else {
                groups.push((key, cfg, vec![j]));
            }
        }
    }

    let mut ids_opt: Vec<Option<MxArray>> = vec![None; b];
    let mut dists_out: Vec<Option<MxArray>> = vec![None; b];

    if greedy_pos.len() >= 2 {
        let pos_i32: Vec<i32> = greedy_pos.iter().map(|&j| j as i32).collect();
        let idx = MxArray::from_int32(&pos_i32, &[pos_i32.len() as i64])?;
        let g_logits = logits.take(&idx, 0)?;
        let argmax_g = g_logits.argmax(-1, None)?.astype(DType::Int32)?;
        for (k, &j) in greedy_pos.iter().enumerate() {
            let lo = k as i64;
            ids_opt[j] = Some(argmax_g.slice(&[lo], &[lo + 1])?);
        }
    } else if let Some(&j) = greedy_pos.first() {
        let row_logits = if b == 1 {
            logits.reshape(&[-1])?
        } else {
            let lo = j as i64;
            logits.slice(&[lo, 0], &[lo + 1, vocab])?.reshape(&[-1])?
        };
        ids_opt[j] = Some(
            row_logits
                .argmax(-1, None)?
                .astype(DType::Int32)?
                .reshape(&[1])?,
        );
    }

    for (_, cfg, positions) in groups {
        if positions.len() >= 2 {
            let pos_i32: Vec<i32> = positions.iter().map(|&j| j as i32).collect();
            let idx = MxArray::from_int32(&pos_i32, &[pos_i32.len() as i64])?;
            let group_logits = logits.take(&idx, 0)?;
            let dists_2d = crate::sampling::sampling_distribution(&group_logits, Some(cfg))?
                .astype(DType::Float32)?;
            let seeds: Vec<u64> = positions.iter().map(|&j| rngs[j].random::<u64>()).collect();
            let keys = crate::sampling::explicit_keys_batch(&seeds)?;
            let ids_batch =
                crate::sampling::sample_dense_distribution_batch_array(&dists_2d, &keys)?;
            for (k, &j) in positions.iter().enumerate() {
                let lo = k as i64;
                let dist = dists_2d
                    .slice(&[lo, 0], &[lo + 1, vocab])?
                    .reshape(&[vocab])?;
                let id_1d = ids_batch.slice(&[lo], &[lo + 1])?;
                ids_opt[j] = Some(id_1d);
                dists_out[j] = Some(dist);
            }
        } else {
            let j = positions[0];
            let row_logits = if b == 1 {
                logits.reshape(&[-1])?
            } else {
                let lo = j as i64;
                logits.slice(&[lo, 0], &[lo + 1, vocab])?.reshape(&[-1])?
            };
            let dist = crate::sampling::sampling_distribution(&row_logits, Some(cfg))?
                .astype(DType::Float32)?;
            let id_1d = crate::sampling::sample_dense_distribution_array(&dist, &mut *rngs[j])?
                .reshape(&[1])?;
            ids_opt[j] = Some(id_1d);
            dists_out[j] = Some(dist);
        }
    }

    let mut ids_out = Vec::with_capacity(b);
    for slot in ids_opt {
        ids_out.push(slot.ok_or_else(|| bad("sample_mtp_step_batch missing lane id"))?);
    }
    Ok((ids_out, dists_out))
}

/// Off-pool state budget for `lanes` lanes and optional paged pool ceiling
/// `max_blocks`.
///
/// Matches the base single-context budget (`lanes * lane_bytes + ladder +
/// mtp_row * ctx`) whenever `max_blocks` is `None` or at/below `base_blocks`.
/// When dynamic headroom expands `max_blocks` above `base_blocks`, scales the
/// MTP draft allowance smoothly with `pool_tokens` (from `1 * ctx` at
/// `base_blocks` up to `2 * pool_tokens - ctx`, always bounded by
/// `2 * max_blocks * BLOCK` so it stays strictly within the per-block MTP
/// allowance reserved by [`super::store::paged_pool_max_blocks`]).
pub(crate) fn state_budget_for(
    cfg: &super::config::HyV4FlashConfig,
    mtp: bool,
    ctx: usize,
    lanes: usize,
    max_blocks: Option<usize>,
) -> u64 {
    let lanes = lanes.max(1);
    let block = BLOCK as usize;
    let base_blocks = ctx.div_ceil(block).saturating_add(lanes).saturating_add(1);
    let mtp_row = kv_per_token(cfg, mtp).saturating_sub(kv_per_token(cfg, false));
    let mtp_tokens = match max_blocks {
        Some(mb) if mb > base_blocks => {
            let pool_tokens = mb
                .saturating_sub(lanes.saturating_add(1))
                .saturating_mul(block)
                .max(ctx);
            pool_tokens.saturating_add(pool_tokens.saturating_sub(ctx))
        }
        _ => ctx,
    };
    (lanes as u64)
        .saturating_mul(lane_bytes(cfg, mtp, ctx))
        .saturating_add(ladder_bytes_for(lanes))
        .saturating_add(mtp_row.saturating_mul(mtp_tokens as u64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    fn make_test_logits(rows: usize, vocab: usize) -> MxArray {
        let mut data = Vec::with_capacity(rows * vocab);
        for r in 0..rows {
            for v in 0..vocab {
                let x = ((r as f32 + 1.0) * 0.37 + (v as f32) * 0.13).sin() * 3.5
                    + ((r * 31 + v * 17) % 19) as f32 * 0.11;
                data.push(x);
            }
        }
        MxArray::from_float32(&data, &[rows as i64, vocab as i64]).unwrap()
    }

    fn verify_batch_vs_per_lane(
        logits: &MxArray,
        specs: &[(bool, crate::sampling::SamplingConfig)],
        seeds: &[u64],
    ) {
        let b = specs.len();
        let vocab = logits.shape_at(1).unwrap();

        let mut batch_rngs: Vec<StdRng> = seeds.iter().map(|&s| StdRng::seed_from_u64(s)).collect();
        let mut batch_rng_refs: Vec<&mut dyn Rng> =
            batch_rngs.iter_mut().map(|r| r as &mut dyn Rng).collect();
        let (batch_ids, batch_dists) =
            sample_mtp_step_batch(logits, specs, &mut batch_rng_refs).unwrap();

        let mut single_ids = Vec::with_capacity(b);
        let mut single_dists = Vec::with_capacity(b);
        for (j, &(greedy, cfg)) in specs.iter().enumerate() {
            let mut rng = StdRng::seed_from_u64(seeds[j]);
            let row = logits
                .slice(&[j as i64, 0], &[j as i64 + 1, vocab])
                .unwrap()
                .reshape(&[-1])
                .unwrap();
            if greedy {
                single_ids.push(
                    row.argmax(-1, None)
                        .unwrap()
                        .astype(DType::Int32)
                        .unwrap()
                        .reshape(&[1])
                        .unwrap(),
                );
                single_dists.push(None);
            } else {
                let dist = crate::sampling::sampling_distribution(&row, Some(cfg))
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap();
                let id = crate::sampling::sample_dense_distribution_array(&dist, &mut rng)
                    .unwrap()
                    .reshape(&[1])
                    .unwrap();
                single_ids.push(id);
                single_dists.push(Some(dist));
            }
        }

        // Verify packed single-readback matches per-lane item_at_int32(0).
        let packed = if batch_ids.len() == 1 {
            batch_ids[0].clone()
        } else {
            MxArray::concatenate_many(batch_ids.iter().collect(), Some(0)).unwrap()
        };
        let mut targets: Vec<&MxArray> = vec![&packed];
        targets.extend(single_ids.iter());
        for d in batch_dists.iter().flatten() {
            targets.push(d);
        }
        for d in single_dists.iter().flatten() {
            targets.push(d);
        }
        MxArray::eval_arrays_with_context(&targets, "test sample_mtp_step_batch").unwrap();

        let packed_host = packed.to_int32().unwrap();
        assert_eq!(packed_host.len(), b);
        for j in 0..b {
            let want_id = single_ids[j].item_at_int32(0).unwrap();
            assert_eq!(
                packed_host[j], want_id,
                "lane {j} sampled token ID diverged between batched and per-lane paths"
            );
            match (&batch_dists[j], &single_dists[j]) {
                (Some(bd), Some(sd)) => {
                    let bv = bd.to_float32().unwrap();
                    let sv = sd.to_float32().unwrap();
                    assert_eq!(bv.len(), sv.len());
                    for (k, (&a, &c)) in bv.iter().zip(sv.iter()).enumerate() {
                        assert!(
                            (a - c).abs() <= 1e-6,
                            "lane {j} q({k}) diverged: batched={a} vs per-lane={c}"
                        );
                    }
                    // Verify exact probability q(x) at the drawn token ID.
                    let tok = packed_host[j] as usize;
                    assert!((bv[tok] - sv[tok]).abs() <= 1e-6);
                    assert!(bv[tok] > 0.0, "drawn token must have positive probability");
                }
                (None, None) => {}
                _ => panic!("lane {j} dist presence mismatch"),
            }
        }
    }

    #[test]
    fn sample_mtp_step_batch_matches_per_lane_sampling() {
        let logits = make_test_logits(4, 256);
        let seeds = [101u64, 202, 303, 404];

        // 1. All-same unfiltered stochastic (common c=4 live_e2e case: temp=0.9, top_p=1.0).
        let cfg_t09 = crate::sampling::SamplingConfig {
            temperature: Some(0.9),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        verify_batch_vs_per_lane(&logits, &[(false, cfg_t09); 4], &seeds);

        // 2. All-same filtered stochastic (temp=0.8, top_k=32, top_p=0.9, min_p=0.05).
        let cfg_filtered = crate::sampling::SamplingConfig {
            temperature: Some(0.8),
            top_k: Some(32),
            top_p: Some(0.9),
            min_p: Some(0.05),
        };
        verify_batch_vs_per_lane(&logits, &[(false, cfg_filtered); 4], &seeds);

        // 3. Mixed batch: greedy + 2 matching stochastic + 1 unique stochastic.
        let cfg_t07 = crate::sampling::SamplingConfig {
            temperature: Some(0.7),
            top_k: Some(0),
            top_p: Some(0.95),
            min_p: Some(0.0),
        };
        verify_batch_vs_per_lane(
            &logits,
            &[
                (true, crate::sampling::SamplingConfig::default()),
                (false, cfg_t09),
                (false, cfg_t07),
                (false, cfg_t09),
            ],
            &seeds,
        );

        // 4. All-greedy batch.
        verify_batch_vs_per_lane(
            &logits,
            &[(true, crate::sampling::SamplingConfig::default()); 4],
            &seeds,
        );
    }

    #[test]
    fn state_budget_scales_with_dynamic_pool_blocks_and_matches_base_floor() {
        use super::super::config::{
            Attn, HcConfig, HyV4FlashConfig, IndexerConfig, LayerConfig, MlaConfig, MoeConfig,
        };
        use super::super::store::{POOL_HEADROOM_CUSHION_BYTES, paged_pool_max_blocks};
        use crate::models::engram_hash::EngramConfig;

        let cfg = HyV4FlashConfig {
            n_layers: 42,
            layers: (0..43)
                .map(|il| {
                    let is_mtp = il == 42;
                    let is_idx = is_mtp || il >= 30;
                    LayerConfig {
                        attn: if is_idx { Attn::Indexed } else { Attn::Sliding },
                        n_heads: 32,
                        rope_theta: if is_idx { 1e7 } else { 1e4 },
                        swiglu_limit: 7.0,
                        dense_ffn: il == 0,
                        engram: None,
                        mtp: is_mtp,
                    }
                })
                .collect(),
            vocab_size: 128_000,
            context_length: 262_144,
            dim: 3072,
            dense_ff: 8192,
            n_dense_lead: 1,
            norm_eps: 1e-6,
            window: 512,
            rope_theta: 1e7,
            rope_theta_swa: 1e4,
            rope_sections: [12, 10, 10],
            mla: MlaConfig {
                q_lora_rank: 1536,
                kv_lora_rank: 512,
                qk_nope_dim: 128,
                rope_dim: 64,
                head_dim_qk: 192,
                head_dim_v: 128,
                scale: 1.0,
            },
            moe: MoeConfig {
                n_experts: 64,
                n_used: 4,
                n_shared: 1,
                ff: 1024,
                latent: 512,
                route_scale: 1.0,
                norm_topk: true,
            },
            hc: HcConfig {
                count: 4,
                eps: 1e-6,
                magnitude: 1.0,
            },
            indexer: IndexerConfig {
                n_heads: 8,
                head_dim: 128,
                top_k: 2048,
                kpool: 4,
                select_tail: true,
            },
            engram: EngramConfig {
                layers: Vec::new(),
                max_ngram: 2,
                n_heads: 1,
                head_dim: 64,
                multipliers: Vec::new(),
                head_offsets: Vec::new(),
                head_vocab_sizes: Vec::new(),
                pad_token_id: 0,
                token_map: Vec::new(),
                compressed_vocab_size: 0,
                vocab_size: None,
            },
        };

        let ctx = 262_144usize;
        let lanes = 4usize;
        let block = BLOCK as usize;
        let base_blocks = ctx.div_ceil(block) + lanes + 1;
        let page_bytes = 466_944u64;
        let mtp_row = kv_per_token(&cfg, true).saturating_sub(kv_per_token(&cfg, false));
        let fixed_state = (lanes as u64) * lane_bytes(&cfg, true, ctx) + ladder_bytes_for(lanes);

        // None and <= base_blocks preserve the exact historical single-context formula.
        let base_budget = fixed_state + mtp_row * ctx as u64;
        assert_eq!(state_budget_for(&cfg, true, ctx, lanes, None), base_budget);
        assert_eq!(
            state_budget_for(&cfg, true, ctx, lanes, Some(base_blocks)),
            base_budget
        );

        // Expanded pool on 128 GiB Spark (hard_budget = 108 GiB, fixed_model = 91 GiB):
        // state_budget scales smoothly above 1.2 GiB (fitting 4x100K OwnerCell + Turn::held)
        // while pool + state_budget + fixed_model + 4 GiB cushion stays <= hard_budget!
        let gib = 1u64 << 30;
        let hard_budget = 108 * gib;
        let fixed_model = 91 * gib;
        let max_blocks = paged_pool_max_blocks(
            ctx,
            lanes,
            page_bytes,
            mtp_row,
            true,
            hard_budget,
            fixed_model + fixed_state,
        );
        assert!(max_blocks > 16_384);
        let expanded_budget = state_budget_for(&cfg, true, ctx, lanes, Some(max_blocks));
        assert!(
            expanded_budget > (15 * gib) / 10,
            "expanded state_budget ({expanded_budget} B) must comfortably exceed 1.5 GiB for 4x100K"
        );
        let total_with_cushion = fixed_model
            + (max_blocks as u64) * page_bytes
            + expanded_budget
            + POOL_HEADROOM_CUSHION_BYTES;
        assert!(
            total_with_cushion <= hard_budget,
            "total_with_cushion ({total_with_cushion}) must stay <= hard_budget ({hard_budget})"
        );
    }

    #[test]
    fn state_ram_budget_base_reserves_cursor_segments_across_states_eviction() {
        use super::super::indexer::{IndexerGeometry, PagedIndexerState};
        use super::super::prefix_state::{DraftState, PrefixState};

        let make_seg = |rows: i64| -> Arc<Segment> {
            Arc::new(Segment {
                kv: MxArray::zeros(&[rows, 64], Some(DType::Float16)).unwrap(),
                pooled: MxArray::zeros(&[rows / 4, 32], Some(DType::Float16)).unwrap(),
            })
        };
        let ix_geom = IndexerGeometry {
            n_heads: 2,
            head_dim: 32,
            rope_dim: 16,
            kpool: 4,
            n_top: 8,
            select_tail: true,
            eps: 1e-6,
            weight_scale: 1.0,
            rope_theta: 1e4,
        };
        let make_state = |row: usize, seg: Arc<Segment>| -> PrefixState {
            PrefixState {
                row,
                layers: Vec::new(),
                draft: Some(DraftState {
                    segments: vec![seg],
                    open: None,
                    tail: PagedIndexerState::new(0, &ix_geom).tail().clone(),
                    seed: MxArray::zeros(&[1, 32], Some(DType::Float32)).unwrap(),
                }),
                rope_delta: 0,
                media_digests: Vec::new(),
                media_prompt_len: 0,
            }
        };

        let seg_a = make_seg(32); // 32*64*2 + 8*32*2 = 4096 + 512 = 4608 B
        let seg_b = make_seg(64); // 64*64*2 + 16*32*2 = 8192 + 1024 = 9216 B
        let seg_a_bytes = seg_a.nbytes() as u64;
        let state_a = make_state(BLOCK_ROWS, Arc::clone(&seg_a));
        let state_b = make_state(BLOCK_ROWS, Arc::clone(&seg_b));
        let state_b_bytes = {
            use super::super::prefix_state::Stored;
            state_b.bytes()
        };

        let mut states = States::with_cap(4);
        let tokens_a = vec![1u32; BLOCK_ROWS];
        let keys_a = vec![vec![11u64]];
        let key_a = Key {
            tokens: &tokens_a,
            keys: &keys_a,
            salt: 1,
        };
        assert!(
            states
                .publish_within(key_a, state_a, Kind::Turn, None)
                .unwrap()
                .is_some()
        );

        // Deferred disk writeback cursor still retains `seg_a`.
        let cursor_segs = vec![Arc::clone(&seg_a)];
        let turns: HashMap<SeqId, TurnPlan> = HashMap::new();

        // Case 1: Tight budget fits `state_b` ALONE, but NOT `seg_a` (cursor) + `state_b`.
        // Previously, `state_ram_budget_base` seeded `seen` from `states`, counted
        // `cursor_extra = 0`, let `publish_within` evict `state_a` and admit `state_b`,
        // causing `state_bytes()` = `state_b + seg_a` to EXCEED `tight_budget`!
        let tight_budget = state_b_bytes + seg_a_bytes / 2;
        let cap_tight = state_ram_budget_base_with(tight_budget, 0, &turns, &cursor_segs);
        assert_eq!(cap_tight, tight_budget.saturating_sub(seg_a_bytes));

        let tokens_b = vec![2u32; BLOCK_ROWS];
        let keys_b = vec![vec![22u64]];
        let key_b = Key {
            tokens: &tokens_b,
            keys: &keys_b,
            salt: 2,
        };
        let admitted = states
            .publish_within(key_b, state_b, Kind::Turn, Some(cap_tight))
            .unwrap();
        assert!(
            admitted.is_none(),
            "publish_within must reject state_b when evicting state_a cannot free cursor-retained seg_a"
        );
        let live_after_reject = state_bytes_with(0, &states, &turns, &cursor_segs, 0);
        assert!(
            live_after_reject <= tight_budget,
            "live state_bytes ({live_after_reject}) must stay <= tight_budget ({tight_budget})"
        );

        // Case 2: Budget fits cursor-retained `seg_a` + `state_b` once `state_a` is evicted.
        let state_b2 = make_state(BLOCK_ROWS, Arc::clone(&seg_b));
        let fit_budget = seg_a_bytes + state_b_bytes;
        let cap_fit = state_ram_budget_base_with(fit_budget, 0, &turns, &cursor_segs);
        assert_eq!(cap_fit, state_b_bytes);
        let admitted2 = states
            .publish_within(key_b, state_b2, Kind::Turn, Some(cap_fit))
            .unwrap();
        assert!(
            admitted2.is_some(),
            "publish_within should evict state_a and admit state_b when cursor + state_b fits"
        );
        let live_after_admit = state_bytes_with(0, &states, &turns, &cursor_segs, 0);
        assert!(
            live_after_admit <= fit_budget,
            "live state_bytes ({live_after_admit}) must stay <= fit_budget ({fit_budget})"
        );
        assert_eq!(live_after_admit, seg_a_bytes + state_b_bytes);
    }
}
