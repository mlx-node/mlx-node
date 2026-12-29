//! Shared governor-driven SSD state-disk engine (`StateDiskEngine<C>`) and
//! model-neutral state-store disk primitives (`Tick`, `HeldTier`, `adopt_states`,
//! `WriteBehind`, `label_of`, `lineage_keys`, `ReadWait`, `ChainCursor`).
//!
//! Shared by Pattern A families (`qwen3_5/dflash2_state` and `inkling2/state_disk`)
//! and used by `engine/hybrid_scheduler.rs` without depending on any model family.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::any::Any;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use mlx_paged_attn::{
    ColdCacheFingerprint, ColdCacheKey, ColdGroup, ColdKeyHold, ColdStateLabel, ColdStateLayout,
    ColdStateObject, ColdStateRelabel, EnqueueRefused, FileIdentity, Landed, MakeRoom,
    RemoveIdentityOutcome, TrackedChainGuard, state_object_bytes,
};

use crate::disk_tier::DiskTier;
use crate::disk_tier::store::{
    DiskCopy, Entry, EntryId, HybridStateStore, Lineage, PART_PAGE_ROWS, StateBytes, StateClass,
};
use crate::transformer::paged_kv_cache_adapter::{
    ColdContextBacking, ColdTierContext, PagedKVCacheAdapter,
};

mod types {
    use std::collections::{HashMap, VecDeque};
    use std::sync::atomic::AtomicU32;
    use std::sync::mpsc::{Receiver, Sender};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use mlx_paged_attn::{
        BlockAllocator, ColdCacheKey, ColdGroup, ColdStateLabel, FileIdentity, Landed, LayerKVPool,
        StateRelabelLanded,
    };

    use super::{
        ChainCursor, HandedOffChain, PendingRelabel, PendingReplacement, PendingWrite, Point,
        chain_keys,
    };
    use crate::disk_tier::DiskTier;
    use crate::disk_tier::store::{Entry, EntryId, StateBytes};

    /// Cloned handles to a paged adapter's KV pool and block allocator so
    /// [`StateDiskEngine`] can capture blocks without holding a borrow of the
    /// enclosing model or adapter.
    pub struct KvPoolHandle {
        pub pool: Arc<LayerKVPool>,
        pub allocator: Arc<Mutex<BlockAllocator>>,
    }

    /// What [`StateDiskEngine::stage`] did with a write.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Staged {
        Started,
        /// The staging buffer or writer queue is busy: nothing changed.
        Busy,
        /// No write: the tier is closed or the state does not encode.
        Refused,
    }

    /// What one `chain_step` did.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct ChainStep {
        pub enqueued: usize,
        /// The chain is on the tier whole: its mark went.
        pub landed_all: bool,
        /// The point failed: its state's disk copy went.
        pub failed: bool,
    }

    /// Extended counters returned by [`StateDiskEngine::chain_step`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct EngineChainStep {
        pub step: ChainStep,
        pub invalidations: u64,
        pub offload_failures: u64,
        /// Transient stat/I/O verification error prevented settling the chain,
        /// while keeping the committed disk copy intact with `chain_owed = true`.
        pub deferred_unverified: bool,
        /// Entry ID whose chain failed (`lost || failed`) during this step, even when
        /// `self.chain` was `None` before the call.
        pub failed_id: Option<EntryId>,
    }

    /// Counters and flags returned by [`StateDiskEngine::poll_offload`].
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct PollOutcome {
        pub landed: bool,
        pub state_landed_ok: u64,
        pub offload_failures: u64,
        pub resync: bool,
        /// Entry ID whose in-flight state blob write failed during this poll.
        pub state_failed_id: Option<EntryId>,
        /// First entry ID whose in-flight KV chain block failed during this poll.
        pub chain_failed_id: Option<EntryId>,
        /// All distinct entry IDs whose in-flight KV chain block failed during this poll
        /// (including handed-off copy-ahead chains).
        pub chain_failed_ids: Vec<EntryId>,
    }

    /// Combined outcome returned by [`StateDiskEngine::tick`].
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct EngineTickOutcome {
        pub progressed: bool,
        pub resync: bool,
        pub chain_enqueued: usize,
        pub state_landed_ok: u64,
        pub invalidations: u64,
        pub offload_failures: u64,
        /// Entry ID whose in-flight state blob write failed during this tick.
        pub state_failed_id: Option<EntryId>,
        /// All distinct entry IDs whose KV chain failed during this tick.
        pub chain_failed_ids: Vec<EntryId>,
    }

    /// What `persist` did with a point (Splash `PersistStatus`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PersistStatus {
        /// The state and its whole chain are on the tier.
        Durable,
        /// Copies are in flight.
        Started,
        /// The tier serves another write first.
        Busy,
        /// The point is no longer its conversation's newest.
        Unneeded,
        /// The tier cannot keep it.
        Refused,
    }

    /// Extended counters returned by [`StateDiskEngine::persist`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PersistStep {
        pub status: PersistStatus,
        pub staged: bool,
        pub resync: bool,
        pub chain_enqueued: usize,
        pub invalidations: u64,
        pub offload_failures: u64,
    }

    /// Per-model state encoding, key derivation, and adoption metadata for
    /// [`StateDiskEngine`].
    pub trait StateDiskCodec {
        type State: StateBytes;
        type EncodeCtx<'a>;

        /// Whether [`StateDiskEngine::chain_step`] breaks immediately when the
        /// block writer has no room or once `deadline` elapses after enqueuing a
        /// block. Models that allow a reclaim chain to wait for block room up to
        /// `deadline` (e.g. Qwen3.5) leave this `false`; Inkling2 also leaves this
        /// `false` and bounds per-tick work via [`Self::MAX_CHAIN_CAPTURES_PER_TICK`].
        const STOP_CHAIN_AT_DEADLINE: bool = false;

        /// Optional cap on how many KV blocks `chain_step` may capture and enqueue
        /// in a single tick once `deadline` has already elapsed (`Instant::now() >= deadline`).
        /// Keeps `Tick::Full` bounded when `STOP_CHAIN_AT_DEADLINE == false` while
        /// allowing `flush()` (future deadline) to drain without throttling.
        const MAX_CHAIN_CAPTURES_PER_TICK: Option<usize> = None;

        /// Key of `entry`'s state object on `tier`. Defaults to the last whole-block
        /// key in `ColdGroup::DFlash2State`.
        fn state_key(&self, tier: &DiskTier, entry: &Entry<Self::State>) -> Option<ColdCacheKey> {
            chain_keys(ColdGroup::DFlash2State, tier.state_fingerprint, entry)
                .last()
                .copied()
        }

        /// Encodes `state` into the fixed-size staging buffer `into` and returns
        /// the state's `window_begin` on success, or `None` on failure.
        fn encode_into(
            &self,
            ctx: Self::EncodeCtx<'_>,
            spans: &[u64],
            entry: &Entry<Self::State>,
            state: &Self::State,
            into: &mut [u8],
        ) -> Option<u32>;

        /// `(cached_bytes, window_begin)` for an adopted state object's label, or
        /// `None` to skip it.
        fn adopt_copy(&self, spans: &[u64], label: &ColdStateLabel) -> Option<(u64, u32)>;
    }

    /// Shared governor-driven SSD state-disk engine: single reusable host staging
    /// buffer, in-flight state write tracking, KV chain persistence cursor,
    /// read-before-write waiter guard, and landing channel.
    pub struct StateDiskEngine<C: StateDiskCodec> {
        pub tier: Arc<DiskTier>,
        pub spans: Vec<u64>,
        pub geometry: String,
        pub block_bytes: u64,
        pub(crate) codec: C,
        /// `None` while the write in flight holds it.
        pub staging: Option<Vec<u8>>,
        pub landed_tx: Sender<Landed>,
        pub landed_rx: Receiver<Landed>,
        /// Dedicated channel for off-thread `ColdCacheManager::enqueue_state_relabel`
        /// completions (kept separate from `landed_tx` so relabels do not borrow
        /// `self.staging`).
        pub(super) relabel_tx: Sender<StateRelabelLanded>,
        pub(super) relabel_rx: Receiver<StateRelabelLanded>,
        /// The state write in flight (Splash `StateCache::pending_`).
        pub(crate) pending: Option<PendingWrite>,
        /// Replacement hold/flag for an in-flight in-place SSD overwrite of an
        /// already-committed durable SSD anchor (kept beside `pending` so external
        /// callers constructing [`PendingWrite`] remain untouched).
        pub(super) pending_replacement: Option<PendingReplacement>,
        /// In-flight off-thread checkpoint->ordinary SSD label relabel.
        pub(super) pending_relabel: Option<PendingRelabel>,
        /// Entries promoted from `Checkpoint` to `Ordinary` whose SSD file still
        /// needs an off-thread `checkpoint: false` relabel once its initial write
        /// lands and the 1-slot state lane is free.
        pub(super) relabel_wanted: VecDeque<EntryId>,
        /// Bounded retry state `(failed_attempts, retry_after)` for entries whose
        /// relabel failed recoverably (e.g. transient source I/O or insufficient
        /// space/quota) while keeping the committed SSD fallback copy intact.
        pub(super) relabel_retries: HashMap<EntryId, (u8, Instant)>,
        /// Backoff deadlines for entries whose SSD live-verification hit a
        /// transient filesystem/stat error (`!outcome.unverified.is_empty()`), so
        /// unrelated healthy anchors are not stalled and idle wakeups retry once
        /// the backoff expires.
        pub(super) verify_backoff: HashMap<EntryId, Instant>,
        /// Deferred identity-checked cleanups `(failed_attempts, retry_after)` for
        /// discarded relabels whose committed file could not be unlinked
        /// immediately due to a transient OS error (e.g. `PermissionDenied`/`EBUSY`).
        pub(super) pending_discard_cleanups: HashMap<(ColdCacheKey, FileIdentity), (u8, Instant)>,
        /// True if any deferred discarded-relabel cleanup exhausted
        /// [`super::MAX_RELABEL_RETRIES`] or queue capacity without confirming removal, so
        /// `close_cache` never falsely reports a clean close.
        pub(super) discard_cleanup_exhausted: bool,
        /// Backoff applied between recoverable relabel and transient verification
        /// retries.
        pub(super) relabel_retry_backoff: Duration,
        /// Optional entry ID whose store entry stays indexed on state-write failure even when its RAM
        /// copy was dropped (used for in-place SSD upgrades with a durable fallback copy to restore).
        pub(crate) preserve_entry_on_state_failure: Option<EntryId>,
        /// The chain the tier copies under a disk state (Splash
        /// `Cache::persisting_`).
        pub chain: Option<ChainCursor>,
        /// Healthy copy-ahead KV block writes handed off in
        /// `persist_with_chain_cap` so they stay cancellable on
        /// discard/erase/strip/reclaim/drop and attributable on write failure.
        pub(super) handed_off_chains: Vec<HandedOffChain>,
        /// Monotonic non-zero ID generator for [`ChainCursor::chain_id`],
        /// echoed in [`Landed::Block::tag`] so stale completions from
        /// aborted/replaced cursors are ignored regardless of channel order.
        pub(super) next_chain_id: u64,
        /// Parked restores whose state read waits for the staging buffer.
        pub read_waiters: Arc<AtomicU32>,
        /// The state writes that landed, in landing order.
        #[cfg(any(test, feature = "test-hooks"))]
        pub landed_states: Vec<ColdCacheKey>,
    }

    /// Splash `WriteBehindSnapshot`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct WriteBehindSnapshot {
        pub waiting: u32,
        pub durable: u64,
        pub unneeded: u64,
        pub refused: u64,
    }

    /// Why the last step stopped before the points due (Splash
    /// `WriteBehind::Stop`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum Stop {
        #[default]
        None,
        ClaimWaiting,
        Covered,
        /// The first point due and not in use waits for a landing.
        Stalled,
    }

    #[derive(Default)]
    pub struct WriteBehind {
        pub(super) waiting: VecDeque<Point>,
        pub(super) stopped: Stop,
        /// Copies are made, as last asked.
        pub(super) copying: bool,
        /// The demand the last step was asked with.
        pub(super) demand_bytes: u64,
        pub(super) counters: WriteBehindSnapshot,
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use types::{
    ChainStep, EngineChainStep, EngineTickOutcome, KvPoolHandle, PersistStatus, PersistStep,
    PollOutcome, Staged, StateDiskCodec, StateDiskEngine, Stop, WriteBehind, WriteBehindSnapshot,
};
#[cfg(not(feature = "test-hooks"))]
pub(crate) use types::{
    EngineChainStep, EngineTickOutcome, KvPoolHandle, PersistStatus, PersistStep, PollOutcome,
    Staged, StateDiskCodec, StateDiskEngine, Stop, WriteBehind, WriteBehindSnapshot,
};

impl KvPoolHandle {
    pub fn from_adapter(adapter: &PagedKVCacheAdapter) -> Self {
        Self {
            pool: Arc::clone(adapter.layer_kv_pool()),
            allocator: Arc::clone(adapter.allocator()),
        }
    }
}

/// What a tick of the state tier does (Splash `Engine::tick`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tick {
    /// Landings only: no page read, no MLX eval (every allocation, every
    /// point a prefill reached).
    Poll,
    /// Landings, then the owed chain until `deadline` (a claim's wait).
    Wait { deadline: Instant },
    /// Landings, then what the writer's queue takes of the owed chain now
    /// (between commands), whose running lanes' next commands add
    /// `command_pages` KV pages beyond what they hold.
    Full { command_pages: u64 },
}

/// Opaque model-owned state tier with the states it holds, set aside while a
/// load's warm-up runs.
pub struct HeldTier(Box<dyn Any>);

impl HeldTier {
    pub(crate) fn new<T: 'static>(value: T) -> Self {
        Self(Box::new(value))
    }

    pub(crate) fn downcast<T: 'static>(self) -> Option<T> {
        self.0.downcast::<T>().ok().map(|boxed| *boxed)
    }
}

mod pending_write_vis {
    use super::*;

    /// The state write in flight (Splash `StateCache::pending_`).
    pub struct PendingWrite {
        pub id: EntryId,
        pub key: ColdCacheKey,
        /// Eviction hold pinning this entry's KV chain (plus optional part-page
        /// fragment) and state key across the in-flight state blob write.
        pub _hold: Option<ColdKeyHold>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use pending_write_vis::PendingWrite;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use pending_write_vis::PendingWrite;

/// Replacement metadata for an in-flight in-place SSD overwrite of an
/// already-committed durable SSD anchor.
///
/// Owns the [`ColdKeyHold`] pinning both `key` and its complete Global KV chain
/// against competing `MakeRoom::Evict` writes so clearing the in-memory store
/// (e.g. `ResetCaches` / `clear_ram_and_checkpoints()`) neither drops the
/// eviction hold nor causes [`StateDiskEngine::poll_offload`] to remove the
/// freshly committed SSD anchor upon landing.
struct PendingReplacement {
    id: EntryId,
    key: ColdCacheKey,
    _fallback_hold: ColdKeyHold,
}

/// Maximum recoverable relabel retry attempts for a promoted checkpoint before
/// giving up on relabeling (while keeping the committed SSD fallback intact).
#[cfg(not(feature = "test-hooks"))]
const MAX_RELABEL_RETRIES: u8 = 3;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MAX_RELABEL_RETRIES: u8 = 3;

/// Maximum deferred identity-checked cleanups queued for discarded relabels
/// whose committed file hit a transient unlink/stat error.
const MAX_PENDING_DISCARD_CLEANUPS: usize = 64;

/// Backoff delay after a recoverable relabel failure before retrying on a
/// subsequent normal tick.
const RELABEL_RETRY_BACKOFF: Duration = Duration::from_secs(1);

/// In-flight off-thread checkpoint-to-ordinary SSD label relabel.
///
/// Owns the [`ColdKeyHold`] pinning both `key` and its KV objects against
/// competing `MakeRoom::Evict` writes while the relabel is queued or running on
/// the writer thread.
struct PendingRelabel {
    id: EntryId,
    key: ColdCacheKey,
    _hold: Option<ColdKeyHold>,
    /// Set by `discard_state` / `erase` / `strip_disk_copies` so `poll_offload`
    /// removes `landing.key` if the writer committed right before the discard.
    discarded: bool,
}

mod cursor_vis {
    use super::*;

    /// A disk state's chain on its way to the tier (Splash
    /// `Cache::PersistCursor`): taken once, walked from the first block whose
    /// copy has not landed.
    pub struct ChainCursor {
        pub id: EntryId,
        /// Monotonic non-zero identifier for this cursor instance, echoed in
        /// [`Landed::Block::tag`] so stale completions from aborted/replaced
        /// cursors are discarded even if `await_landing` reorders events.
        pub chain_id: u64,
        /// The chain's KV objects, in block order.
        pub keys: Vec<ColdCacheKey>,
        /// Every block below it is on the tier.
        pub landed: usize,
        pub in_flight: HashSet<ColdCacheKey>,
        pub room: MakeRoom,
        /// Shared cancellation, tag, and eviction-hold coordinator passed to
        /// every tracked KV block enqueued by this cursor. Dropping a cursor
        /// with blocks still in flight immediately cancels the guard and
        /// releases its [`ColdKeyHold`] whenever no writer admission is active
        /// so higher-priority state writes are never blocked by cancelled
        /// queued blocks.
        pub guard: Arc<TrackedChainGuard>,
    }

    impl Drop for ChainCursor {
        fn drop(&mut self) {
            if !self.in_flight.is_empty() {
                self.guard.cancel();
            } else {
                self.guard.release_hold();
            }
        }
    }
}

/// Queued KV block writes handed off from a healthy copy-ahead [`ChainCursor`]
/// in `persist_with_chain_cap`.
///
/// The eviction hold is released at handoff time, while `guard` stays owned
/// here so `discard_state`, `erase`, `strip_disk_copies`, reclaim preemption,
/// or `StateDiskEngine` drop immediately cancels any still-queued blocks, and
/// `poll_offload` attributes block failures back to `id`.
struct HandedOffChain {
    id: EntryId,
    chain_id: u64,
    in_flight: HashSet<ColdCacheKey>,
    guard: Arc<TrackedChainGuard>,
}

impl Drop for HandedOffChain {
    fn drop(&mut self) {
        if !self.in_flight.is_empty() {
            self.guard.cancel();
        } else {
            self.guard.release_hold();
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use cursor_vis::ChainCursor;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cursor_vis::ChainCursor;

mod reclaim_vis {
    use super::*;

    /// A parked restore whose state read waits for the staging buffer; while
    /// one lives, new state writes yield to reads (reads before writes, Splash
    /// `SlotFile`).
    pub struct ReadWait(pub(super) Arc<AtomicU32>);

    impl Drop for ReadWait {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// What a reclaim of one state did (Splash `StateEviction`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Reclaimed {
        /// Its RAM copy left through a write that is now in flight.
        Written,
        /// Its RAM copy left; its disk copy stays.
        RamDropped,
        /// The state left with no copy.
        Erased,
        /// It frees nothing until a write in flight lands.
        Pending,
        /// No RAM copy to take.
        Nothing,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use reclaim_vis::{ReadWait, Reclaimed};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use reclaim_vis::{ReadWait, Reclaimed};

/// Result of [`StateDiskEngine::reclaim`], including whether state marks must
/// be resynced and whether a state offload was started or failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReclaimStep {
    pub(crate) outcome: Reclaimed,
    pub(crate) resync: bool,
    pub(crate) staged: bool,
    pub(crate) encode_or_enqueue_failed: bool,
}

/// Result of read-only backing-file verification for a landed disk entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EntryLiveCheck {
    /// State blob, optional part-page fragment, and full KV chain are all
    /// indexed and live on disk (and LRU-touched).
    Live,
    /// Confirmed missing or unlanded backing file or index entry.
    Missing,
    /// Transient filesystem/stat error prevented verifying all files; the
    /// entry was scheduled into `verify_backoff` with its disk copy intact.
    Unverified,
}

impl PollOutcome {
    fn record_chain_failed(&mut self, id: EntryId) {
        if self.chain_failed_id.is_none() {
            self.chain_failed_id = Some(id);
        }
        if !self.chain_failed_ids.contains(&id) {
            self.chain_failed_ids.push(id);
        }
    }
}

impl EngineTickOutcome {
    fn record_chain_failed(&mut self, id: Option<EntryId>) {
        let Some(id) = id else {
            return;
        };
        if !self.chain_failed_ids.contains(&id) {
            self.chain_failed_ids.push(id);
        }
    }
}

/// `entry`'s lineage borrowed as a [`Lineage`].
pub(crate) fn lineage_of<S>(entry: &Entry<S>) -> Lineage<'_> {
    Lineage {
        tokens: entry.tokens(),
        extra_keys: entry.extra_keys(),
        salt: entry.salt(),
    }
}

/// Chain keys of `lineage`'s whole `block_size`-token blocks in `group`.
pub fn lineage_keys(
    group: ColdGroup,
    fingerprint: ColdCacheFingerprint,
    lineage: Lineage<'_>,
    block_size: u32,
) -> Vec<ColdCacheKey> {
    let mut parent = None;
    lineage
        .tokens
        .chunks_exact(block_size.max(1) as usize)
        .enumerate()
        .map(|(index, tokens)| {
            let extra_keys = lineage.extra_keys.get(index).map_or(&[][..], Vec::as_slice);
            let key = ColdCacheKey::chain(
                group,
                fingerprint,
                parent,
                tokens,
                extra_keys,
                lineage.salt,
                index,
            );
            parent = Some(key);
            key
        })
        .collect()
}

/// The keys of `lineage` at `block` pages: one per whole page, and one for
/// the part page past the last whole one, chained on it. A key hashes its
/// token count, so the part page's key is never a whole page's.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn part_page_keys(
    group: ColdGroup,
    fingerprint: ColdCacheFingerprint,
    lineage: Lineage<'_>,
    block: u32,
) -> (Vec<ColdCacheKey>, Option<ColdCacheKey>) {
    part_page_keys_inner(group, fingerprint, lineage, block)
}

/// The keys of `lineage` at `block` pages: one per whole page, and one for
/// the part page past the last whole one, chained on it. A key hashes its
/// token count, so the part page's key is never a whole page's.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn part_page_keys(
    group: ColdGroup,
    fingerprint: ColdCacheFingerprint,
    lineage: Lineage<'_>,
    block: u32,
) -> (Vec<ColdCacheKey>, Option<ColdCacheKey>) {
    part_page_keys_inner(group, fingerprint, lineage, block)
}

fn part_page_keys_inner(
    group: ColdGroup,
    fingerprint: ColdCacheFingerprint,
    lineage: Lineage<'_>,
    block: u32,
) -> (Vec<ColdCacheKey>, Option<ColdCacheKey>) {
    let whole = lineage_keys(group, fingerprint, lineage, block);
    let index = whole.len();
    let part = lineage
        .tokens
        .get(index * block.max(1) as usize..)
        .filter(|tokens| !tokens.is_empty())
        .map(|tokens| {
            ColdCacheKey::chain(
                group,
                fingerprint,
                whole.last().copied(),
                tokens,
                lineage.extra_keys.get(index).map_or(&[][..], Vec::as_slice),
                lineage.salt,
                index,
            )
        });
    (whole, part)
}

/// `entry`'s chain keys in `group`: one per whole block, with that block's
/// extra keys, the salt on block 0 (the adapter's cold walk keys a block
/// alike).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn chain_keys<S>(
    group: ColdGroup,
    fingerprint: ColdCacheFingerprint,
    entry: &Entry<S>,
) -> Vec<ColdCacheKey> {
    lineage_keys(group, fingerprint, lineage_of(entry), entry.block_size())
}

/// `entry`'s chain keys in `group`: one per whole block, with that block's
/// extra keys, the salt on block 0 (the adapter's cold walk keys a block
/// alike).
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn chain_keys<S>(
    group: ColdGroup,
    fingerprint: ColdCacheFingerprint,
    entry: &Entry<S>,
) -> Vec<ColdCacheKey> {
    lineage_keys(group, fingerprint, lineage_of(entry), entry.block_size())
}

/// All KV-group cold object keys backing `entry`: its whole-block chain plus
/// its part-page fragment key, if `entry` ends on a part page.
pub(crate) fn kv_object_keys<S>(tier: &DiskTier, entry: &Entry<S>) -> Vec<ColdCacheKey> {
    let (mut keys, fragment) = part_page_keys(
        ColdGroup::Kv,
        tier.kv_fingerprint,
        lineage_of(entry),
        entry.block_size(),
    );
    if let Some(fragment) = fragment {
        keys.push(fragment);
    }
    keys
}

/// All cold object keys belonging to `entry`'s anchor on SSD: its whole-block
/// KV chain, optional part-page fragment, and `state_key`.
pub(crate) fn anchor_hold_keys<S>(
    tier: &DiskTier,
    entry: &Entry<S>,
    state_key: ColdCacheKey,
) -> Vec<ColdCacheKey> {
    let mut keys = kv_object_keys(tier, entry);
    keys.push(state_key);
    keys
}

/// All `(ColdCacheKey, ColdGroup)` pairs backing `entry`'s anchor on SSD
/// (state blob, optional part-page fragment, and whole-block KV chain) plus
/// the optional part-page fragment key for caller classification.
fn anchor_check_keys<S>(
    tier: &DiskTier,
    entry: &Entry<S>,
    state_key: ColdCacheKey,
) -> (Vec<(ColdCacheKey, ColdGroup)>, Option<ColdCacheKey>) {
    let (whole, fragment) = part_page_keys(
        ColdGroup::Kv,
        tier.kv_fingerprint,
        lineage_of(entry),
        entry.block_size(),
    );
    let mut checks = Vec::with_capacity(whole.len() + 1 + usize::from(fragment.is_some()));
    checks.push((state_key, ColdGroup::DFlash2State));
    if let Some(frag) = fragment {
        checks.push((frag, ColdGroup::Kv));
    }
    for key in whole {
        checks.push((key, ColdGroup::Kv));
    }
    (checks, fragment)
}

pub(crate) fn missing_keys(tier: &DiskTier, keys: &[ColdCacheKey]) -> usize {
    keys.iter()
        .filter(|key| !tier.manager.contains_in(key, ColdGroup::Kv))
        .count()
}

pub(crate) fn missing_blocks<S>(tier: &DiskTier, entry: &Entry<S>) -> usize {
    missing_keys(tier, &chain_keys(ColdGroup::Kv, tier.kv_fingerprint, entry))
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn label_of<S>(entry: &Entry<S>) -> ColdStateLabel {
    label_of_inner(entry)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn label_of<S>(entry: &Entry<S>) -> ColdStateLabel {
    label_of_inner(entry)
}

fn label_of_inner<S>(entry: &Entry<S>) -> ColdStateLabel {
    ColdStateLabel {
        tokens: entry.tokens().to_vec(),
        extra_keys: entry.extra_keys().to_vec(),
        salt: entry.salt(),
        last_used: entry.last_used(),
        checkpoint: entry.checkpoint(),
    }
}

/// Splash `StateCache::discardDisk` with its slot: `id`'s disk copy leaves
/// the tier, and a state with no RAM copy goes with it.
pub(crate) fn drop_disk_copy<S: StateBytes>(
    store: &mut HybridStateStore<S>,
    tier: &DiskTier,
    id: EntryId,
) {
    if let Some(copy) = store.get(id).and_then(|entry| entry.disk().copied())
        && copy.landed
    {
        tier.manager.remove(&copy.key);
    }
    store.set_disk(id, None);
    if store.get(id).is_some_and(|entry| entry.ram().is_none()) {
        store.remove(id);
    }
}

/// Splash `Cache::newestPoint`: an ordinary state its conversation still
/// resumes from.
pub(crate) fn newest_point<S: StateBytes>(store: &HybridStateStore<S>, id: EntryId) -> bool {
    store.get(id).is_some_and(|entry| !entry.checkpoint()) && !store.superseded(id)
}

/// The adoption loop over any store: each state object of `spans` and
/// `geometry` whose own key and whole KV chain are on `tier` comes back as a
/// disk-only state. `copy` gives its `cached_bytes` and its copy's
/// `window_begin`, or `None` to leave it.
pub(crate) fn adopt_states<S: StateBytes>(
    store: &mut HybridStateStore<S>,
    tier: &DiskTier,
    spans: &[u64],
    geometry: &str,
    copy: impl FnMut(&ColdStateLabel) -> Option<(u64, u32)>,
) -> u64 {
    adopt_states_on(store, tier, spans, geometry, false, copy)
}

/// [`adopt_states`]; with `part_pages` a state the move of a 16-token store
/// left on a part page comes back too: its rows are whole blocks and
/// [`PART_PAGE_ROWS`] more, its key is chained once more over those rows,
/// and the fragment that holds them is on the tier with its whole chain.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn adopt_states_on<S: StateBytes>(
    store: &mut HybridStateStore<S>,
    tier: &DiskTier,
    spans: &[u64],
    geometry: &str,
    part_pages: bool,
    copy: impl FnMut(&ColdStateLabel) -> Option<(u64, u32)>,
) -> u64 {
    adopt_states_on_impl(store, tier, spans, geometry, part_pages, copy)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn adopt_states_on<S: StateBytes>(
    store: &mut HybridStateStore<S>,
    tier: &DiskTier,
    spans: &[u64],
    geometry: &str,
    part_pages: bool,
    copy: impl FnMut(&ColdStateLabel) -> Option<(u64, u32)>,
) -> u64 {
    adopt_states_on_impl(store, tier, spans, geometry, part_pages, copy)
}

fn adopt_states_on_impl<S: StateBytes>(
    store: &mut HybridStateStore<S>,
    tier: &DiskTier,
    spans: &[u64],
    geometry: &str,
    part_pages: bool,
    mut copy: impl FnMut(&ColdStateLabel) -> Option<(u64, u32)>,
) -> u64 {
    let block_size = store.block_size();
    let manager = &tier.manager;
    // A lower limit than the earlier process had takes the oldest copies
    // first, so only chains that survive come back.
    manager.fit_quota();
    let mut newest = 0;
    let mut adopted = 0;
    for key in manager.keys_in(ColdGroup::DFlash2State) {
        let Some((layout, label)) = manager.state_label(key, tier.state_fingerprint) else {
            continue;
        };
        let depth = label.tokens.len();
        let lineage = Lineage {
            tokens: &label.tokens,
            extra_keys: &label.extra_keys,
            salt: label.salt,
        };
        let (own, own_part) = part_page_keys(
            ColdGroup::DFlash2State,
            tier.state_fingerprint,
            lineage,
            block_size,
        );
        let (chain, fragment) =
            part_page_keys(ColdGroup::Kv, tier.kv_fingerprint, lineage, block_size);
        let on_part_page = own_part.is_some();
        let own_key = if on_part_page {
            own_part
                .filter(|_| part_pages && own.len() * block_size as usize + PART_PAGE_ROWS == depth)
        } else {
            own.last()
                .copied()
                .filter(|_| own.len() * block_size as usize == depth)
        };
        if layout.spans != spans
            || layout.geometry != geometry
            || own_key != Some(key)
            || missing_keys(tier, &chain) > 0
            || fragment.is_some_and(|fragment| !manager.contains_in(&fragment, ColdGroup::Kv))
        {
            continue;
        }
        if u32::try_from(depth).is_err() {
            continue;
        }
        let Some((cached_bytes, window_begin)) = copy(&label) else {
            continue;
        };
        let copy = DiskCopy {
            key,
            bytes: state_object_bytes(&layout, &label),
            landed: true,
            window_begin,
            chain_owed: false,
        };
        let class = if label.checkpoint {
            StateClass::Checkpoint
        } else {
            StateClass::Ordinary
        };
        let taken = if on_part_page {
            store.adopt_disk_on_part_page(lineage, cached_bytes, class, copy, label.last_used)
        } else {
            store.adopt_disk(lineage, cached_bytes, class, copy, label.last_used)
        };
        if taken.is_ok() {
            newest = newest.max(label.last_used);
            adopted += 1;
        }
    }
    store.continue_after(newest);
    adopted
}

/// Seed `tokenizer`'s [`crate::tokenizer::turn_history::TurnTokenHistory`] with
/// adopted non-checkpoint entries from `store`, ordered by `last_used`
/// ascending so the newest entries win in the bounded LRU.
pub(crate) fn seed_adopted_history<S: StateBytes>(
    store: &HybridStateStore<S>,
    tokenizer: &crate::tokenizer::Qwen3Tokenizer,
    is_inkling2: bool,
) {
    let cap = if is_inkling2 {
        crate::tokenizer::turn_history::MAX_INKLING2_ENTRIES
    } else {
        crate::tokenizer::turn_history::MAX_SEEDED_JINJA_ENTRIES
    };
    let mut entries: Vec<(u64, EntryId)> = store
        .entries()
        .filter(|entry| !entry.checkpoint() && !entry.tokens().is_empty())
        .map(|entry| (entry.last_used(), entry.id()))
        .collect();
    entries.sort_unstable_by_key(|&(last_used, id)| (last_used, id));
    let start = entries.len().saturating_sub(cap);
    for &(_, id) in &entries[start..] {
        if let Some(entry) = store.get(id) {
            tokenizer.seed_adopted_turn_tokens(entry.salt(), entry.tokens(), is_inkling2);
        }
    }
}

/// The instant `deadline_ms` names on the Unix-epoch millisecond clock
/// (`Date.now()`); now once it has passed.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn instant_at(deadline_ms: f64) -> Instant {
    instant_at_impl(deadline_ms)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn instant_at(deadline_ms: f64) -> Instant {
    instant_at_impl(deadline_ms)
}

fn instant_at_impl(deadline_ms: f64) -> Instant {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
        * 1000.0;
    let left = (deadline_ms - now_ms).max(0.0);
    Instant::now() + Duration::try_from_secs_f64(left / 1000.0).unwrap_or(Duration::ZERO)
}

/// The adapter's view of a state tier: keeps no per-turn KV on disk, so only
/// a state object backs a cold prefix.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn state_context(tier: &DiskTier) -> ColdTierContext {
    state_context_impl(tier)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn state_context(tier: &DiskTier) -> ColdTierContext {
    state_context_impl(tier)
}

fn state_context_impl(tier: &DiskTier) -> ColdTierContext {
    ColdTierContext {
        manager: Arc::clone(&tier.manager),
        fingerprint: tier.kv_fingerprint,
        backing: ColdContextBacking::StateOnly,
    }
}

/// Splash `Engine::copyDemandBytes`: none unless a claim reached a state
/// that frees memory only once its copy lands within the copy demand's
/// window; then twice the pages the running lanes' next commands add, so
/// the next command finds them copied too.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn copy_demand_bytes(
    governor: &crate::engine::governor::governor::Governor,
    now: f64,
    command_pages: u64,
    page_bytes: u64,
) -> u64 {
    copy_demand_bytes_impl(governor, now, command_pages, page_bytes)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn copy_demand_bytes(
    governor: &crate::engine::governor::governor::Governor,
    now: f64,
    command_pages: u64,
    page_bytes: u64,
) -> u64 {
    copy_demand_bytes_impl(governor, now, command_pages, page_bytes)
}

fn copy_demand_bytes_impl(
    governor: &crate::engine::governor::governor::Governor,
    now: f64,
    command_pages: u64,
    page_bytes: u64,
) -> u64 {
    if !governor.ledger(|ledger| ledger.copy_demand(now)) {
        return 0;
    }
    command_pages.saturating_mul(2).saturating_mul(page_bytes)
}

impl<C: StateDiskCodec> StateDiskEngine<C> {
    pub fn new(
        tier: Arc<DiskTier>,
        spans: Vec<u64>,
        geometry: String,
        block_bytes: u64,
        codec: C,
    ) -> Option<Self> {
        let bytes = usize::try_from(spans.iter().sum::<u64>()).ok()?;
        let (landed_tx, landed_rx) = std::sync::mpsc::channel();
        let (relabel_tx, relabel_rx) = std::sync::mpsc::channel();
        Some(Self {
            tier,
            spans,
            geometry,
            block_bytes,
            codec,
            staging: Some(vec![0; bytes]),
            landed_tx,
            landed_rx,
            relabel_tx,
            relabel_rx,
            pending: None,
            pending_replacement: None,
            pending_relabel: None,
            relabel_wanted: VecDeque::new(),
            relabel_retries: HashMap::new(),
            verify_backoff: HashMap::new(),
            pending_discard_cleanups: HashMap::new(),
            discard_cleanup_exhausted: false,
            relabel_retry_backoff: RELABEL_RETRY_BACKOFF,
            preserve_entry_on_state_failure: None,
            chain: None,
            handed_off_chains: Vec::new(),
            next_chain_id: 1,
            read_waiters: Arc::new(AtomicU32::new(0)),
            #[cfg(any(test, feature = "test-hooks"))]
            landed_states: Vec::new(),
        })
    }

    /// The writer wakes `model`'s thread after each tracked landing, so an
    /// idle model moves its owed chain with no request (Splash
    /// `Engine::tick` → `pollTransfers` → `signalResourceProgress`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn wake_model_on_landing(&self, model: u64) {
        self.wake_model_on_landing_inner(model);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn wake_model_on_landing(&self, model: u64) {
        self.wake_model_on_landing_inner(model);
    }

    fn wake_model_on_landing_inner(&self, model: u64) {
        if model == 0 {
            return;
        }
        self.tier.manager.set_landing_wake(Some(Arc::new(move || {
            crate::engine::governor::monitor::wake(model);
        })));
    }

    /// The tier takes writes while open.
    pub fn writable(&self) -> bool {
        self.tier.is_open()
    }

    /// A state write or off-thread relabel is in flight on the 1-slot state
    /// lane (Splash `StateCache::writing`).
    pub fn writing(&self) -> bool {
        self.pending.is_some() || self.pending_relabel.is_some()
    }

    /// Whether `id`'s queued relabel is due now (either never failed or past
    /// its recoverable-failure backoff).
    fn relabel_is_due(&self, id: EntryId, now: Instant) -> bool {
        self.relabel_retries
            .get(&id)
            .is_none_or(|&(_, retry_after)| now >= retry_after)
    }

    /// Whether `id` still has a queued or in-flight checkpoint->ordinary SSD
    /// label relabel (excluding explicitly discarded relabels).
    pub fn has_pending_relabel(&self, id: EntryId) -> bool {
        self.pending_relabel
            .as_ref()
            .is_some_and(|relabel| !relabel.discarded && relabel.id == id)
            || self.relabel_wanted.contains(&id)
    }

    /// Whether `id` has an in-flight or immediately-due relabel that `persist`
    /// should wait on.
    fn has_active_relabel(&self, id: EntryId) -> bool {
        let now = Instant::now();
        self.pending_relabel
            .as_ref()
            .is_some_and(|relabel| !relabel.discarded && relabel.id == id)
            || (self.relabel_wanted.contains(&id) && self.relabel_is_due(id, now))
    }

    /// Whether `id` previously hit a recoverable relabel failure and is either
    /// waiting on retry backoff or has exhausted its bounded retries (keeping
    /// its committed SSD fallback copy intact).
    fn has_deferred_or_exhausted_relabel(&self, id: EntryId) -> bool {
        let now = Instant::now();
        self.relabel_retries
            .get(&id)
            .is_some_and(|&(attempts, retry_after)| {
                attempts > MAX_RELABEL_RETRIES
                    || (self.relabel_wanted.contains(&id) && now < retry_after)
            })
    }

    /// Whether any checkpoint->ordinary SSD label relabel is currently in
    /// flight or immediately due (so `close_cache` / `flush` stops waiting once
    /// only backed-off or exhausted retries remain).
    pub fn has_pending_relabels(&self) -> bool {
        let now = Instant::now();
        self.pending_relabel.is_some()
            || self
                .relabel_wanted
                .iter()
                .any(|&id| self.relabel_is_due(id, now))
    }

    /// Earliest backoff retry deadline among queued checkpoint->ordinary SSD
    /// relabels still in `relabel_wanted` that have not exhausted
    /// [`MAX_RELABEL_RETRIES`].
    pub fn next_relabel_retry_at(&self) -> Option<Instant> {
        if !self.tier.persistent || !self.writable() {
            return None;
        }
        self.relabel_wanted
            .iter()
            .filter_map(|id| self.relabel_retries.get(id))
            .filter(|&&(attempts, _)| attempts <= MAX_RELABEL_RETRIES)
            .map(|&(_, retry_after)| retry_after)
            .min()
    }

    /// Whether `id` is currently waiting out a transient SSD verification
    /// backoff.
    fn verify_backed_off(&self, id: EntryId, now: Instant) -> bool {
        self.verify_backoff
            .get(&id)
            .is_some_and(|&retry_after| retry_after > now)
    }

    /// Whether `id` has an active or due transient SSD verification backoff
    /// recorded in `verify_backoff`.
    pub fn has_verify_backoff(&self, id: EntryId) -> bool {
        self.verify_backoff.contains_key(&id)
    }

    /// Verifies that a landed disk entry's state blob, optional part-page
    /// fragment, and whole-block KV chain are indexed and backed by live files
    /// on disk, refreshing LRU recency on success.
    ///
    /// On a transient stat/I/O error (without a confirmed fatal miss),
    /// schedules `id` into `verify_backoff` and returns
    /// [`EntryLiveCheck::Unverified`] without dropping the disk copy.
    pub(crate) fn verify_landed_entry_live(
        &mut self,
        store: &HybridStateStore<C::State>,
        id: EntryId,
    ) -> EntryLiveCheck {
        let Some((checks, fragment, state_key)) = store.get(id).and_then(|entry| {
            let copy = entry.disk().filter(|copy| copy.landed)?;
            let (checks, fragment) = anchor_check_keys(&self.tier, entry, copy.key);
            Some((checks, fragment, copy.key))
        }) else {
            self.verify_backoff.remove(&id);
            return EntryLiveCheck::Missing;
        };
        let outcome = self.tier.manager.verify_live_and_touch(&checks);
        if outcome.is_live() {
            self.verify_backoff.remove(&id);
            EntryLiveCheck::Live
        } else {
            let state_or_fragment_missing = outcome.missing.contains(&state_key)
                || fragment.is_some_and(|frag| outcome.missing.contains(&frag));
            let fatal_missing =
                state_or_fragment_missing || (!self.tier.is_open() && !outcome.missing.is_empty());
            if !outcome.unverified.is_empty() && !fatal_missing {
                self.verify_backoff
                    .insert(id, Instant::now() + self.relabel_retry_backoff);
                EntryLiveCheck::Unverified
            } else {
                self.verify_backoff.remove(&id);
                EntryLiveCheck::Missing
            }
        }
    }

    /// Earliest backoff retry deadline among entries whose SSD
    /// live-verification hit a transient stat/I/O error and still owe chain
    /// verification. Remains scheduled while the tier is unclosed even if
    /// `tracked_failed` stopped new writes, because settling an already-landed
    /// anchor whose KV chain is on disk is read-only (`verify_live_and_touch`).
    pub fn next_verify_retry_at(&self, store: &HybridStateStore<C::State>) -> Option<Instant> {
        if self.tier.is_closed() {
            return None;
        }
        self.verify_backoff
            .iter()
            .filter(|&(&id, _)| {
                store
                    .get(id)
                    .is_some_and(|entry| entry.disk().is_some_and(|copy| copy.chain_owed))
            })
            .map(|(_, &retry_after)| retry_after)
            .min()
    }

    /// Whether any deferred identity-checked cleanup for a discarded relabel is
    /// still waiting on backoff retry.
    pub fn has_pending_discard_cleanups(&self) -> bool {
        !self.pending_discard_cleanups.is_empty()
    }

    /// Whether any deferred identity-checked cleanup for a discarded relabel
    /// was abandoned (exhausted retries, queue capacity, or close deadline)
    /// without confirming removal.
    pub(crate) fn has_exhausted_discard_cleanups(&self) -> bool {
        self.discard_cleanup_exhausted
    }

    /// Marks any still-pending deferred discard cleanups as abandoned (e.g.
    /// when `close_cache` hits its deadline before closing the tier) so
    /// repeated `close_cache` / `flush_to_disk` calls continue reporting
    /// `false` even after `tier.is_closed()` clears the pending queue.
    pub(crate) fn note_abandoned_discard_cleanups(&mut self) {
        if !self.pending_discard_cleanups.is_empty() {
            self.discard_cleanup_exhausted = true;
        }
    }

    /// Earliest backoff retry deadline among deferred identity-checked cleanups
    /// for discarded relabels whose committed file hit a transient unlink/stat
    /// error. Runs while the tier is unclosed even if `tracked_failed` tripped
    /// (e.g. a post-rename `sync_dir` `EIO`).
    pub fn next_discard_cleanup_retry_at(&self) -> Option<Instant> {
        if self.tier.is_closed() {
            return None;
        }
        self.pending_discard_cleanups
            .values()
            .map(|&(_, retry_after)| retry_after)
            .min()
    }

    fn schedule_discard_cleanup(&mut self, key: ColdCacheKey, identity: FileIdentity) {
        if self.tier.is_closed() {
            self.discard_cleanup_exhausted = true;
            return;
        }
        let retry_after = Instant::now() + self.relabel_retry_backoff;
        if let Some(slot) = self.pending_discard_cleanups.get_mut(&(key, identity)) {
            slot.0 = slot.0.saturating_add(1);
            slot.1 = retry_after;
            return;
        }
        if self.pending_discard_cleanups.len() >= MAX_PENDING_DISCARD_CLEANUPS
            && let Some(&oldest) = self
                .pending_discard_cleanups
                .iter()
                .min_by_key(|(_, (_, at))| *at)
                .map(|(k, _)| k)
        {
            self.pending_discard_cleanups.remove(&oldest);
            self.discard_cleanup_exhausted = true;
        }
        self.pending_discard_cleanups
            .insert((key, identity), (1, retry_after));
    }

    fn step_discard_cleanups(&mut self) {
        if self.pending_discard_cleanups.is_empty() {
            return;
        }
        if self.tier.is_closed() {
            self.discard_cleanup_exhausted = true;
            self.pending_discard_cleanups.clear();
            return;
        }
        let now = Instant::now();
        let due: Vec<(ColdCacheKey, FileIdentity)> = self
            .pending_discard_cleanups
            .iter()
            .filter(|(_, (_, retry_after))| now >= *retry_after)
            .map(|(&k, _)| k)
            .collect();
        for (key, identity) in due {
            match self.tier.manager.remove_if_identity(&key, identity) {
                RemoveIdentityOutcome::Removed | RemoveIdentityOutcome::AlreadyGoneOrReplaced => {
                    self.pending_discard_cleanups.remove(&(key, identity));
                }
                RemoveIdentityOutcome::Failed => {
                    let next_attempts = self
                        .pending_discard_cleanups
                        .get(&(key, identity))
                        .map_or(1, |&(attempts, _)| attempts.saturating_add(1));
                    if next_attempts > MAX_RELABEL_RETRIES {
                        self.pending_discard_cleanups.remove(&(key, identity));
                        self.discard_cleanup_exhausted = true;
                    } else {
                        self.pending_discard_cleanups.insert(
                            (key, identity),
                            (next_attempts, now + self.relabel_retry_backoff),
                        );
                    }
                }
            }
        }
    }

    /// Earliest backoff retry deadline across checkpoint->ordinary SSD relabels
    /// (when the state lane is idle), deferred transient SSD verification
    /// retries, and deferred discarded-relabel identity-checked cleanups.
    pub fn next_retry_at(&self, store: &HybridStateStore<C::State>) -> Option<Instant> {
        let relabel = (!self.writing())
            .then(|| self.next_relabel_retry_at())
            .flatten();
        let verify = self.next_verify_retry_at(store);
        let discard = self.next_discard_cleanup_retry_at();
        [relabel, verify, discard].into_iter().flatten().min()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_relabel_retry_backoff_for_test(&mut self, backoff: Duration) {
        self.relabel_retry_backoff = backoff;
    }

    /// Schedules an off-thread SSD header relabel (`checkpoint: false`) for a
    /// `StateClass::Checkpoint` promoted to `StateClass::Ordinary` while it
    /// already has a landed or in-flight disk copy on a persistent tier.
    pub fn promote_disk_checkpoint(&mut self, store: &HybridStateStore<C::State>, id: EntryId) {
        if !self.tier.persistent || !self.writable() {
            return;
        }
        let Some(entry) = store.get(id) else {
            return;
        };
        if entry.checkpoint() || entry.disk().is_none() {
            return;
        }
        if !self.has_pending_relabel(id)
            && !self
                .relabel_retries
                .get(&id)
                .is_some_and(|&(attempts, _)| attempts > MAX_RELABEL_RETRIES)
        {
            self.relabel_wanted.push_back(id);
        }
        self.step_relabel(store);
    }

    /// Dispatches the next immediately-due queued checkpoint->ordinary SSD
    /// relabel when the 1-slot state lane is idle.
    pub fn step_relabel(&mut self, store: &HybridStateStore<C::State>) {
        if !self.tier.persistent || !self.writable() {
            self.relabel_wanted.clear();
            self.relabel_retries.clear();
            return;
        }
        if self.pending.is_some() || self.pending_relabel.is_some() {
            return;
        }
        let now = Instant::now();
        let mut deferred: Vec<EntryId> = Vec::new();
        while let Some(id) = self.relabel_wanted.pop_front() {
            let Some(entry) = store.get(id) else {
                self.relabel_retries.remove(&id);
                continue;
            };
            if entry.checkpoint() {
                self.relabel_retries.remove(&id);
                continue;
            }
            let Some(copy) = entry.disk().copied() else {
                self.relabel_retries.remove(&id);
                continue;
            };
            if !copy.landed {
                // `self.pending.is_none()` above, so an unlanded copy here has
                // no writer job in flight and must not stall flush/close.
                self.relabel_retries.remove(&id);
                continue;
            }
            if !self.relabel_is_due(id, now) {
                deferred.push(id);
                continue;
            }
            let (Some(layout), Some(key)) = (self.layout(entry.depth()), self.state_key(entry))
            else {
                self.relabel_retries.remove(&id);
                continue;
            };
            if key != copy.key {
                self.relabel_retries.remove(&id);
                continue;
            }
            let hold_keys = anchor_hold_keys(&self.tier, entry, copy.key);
            let hold = self.tier.manager.hold_keys(hold_keys.clone());
            self.tier.manager.touch(&hold_keys);
            let relabel = ColdStateRelabel {
                key: copy.key,
                fingerprint: self.tier.state_fingerprint,
                layout,
                label: label_of(entry),
            };
            match self.tier.manager.enqueue_state_relabel(
                relabel,
                self.persist_room(),
                self.relabel_tx.clone(),
            ) {
                Ok(()) => {
                    self.pending_relabel = Some(PendingRelabel {
                        id,
                        key: copy.key,
                        _hold: Some(hold),
                        discarded: false,
                    });
                    for deferred_id in deferred.into_iter().rev() {
                        self.relabel_wanted.push_front(deferred_id);
                    }
                    return;
                }
                Err(EnqueueRefused::Busy(_)) => {
                    self.relabel_wanted.push_front(id);
                    for deferred_id in deferred.into_iter().rev() {
                        self.relabel_wanted.push_front(deferred_id);
                    }
                    return;
                }
                Err(EnqueueRefused::Gone(_)) => {
                    self.relabel_wanted.clear();
                    self.relabel_retries.clear();
                    return;
                }
            }
        }
        for deferred_id in deferred {
            self.relabel_wanted.push_back(deferred_id);
        }
    }

    pub fn staging_free(&self) -> bool {
        self.staging.is_some()
    }

    /// Registers a parked restore whose state read waits for the staging buffer.
    pub fn acquire_read_wait(&self) -> ReadWait {
        self.read_waiters.fetch_add(1, Ordering::AcqRel);
        ReadWait(Arc::clone(&self.read_waiters))
    }

    pub(crate) fn has_read_waiters(&self) -> bool {
        self.read_waiters.load(Ordering::Acquire) > 0
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn read_waiters(&self) -> u32 {
        self.read_waiters.load(Ordering::Acquire)
    }

    /// The staging buffer for a state write; none while a parked restore's
    /// state read waits for it (reads before writes, Splash `SlotFile`).
    pub(crate) fn staging_for_write(&mut self) -> Option<Vec<u8>> {
        if self.read_waiters.load(Ordering::Acquire) > 0 {
            return None;
        }
        self.staging.take()
    }

    /// Only a persistent tier makes room for a copy ahead (Splash
    /// `Cache::persist`); a reclaim's write always does.
    pub(crate) fn persist_room(&self) -> MakeRoom {
        if self.tier.persistent {
            MakeRoom::Evict
        } else {
            MakeRoom::Refuse
        }
    }

    /// A state object's layout at `depth`.
    pub fn layout(&self, depth: usize) -> Option<ColdStateLayout> {
        Some(ColdStateLayout {
            boundary_tokens: u32::try_from(depth).ok()?,
            spans: self.spans.clone(),
            geometry: self.geometry.clone(),
        })
    }

    /// The key of `entry`'s state object.
    pub fn state_key(&self, entry: &Entry<C::State>) -> Option<ColdCacheKey> {
        self.codec.state_key(&self.tier, entry)
    }

    /// The KV block chain keys for `entry`.
    #[allow(dead_code)]
    pub fn kv_chain_keys(&self, entry: &Entry<C::State>) -> Vec<ColdCacheKey> {
        chain_keys(ColdGroup::Kv, self.tier.kv_fingerprint, entry)
    }

    /// Every block of `entry`'s chain is on the tier.
    pub fn chain_on_disk(&self, entry: &Entry<C::State>) -> bool {
        missing_blocks(&self.tier, entry) == 0
    }

    /// Every KV object backing `entry` (its whole-block chain plus its
    /// part-page fragment, if any) is on the tier.
    pub(crate) fn kv_objects_on_disk(&self, entry: &Entry<C::State>) -> bool {
        missing_keys(&self.tier, &kv_object_keys(&self.tier, entry)) == 0
    }

    fn alloc_chain_id(&mut self) -> u64 {
        let id = self.next_chain_id;
        self.next_chain_id = id.wrapping_add(1);
        if self.next_chain_id == 0 {
            self.next_chain_id = 1;
        }
        id
    }

    fn cancel_handed_off_for(&mut self, id: EntryId) {
        self.handed_off_chains.retain(|handed| handed.id != id);
    }

    /// Cancel any active or handed-off KV chain cursor for `id`.
    pub fn cancel_chain_for(&mut self, id: EntryId) {
        if self.chain.as_ref().is_some_and(|cursor| cursor.id == id) {
            self.chain = None;
        }
        self.cancel_handed_off_for(id);
    }

    /// Entry IDs with handed-off in-flight KV chains still running on the writer.
    pub(crate) fn handed_off_chain_ids(&self) -> Vec<EntryId> {
        self.handed_off_chains
            .iter()
            .map(|handed| handed.id)
            .collect()
    }

    fn cancel_copy_ahead_handed_off(
        &mut self,
        store: &HybridStateStore<C::State>,
        keep_id: EntryId,
    ) {
        self.handed_off_chains.retain(|handed| {
            handed.id == keep_id || store.get(handed.id).is_some_and(|e| e.ram().is_none())
        });
    }

    fn new_chain_cursor(
        &mut self,
        id: EntryId,
        entry: &Entry<C::State>,
        state_key: ColdCacheKey,
        room: MakeRoom,
    ) -> ChainCursor {
        let chain_id = self.alloc_chain_id();
        let keys = chain_keys(ColdGroup::Kv, self.tier.kv_fingerprint, entry);
        let hold = self
            .tier
            .manager
            .hold_keys(anchor_hold_keys(&self.tier, entry, state_key));
        ChainCursor {
            id,
            chain_id,
            keys,
            landed: 0,
            in_flight: HashSet::new(),
            room,
            guard: Arc::new(TrackedChainGuard::new(chain_id, Some(Arc::new(hold)))),
        }
    }

    /// Refreshes SSD LRU recency on `entry`'s KV chain (and part-page fragment,
    /// if any) so already-cached shared prefix blocks do not age out ahead of
    /// unrelated older entries under quota pressure.
    pub(crate) fn touch_kv_chain(&self, entry: &Entry<C::State>) {
        let keys = kv_object_keys(&self.tier, entry);
        if !keys.is_empty() {
            self.tier.manager.touch(&keys);
        }
    }

    /// Refreshes SSD LRU recency on `id`'s landed state object (if any) and its
    /// KV chain (plus part-page fragment, if any). No-op when `id` has no disk
    /// copy.
    pub fn touch_entry(&self, store: &HybridStateStore<C::State>, id: EntryId) {
        let Some(entry) = store.get(id) else {
            return;
        };
        let Some(copy) = entry.disk() else {
            return;
        };
        let mut keys = kv_object_keys(&self.tier, entry);
        if copy.landed {
            keys.push(copy.key);
        }
        if !keys.is_empty() {
            self.tier.manager.touch(&keys);
        }
    }

    /// Splash `Cache::pointFits`: a tier that makes room holds the state
    /// with its whole chain under its limit; one that does not has room
    /// left for what of them is not on it yet. Either way the volume holds
    /// what is not on the tier yet above the writer's reserve, after what
    /// making room frees (Splash `DiskBudget::reportFull`: a full volume
    /// refuses the write before it is made).
    pub fn point_fits(&self, entry: &Entry<C::State>, room: MakeRoom) -> bool {
        let Some(layout) = self.layout(entry.depth()) else {
            return false;
        };
        let state = state_object_bytes(&layout, &label_of(entry));
        let blocks = entry.chain().len() as u64;
        let limit = self.tier.limit;
        let on_disk = entry.disk().is_some_and(|copy| copy.landed);
        let lacking = (missing_blocks(&self.tier, entry) as u64)
            .saturating_mul(self.block_bytes)
            .saturating_add(if on_disk { 0 } else { state });
        let taken = self.tier.manager.total_bytes();
        let Some(free) = self.tier.manager.room_above_reserve() else {
            return false;
        };
        match room {
            MakeRoom::Evict => {
                blocks
                    .saturating_mul(self.block_bytes)
                    .saturating_add(state)
                    <= limit
                    && lacking <= free.saturating_add(taken)
            }
            MakeRoom::Refuse => taken <= limit && lacking <= (limit - taken).min(free),
        }
    }

    /// Splash `StateCache::reclaimWrites`: a RAM copy without a disk copy, on
    /// a tier that takes writes and holds it with its chain.
    pub(crate) fn reclaim_writes(&self, store: &HybridStateStore<C::State>, id: EntryId) -> bool {
        if !self.writable() {
            return false;
        }
        store.get(id).is_some_and(|entry| {
            entry.ram().is_some()
                && entry.disk().is_none()
                && self.point_fits(entry, MakeRoom::Evict)
        })
    }

    /// Splash `StateCache::startWrite`: encodes `id`'s RAM copy into the
    /// staging buffer and hands it to the tier's writer; its disk copy is in
    /// flight from then on. Without `keep_ram` the RAM copy goes at once.
    pub fn stage(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        id: EntryId,
        room: MakeRoom,
        keep_ram: bool,
        ctx: C::EncodeCtx<'_>,
    ) -> Staged {
        self.stage_inner(store, id, room, keep_ram, ctx, None)
    }

    /// Like [`Self::stage`], for an in-place replacement of an already-committed
    /// durable SSD anchor. Transfers `fallback_hold` onto this engine until
    /// [`Self::poll_offload`] processes the landing (or until
    /// [`Self::cancel_pending_replacement`] / [`Self::strip_disk_copies`] or
    /// drop), so clearing the in-memory store while the write is in flight
    /// neither drops the eviction hold nor removes the committed replacement
    /// blob upon landing.
    pub(crate) fn stage_replacement(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        id: EntryId,
        room: MakeRoom,
        keep_ram: bool,
        ctx: C::EncodeCtx<'_>,
        fallback_hold: ColdKeyHold,
    ) -> Staged {
        self.stage_inner(store, id, room, keep_ram, ctx, Some(fallback_hold))
    }

    /// Cancels replacement tracking (and releases its [`ColdKeyHold`]) for `id`
    /// when an in-flight replacement is explicitly discarded (e.g. urgent erase
    /// whose Global KV chain is incomplete), so a subsequent `Ok` landing
    /// removes any orphaned state blob.
    pub(crate) fn cancel_pending_replacement(&mut self, id: EntryId) {
        self.pending_replacement.take_if(|rep| rep.id == id);
        if let Some(write) = self.pending.as_mut().filter(|write| write.id == id) {
            write._hold = None;
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn has_pending_replacement(&self) -> bool {
        self.pending_replacement.is_some()
    }

    fn stage_inner(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        id: EntryId,
        room: MakeRoom,
        keep_ram: bool,
        ctx: C::EncodeCtx<'_>,
        fallback_hold: Option<ColdKeyHold>,
    ) -> Staged {
        let Some(entry) = store.get(id) else {
            return Staged::Refused;
        };
        let (Some(state), Some(layout), Some(key)) = (
            entry.ram(),
            self.layout(entry.depth()),
            self.state_key(entry),
        ) else {
            return Staged::Refused;
        };
        let Some(mut staging) = self.staging_for_write() else {
            return Staged::Busy;
        };
        let Some(window_begin) =
            self.codec
                .encode_into(ctx, &self.spans, entry, state, &mut staging)
        else {
            self.staging = Some(staging);
            return Staged::Refused;
        };
        // Refresh already-cached shared prefix KV blocks (and any part-page
        // fragment) and hold them (along with `key`) BEFORE checking
        // `chain_owed` and enqueueing the state write so neither this write
        // nor any interleaved `MakeRoom::Evict` write can evict this anchor's
        // prefix or freshly landed state blob while the write is in flight.
        let kv_keys = kv_object_keys(&self.tier, entry);
        if !kv_keys.is_empty() {
            self.tier.manager.touch(&kv_keys);
        }
        // In-place replacements already transfer `fallback_hold` covering
        // `kv_keys + [key]` onto `self.pending_replacement`.
        let write_hold = if fallback_hold.is_some() {
            None
        } else {
            let mut hold_keys = kv_keys;
            hold_keys.push(key);
            Some(self.tier.manager.hold_keys(hold_keys))
        };
        if !keep_ram {
            if self
                .chain
                .as_ref()
                .is_some_and(|c| c.id != id && store.get(c.id).is_some_and(|e| e.ram().is_some()))
            {
                self.chain = None;
            }
            self.cancel_copy_ahead_handed_off(store, id);
        }
        let label = label_of(entry);
        let copy = DiskCopy {
            key,
            bytes: state_object_bytes(&layout, &label),
            landed: false,
            window_begin,
            chain_owed: !self.kv_objects_on_disk(entry),
        };
        let object = ColdStateObject {
            key,
            fingerprint: self.tier.state_fingerprint,
            layout,
            label,
            payload: staging,
        };
        match self
            .tier
            .manager
            .enqueue_state(object, room, self.landed_tx.clone())
        {
            Ok(()) => {
                self.pending = Some(PendingWrite {
                    id,
                    key,
                    _hold: write_hold,
                });
                self.pending_replacement = fallback_hold.map(|hold| PendingReplacement {
                    id,
                    key,
                    _fallback_hold: hold,
                });
                store.set_disk(id, Some(copy));
                if !keep_ram {
                    store.drop_ram(id);
                }
                Staged::Started
            }
            Err(EnqueueRefused::Busy(object)) => {
                self.staging = Some(object.payload);
                Staged::Busy
            }
            Err(EnqueueRefused::Gone(object)) => {
                self.staging = Some(object.payload);
                Staged::Refused
            }
        }
    }

    /// Splash `StateCache::reclaim`: a RAM copy whose own write is in flight
    /// waits for it; one with a landed disk copy goes; a writable one is
    /// written while the staging buffer is free, its RAM free at once, and
    /// waits while it is not; any other leaves with no copy.
    pub(crate) fn reclaim(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        id: EntryId,
        ctx: C::EncodeCtx<'_>,
    ) -> ReclaimStep {
        let Some(entry) = store.get(id).filter(|entry| entry.ram().is_some()) else {
            return ReclaimStep {
                outcome: Reclaimed::Nothing,
                resync: false,
                staged: false,
                encode_or_enqueue_failed: false,
            };
        };
        if let Some(copy) = entry.disk() {
            if !copy.landed {
                return ReclaimStep {
                    outcome: Reclaimed::Pending,
                    resync: false,
                    staged: false,
                    encode_or_enqueue_failed: false,
                };
            }
            store.drop_ram(id);
            return ReclaimStep {
                outcome: Reclaimed::RamDropped,
                resync: true,
                staged: false,
                encode_or_enqueue_failed: false,
            };
        }
        let writable = self.reclaim_writes(store, id);
        if writable && self.writing() {
            return ReclaimStep {
                outcome: Reclaimed::Pending,
                resync: false,
                staged: false,
                encode_or_enqueue_failed: false,
            };
        }
        let mut failed = false;
        if writable {
            match self.stage(store, id, MakeRoom::Evict, false, ctx) {
                Staged::Started => {
                    return ReclaimStep {
                        outcome: Reclaimed::Written,
                        resync: true,
                        staged: true,
                        encode_or_enqueue_failed: false,
                    };
                }
                Staged::Busy => {
                    return ReclaimStep {
                        outcome: Reclaimed::Pending,
                        resync: false,
                        staged: false,
                        encode_or_enqueue_failed: false,
                    };
                }
                Staged::Refused => failed = true,
            }
        }
        store.remove(id);
        ReclaimStep {
            outcome: Reclaimed::Erased,
            resync: true,
            staged: false,
            encode_or_enqueue_failed: failed,
        }
    }

    /// Splash `StateCache::pollOffload` and `Cache::pollTransfers`: first the
    /// state objects the tier's evictions cleared, then the writer's landings.
    pub fn poll_offload(&mut self, store: &mut HybridStateStore<C::State>) -> PollOutcome {
        let mut out = PollOutcome::default();
        for key in self.tier.manager.take_evicted() {
            let Some(id) = store
                .entries()
                .find(|entry| {
                    entry
                        .disk()
                        .is_some_and(|copy| copy.landed && copy.key == key)
                })
                .map(Entry::id)
            else {
                continue;
            };
            store.set_disk(id, None);
            self.relabel_wanted.retain(|&wanted| wanted != id);
            self.relabel_retries.remove(&id);
            self.verify_backoff.remove(&id);
            if store.get(id).is_some_and(|entry| entry.ram().is_none()) {
                store.remove(id);
            }
            if self.chain.as_ref().is_some_and(|cursor| cursor.id == id) {
                self.chain = None;
            }
            self.cancel_handed_off_for(id);
            out.resync = true;
        }
        while let Ok(landing) = self.landed_rx.try_recv() {
            out.landed = true;
            let (key, ok, payload) =
                match landing {
                    Landed::State { key, ok, payload } => (key, ok, payload),
                    Landed::Block { key, ok, tag } => {
                        if let Some(id) = self.chain.as_mut().and_then(|cursor| {
                            (cursor.chain_id == tag && cursor.in_flight.remove(&key))
                                .then_some(cursor.id)
                        }) {
                            if ok {
                                continue;
                            }
                            out.offload_failures += 1;
                            self.verify_backoff.remove(&id);
                            self.cancel_handed_off_for(id);
                            drop_disk_copy(store, &self.tier, id);
                            self.chain = None;
                            out.record_chain_failed(id);
                            out.resync = true;
                            continue;
                        }
                        if let Some(pos) = self.handed_off_chains.iter_mut().position(|handed| {
                            handed.chain_id == tag && handed.in_flight.remove(&key)
                        }) {
                            if ok {
                                if self.handed_off_chains[pos].in_flight.is_empty() {
                                    self.handed_off_chains.swap_remove(pos);
                                }
                                continue;
                            }
                            let failed = self.handed_off_chains.swap_remove(pos);
                            failed.guard.cancel();
                            let id = failed.id;
                            self.cancel_handed_off_for(id);
                            if self.chain.as_ref().is_some_and(|cursor| cursor.id == id) {
                                self.chain = None;
                            }
                            out.offload_failures += 1;
                            self.verify_backoff.remove(&id);
                            drop_disk_copy(store, &self.tier, id);
                            out.record_chain_failed(id);
                            out.resync = true;
                        }
                        continue;
                    }
                };
            self.staging = Some(payload);
            let Some(write) = self.pending.take_if(|write| write.key == key) else {
                continue;
            };
            let replacement = self
                .pending_replacement
                .take_if(|rep| rep.id == write.id && rep.key == key);
            let is_replacement = replacement.is_some();
            let preserve_on_failure = self
                .preserve_entry_on_state_failure
                .take_if(|id| *id == write.id)
                .is_some();
            if ok {
                #[cfg(any(test, feature = "test-hooks"))]
                self.landed_states.push(key);
                let check_info = store
                    .get(write.id)
                    .filter(|entry| entry.disk().is_some_and(|copy| copy.key == key))
                    .map(|entry| anchor_check_keys(&self.tier, entry, key));
                match check_info {
                    Some((checks, fragment)) => {
                        let outcome = self.tier.manager.verify_live_and_touch(&checks);
                        let state_or_fragment_missing = outcome.missing.contains(&key)
                            || fragment.is_some_and(|frag| outcome.missing.contains(&frag));
                        if state_or_fragment_missing {
                            // State blob (or part-page fragment) confirmed vanished or
                            // externally unlinked before landing was observed: never report
                            // landed.
                            self.verify_backoff.remove(&write.id);
                            out.offload_failures += 1;
                            out.state_failed_id = Some(write.id);
                            out.resync = true;
                            if self
                                .chain
                                .as_ref()
                                .is_some_and(|cursor| cursor.id == write.id)
                            {
                                self.chain = None;
                            }
                            self.cancel_handed_off_for(write.id);
                            if !outcome.missing.contains(&key) {
                                self.tier.manager.remove(&key);
                            }
                            store.set_disk(write.id, None);
                            if !preserve_on_failure
                                && store
                                    .get(write.id)
                                    .is_some_and(|entry| entry.ram().is_none())
                            {
                                store.remove(write.id);
                            }
                        } else if let Some(copy) =
                            store.disk_mut(write.id).filter(|copy| copy.key == key)
                        {
                            copy.landed = true;
                            if !outcome.is_live() && !copy.chain_owed {
                                copy.chain_owed = true;
                                out.resync = true;
                            }
                            if outcome.unverified.is_empty() {
                                if outcome.is_live() {
                                    self.verify_backoff.remove(&write.id);
                                }
                                out.state_landed_ok += 1;
                            } else {
                                self.verify_backoff
                                    .insert(write.id, Instant::now() + self.relabel_retry_backoff);
                                if self.chain.as_ref().is_some_and(|cursor| {
                                    cursor.id == write.id && cursor.in_flight.is_empty()
                                }) {
                                    self.chain = None;
                                }
                                out.offload_failures += 1;
                            }
                        }
                    }
                    // The entry vanished while its state write was in flight (e.g., `ResetCaches` /
                    // `clear_ram_and_checkpoints()` or urgent erase). For an in-place replacement
                    // of an already-committed durable SSD anchor, treat the landing as a clean
                    // bookkeeping no-op that preserves the freshly committed SSD anchor on disk
                    // (releasing `replacement`'s `ColdKeyHold` when `replacement` drops); for a
                    // non-replacement initial spill whose KV chain may never have been persisted,
                    // delete the orphaned blob.
                    None => {
                        self.verify_backoff.remove(&write.id);
                        if is_replacement {
                            out.state_landed_ok += 1;
                        } else {
                            self.tier.manager.remove(&key);
                        }
                    }
                }
                continue;
            }
            self.verify_backoff.remove(&write.id);
            out.offload_failures += 1;
            out.state_failed_id = Some(write.id);
            out.resync = true;
            if self
                .chain
                .as_ref()
                .is_some_and(|cursor| cursor.id == write.id)
            {
                self.chain = None;
            }
            self.cancel_handed_off_for(write.id);
            store.set_disk(write.id, None);
            if !preserve_on_failure
                && store
                    .get(write.id)
                    .is_some_and(|entry| entry.ram().is_none())
            {
                store.remove(write.id);
            }
        }
        self.step_discard_cleanups();
        while let Ok(landing) = self.relabel_rx.try_recv() {
            out.landed = true;
            let Some(relabel) = self
                .pending_relabel
                .take_if(|pending| pending.key == landing.key)
            else {
                // An unmatched relabel completion updates an already-committed
                // durable SSD anchor, so never delete `landing.key` from disk.
                continue;
            };
            if relabel.discarded {
                // Explicitly discarded/erased while the relabel was in flight:
                // whenever `rename` committed on disk (including a post-rename
                // `sync_dir` failure where `ok == false` and
                // `committed_identity == Some(id)`), perform an identity-checked
                // removal so the discarded file cannot survive for restart
                // adoption while any concurrent replacement with a different
                // `FileIdentity` stays 100% untouched. Never call unconditional
                // `remove(&key)` here!
                self.relabel_retries.remove(&relabel.id);
                self.verify_backoff.remove(&relabel.id);
                if let Some(committed_id) = landing.committed_identity {
                    match self
                        .tier
                        .manager
                        .remove_if_identity(&landing.key, committed_id)
                    {
                        RemoveIdentityOutcome::Removed
                        | RemoveIdentityOutcome::AlreadyGoneOrReplaced => {
                            self.pending_discard_cleanups
                                .remove(&(landing.key, committed_id));
                        }
                        RemoveIdentityOutcome::Failed => {
                            self.schedule_discard_cleanup(landing.key, committed_id);
                        }
                    }
                }
                continue;
            }
            if landing.ok {
                self.relabel_retries.remove(&relabel.id);
                let check_info = store
                    .get(relabel.id)
                    .filter(|entry| entry.disk().is_some_and(|copy| copy.key == landing.key))
                    .map(|entry| anchor_check_keys(&self.tier, entry, landing.key));
                match check_info {
                    Some((checks, fragment)) => {
                        let outcome = self.tier.manager.verify_live_and_touch(&checks);
                        let state_or_fragment_missing = outcome.missing.contains(&landing.key)
                            || fragment.is_some_and(|frag| outcome.missing.contains(&frag));
                        if state_or_fragment_missing {
                            self.verify_backoff.remove(&relabel.id);
                            out.offload_failures += 1;
                            out.state_failed_id = Some(relabel.id);
                            out.resync = true;
                            if self
                                .chain
                                .as_ref()
                                .is_some_and(|cursor| cursor.id == relabel.id)
                            {
                                self.chain = None;
                            }
                            self.cancel_handed_off_for(relabel.id);
                            if !outcome.missing.contains(&landing.key) {
                                self.tier.manager.remove(&landing.key);
                            }
                            store.set_disk(relabel.id, None);
                            if store
                                .get(relabel.id)
                                .is_some_and(|entry| entry.ram().is_none())
                            {
                                store.remove(relabel.id);
                            }
                        } else if let Some(copy) = store
                            .disk_mut(relabel.id)
                            .filter(|copy| copy.key == landing.key)
                        {
                            copy.landed = true;
                            copy.bytes = landing.bytes;
                            if !outcome.is_live() && !copy.chain_owed {
                                copy.chain_owed = true;
                                out.resync = true;
                            }
                            if outcome.unverified.is_empty() {
                                if outcome.is_live() {
                                    self.verify_backoff.remove(&relabel.id);
                                }
                                out.state_landed_ok += 1;
                            } else {
                                self.verify_backoff.insert(
                                    relabel.id,
                                    Instant::now() + self.relabel_retry_backoff,
                                );
                                if self.chain.as_ref().is_some_and(|cursor| {
                                    cursor.id == relabel.id && cursor.in_flight.is_empty()
                                }) {
                                    self.chain = None;
                                }
                                out.offload_failures += 1;
                            }
                        }
                    }
                    // Entry vanished from the in-memory store while the relabel
                    // was in flight (e.g. `ResetCaches`): keep the relabeled
                    // durable anchor intact on disk.
                    None => {
                        self.verify_backoff.remove(&relabel.id);
                        out.state_landed_ok += 1;
                    }
                }
            } else if landing.preserved {
                // Recoverable relabel failure (e.g. transient source I/O or
                // insufficient space/quota for the replacement temp file):
                // the writer kept the committed SSD copy intact, so NEVER call
                // `drop_disk_copy`. Schedule bounded retries with backoff.
                out.offload_failures += 1;
                out.state_failed_id = Some(relabel.id);
                out.resync = true;
                let still_promoted_on_disk = store.get(relabel.id).is_some_and(|entry| {
                    !entry.checkpoint()
                        && entry
                            .disk()
                            .is_some_and(|copy| copy.key == landing.key && copy.landed)
                });
                if still_promoted_on_disk && self.tier.persistent && self.writable() {
                    let failed_attempts = self
                        .relabel_retries
                        .get(&relabel.id)
                        .map_or(0, |&(count, _)| count)
                        .saturating_add(1);
                    if failed_attempts <= MAX_RELABEL_RETRIES {
                        let retry_after = Instant::now() + self.relabel_retry_backoff;
                        self.relabel_retries
                            .insert(relabel.id, (failed_attempts, retry_after));
                        if !self.relabel_wanted.contains(&relabel.id) {
                            self.relabel_wanted.push_back(relabel.id);
                        }
                    } else {
                        self.relabel_retries
                            .insert(relabel.id, (failed_attempts, Instant::now()));
                    }
                } else {
                    self.relabel_retries.remove(&relabel.id);
                }
            } else {
                // Confirmed missing, corrupt, pruned, replaced, or commit-aborted
                // source: the writer already performed identity-checked cleanup of
                // any damaged source without touching newer replacements.
                // Invalidate only the stale in-memory store reference (preserving
                // any RAM copy so `WriteBehind` can rewrite a fresh
                // `checkpoint: false` copy) — NEVER call `drop_disk_copy` /
                // `manager.remove(&key)` by key.
                self.relabel_retries.remove(&relabel.id);
                self.relabel_wanted.retain(|&wanted| wanted != relabel.id);
                self.verify_backoff.remove(&relabel.id);
                out.offload_failures += 1;
                out.state_failed_id = Some(relabel.id);
                out.resync = true;
                if self
                    .chain
                    .as_ref()
                    .is_some_and(|cursor| cursor.id == relabel.id)
                {
                    self.chain = None;
                }
                self.cancel_handed_off_for(relabel.id);
                if store
                    .get(relabel.id)
                    .is_some_and(|entry| entry.disk().is_some_and(|copy| copy.key == landing.key))
                {
                    store.set_disk(relabel.id, None);
                    if store
                        .get(relabel.id)
                        .is_some_and(|entry| entry.ram().is_none())
                    {
                        store.remove(relabel.id);
                    }
                }
            }
        }
        self.verify_backoff.retain(|&id, _| {
            store
                .get(id)
                .is_some_and(|entry| entry.disk().is_some_and(|copy| copy.chain_owed))
        });
        self.step_relabel(store);
        out
    }

    /// Whether `chain_step` currently has an active cursor or at least one
    /// non-backed-off entry whose KV chain is still owed to disk.
    pub(crate) fn has_ready_chain_work(
        &self,
        store: &HybridStateStore<C::State>,
        now: Instant,
    ) -> bool {
        if self.tier.is_closed() {
            return false;
        }
        self.chain.as_ref().is_some_and(|cursor| {
            store
                .get(cursor.id)
                .is_some_and(|entry| entry.disk().is_some_and(|copy| copy.chain_owed))
        }) || store.entries().any(|entry| {
            entry.disk().is_some_and(|copy| copy.chain_owed)
                && !self.verify_backed_off(entry.id(), now)
        })
    }

    /// Splash `Cache::persist` for the chain under a disk state, on the model
    /// thread: a reclaim's chain (the cursor's, else the oldest), else the
    /// cursor's copy ahead, else the oldest owed chain.
    pub fn chain_step(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        kv: &KvPoolHandle,
        deadline: Instant,
    ) -> EngineChainStep {
        self.chain_step_with_cap(store, kv, deadline, C::MAX_CHAIN_CAPTURES_PER_TICK)
    }

    pub(crate) fn chain_step_with_cap(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        kv: &KvPoolHandle,
        deadline: Instant,
        max_captures_at_deadline: Option<usize>,
    ) -> EngineChainStep {
        let mut out = EngineChainStep::default();
        self.verify_backoff.retain(|&id, _| {
            store
                .get(id)
                .is_some_and(|entry| entry.disk().is_some_and(|copy| copy.chain_owed))
        });
        let now = Instant::now();
        let pool = &kv.pool;
        let allocator = &kv.allocator;
        let owed = |entry: &Entry<C::State>| entry.disk().is_some_and(|copy| copy.chain_owed);
        let reclaimed = |entry: &Entry<C::State>| owed(entry) && entry.ram().is_none();
        let eligible_owed =
            |entry: &Entry<C::State>| owed(entry) && !self.verify_backed_off(entry.id(), now);
        let eligible_reclaimed =
            |entry: &Entry<C::State>| reclaimed(entry) && !self.verify_backed_off(entry.id(), now);
        let oldest = |pick: &dyn Fn(&Entry<C::State>) -> bool| {
            store
                .entries()
                .filter(|entry| pick(entry))
                .min_by_key(|entry| entry.last_used())
                .map(Entry::id)
        };
        // A reclaim's chain frees memory once it lands: it goes before a copy
        // ahead (Splash `Cache::persist` yields while a reclaim's write is in
        // flight). Entries waiting out a transient verification backoff are
        // skipped so healthy owed chains proceed immediately.
        let current = self.chain.as_ref().map(|cursor| cursor.id).filter(|&id| {
            store.get(id).is_some_and(|entry| {
                reclaimed(entry) || (owed(entry) && oldest(&eligible_reclaimed).is_none())
            })
        });
        let Some(id) = current
            .or_else(|| oldest(&eligible_reclaimed))
            .or_else(|| oldest(&eligible_owed))
        else {
            self.chain = None;
            return out;
        };
        let Some((entry, copy)) = store
            .get(id)
            .and_then(|entry| entry.disk().copied().map(|copy| (entry, copy)))
        else {
            return out;
        };
        if current.is_none() {
            // A reclaim's write makes room; a copy ahead beside its RAM copy
            // only on a persistent tier. Acquire the replacement cursor's hold
            // BEFORE dropping any preempted/replaced cursor so shared prefix
            // blocks stay continuously pinned across the handoff.
            let room = if entry.ram().is_none() || self.tier.persistent {
                MakeRoom::Evict
            } else {
                MakeRoom::Refuse
            };
            let next = self.new_chain_cursor(id, entry, copy.key, room);
            if entry.ram().is_none() {
                self.cancel_copy_ahead_handed_off(store, id);
            }
            self.chain = Some(next);
        } else if let Some(cursor) = self.chain.as_mut()
            && !cursor.guard.has_hold()
        {
            cursor.guard.set_hold_if_none(Arc::new(
                self.tier
                    .manager
                    .hold_keys(anchor_hold_keys(&self.tier, entry, copy.key)),
            ));
        }
        let manager = &self.tier.manager;
        let gone = copy.landed && !manager.contains_in(&copy.key, ColdGroup::DFlash2State);
        let mut lost = gone;
        let mut failed = false;
        let mut missing = false;
        let mut in_flight = false;
        let mut touched_chain = false;
        let mut saw_present = false;
        let handed_off = &self.handed_off_chains;
        if let Some(cursor) = self.chain.as_mut().filter(|_| !gone) {
            let block_size = entry.block_size() as usize;
            let mut from = cursor.landed;
            'walk: loop {
                for index in from..cursor.keys.len() {
                    let key = cursor.keys[index];
                    if cursor.in_flight.contains(&key)
                        || handed_off
                            .iter()
                            .any(|handed| handed.id == id && handed.in_flight.contains(&key))
                    {
                        in_flight = true;
                        continue;
                    }
                    if manager.contains_in(&key, ColdGroup::Kv) {
                        if index == cursor.landed {
                            cursor.landed += 1;
                        }
                        saw_present = true;
                        continue;
                    }
                    cursor.landed = cursor.landed.min(index);
                    missing = true;
                    let block = entry.chain().get(index).and_then(|&hash| {
                        allocator
                            .lock()
                            .ok()
                            .and_then(|allocator| allocator.cached_block(hash))
                    });
                    let (Some(block), Some(tokens)) = (
                        block,
                        entry
                            .tokens()
                            .get(index * block_size..(index + 1) * block_size),
                    ) else {
                        // Neither resident nor on the tier: the state cannot
                        // come back whole.
                        out.invalidations += 1;
                        lost = true;
                        break 'walk;
                    };
                    if !self.tier.is_open() {
                        // A missing KV block requires a tracked upload, which
                        // cannot proceed once the writer stopped. Already-landed
                        // chains with zero missing blocks bypass this branch and
                        // still complete read-only `verify_live_and_touch` below.
                        out.offload_failures += 1;
                        failed = true;
                        break 'walk;
                    }
                    if max_captures_at_deadline.is_some_and(|cap| out.step.enqueued >= cap)
                        && Instant::now() >= deadline
                    {
                        break 'walk;
                    }
                    if !manager.has_block_room()
                        && (C::STOP_CHAIN_AT_DEADLINE || Instant::now() >= deadline)
                    {
                        break 'walk;
                    }
                    // Touch already-cached shared prefix KV blocks (and the
                    // landed state blob) before enqueueing the first missing
                    // block so `MakeRoom::Evict` never evicts them ahead of
                    // older unrelated cold objects.
                    if !touched_chain {
                        if !cursor.keys.is_empty() {
                            manager.touch(&cursor.keys);
                        }
                        if copy.landed {
                            manager.touch(&[copy.key]);
                        }
                        touched_chain = true;
                    }
                    match manager.capture_and_enqueue_tracked_with_guard(
                        pool,
                        &block,
                        key,
                        self.tier.kv_fingerprint,
                        tokens,
                        deadline,
                        cursor.room,
                        self.landed_tx.clone(),
                        Some(Arc::clone(&cursor.guard)),
                    ) {
                        Ok(true) => {
                            cursor.in_flight.insert(key);
                            in_flight = true;
                            out.step.enqueued += 1;
                            if (C::STOP_CHAIN_AT_DEADLINE
                                || max_captures_at_deadline
                                    .is_some_and(|cap| out.step.enqueued >= cap))
                                && Instant::now() >= deadline
                            {
                                break 'walk;
                            }
                        }
                        Ok(false) => break 'walk,
                        Err(_) => {
                            out.offload_failures += 1;
                            failed = true;
                            break 'walk;
                        }
                    }
                }
                if in_flight || from == 0 {
                    break;
                }
                from = 0;
                missing = false;
            }
        }
        if lost || failed {
            self.verify_backoff.remove(&id);
            self.cancel_handed_off_for(id);
            drop_disk_copy(store, &self.tier, id);
            self.chain = None;
            out.step.failed = true;
            out.failed_id = Some(id);
        } else if copy.landed && !missing && !in_flight {
            let (checks, fragment) = anchor_check_keys(&self.tier, entry, copy.key);
            // Atomically verify the state blob, optional part-page fragment,
            // and full KV chain are indexed and backed by live files on disk,
            // and refresh LRU recency on all of them BEFORE dropping
            // `self.chain` (and its `ColdKeyHold`) so the anchor sits hottest
            // in LRU as soon as the hold releases.
            let outcome = self.tier.manager.verify_live_and_touch(&checks);
            if outcome.is_live() {
                self.verify_backoff.remove(&id);
                self.chain = None;
                if let Some(copy) = store.disk_mut(id) {
                    copy.chain_owed = false;
                }
                out.step.landed_all = true;
            } else {
                let state_or_fragment_missing = outcome.missing.contains(&copy.key)
                    || fragment.is_some_and(|frag| outcome.missing.contains(&frag));
                if !outcome.unverified.is_empty() && !state_or_fragment_missing {
                    // Transient stat/I/O error (e.g. `PermissionDenied`, `EIO`):
                    // never drop or unlink the committed disk copy; leave
                    // `copy.chain_owed = true` and back off this entry so
                    // unrelated healthy anchors proceed while idle wakeups
                    // retry verification once the backoff expires.
                    self.verify_backoff
                        .insert(id, Instant::now() + self.relabel_retry_backoff);
                    self.chain = None;
                    out.offload_failures += 1;
                    out.deferred_unverified = true;
                } else {
                    // Confirmed missing or externally unlinked state blob, KV
                    // block, or part-page fragment: refuse to report durable.
                    self.verify_backoff.remove(&id);
                    self.cancel_handed_off_for(id);
                    drop_disk_copy(store, &self.tier, id);
                    self.chain = None;
                    out.invalidations += 1;
                    out.step.failed = true;
                    out.failed_id = Some(id);
                }
            }
        } else if saw_present && !touched_chain {
            self.touch_kv_chain(entry);
        }
        out
    }

    /// Runs the landing poll, chain step, and cache-root measure for one
    /// [`Tick`].
    pub fn tick(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        kv: Option<&KvPoolHandle>,
        tick: Tick,
    ) -> EngineTickOutcome {
        self.tick_with_chain_cap(store, kv, tick, None)
    }

    pub(crate) fn tick_with_chain_cap(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        kv: Option<&KvPoolHandle>,
        tick: Tick,
        chain_cap_override: Option<usize>,
    ) -> EngineTickOutcome {
        let mut out = EngineTickOutcome::default();
        let first = self.poll_offload(store);
        out.progressed |= first.landed;
        out.resync |= first.resync;
        out.state_landed_ok += first.state_landed_ok;
        out.offload_failures += first.offload_failures;
        if first.state_failed_id.is_some() {
            out.state_failed_id = first.state_failed_id;
        }
        for failed_id in first.chain_failed_ids {
            out.record_chain_failed(Some(failed_id));
        }

        let deadline = match tick {
            Tick::Poll => None,
            Tick::Wait { deadline } => Some(deadline),
            Tick::Full { .. } => Some(Instant::now()),
        };
        if let Some(deadline) = deadline {
            if let Some(kv) = kv {
                let cap = chain_cap_override.or(C::MAX_CHAIN_CAPTURES_PER_TICK);
                let step = self.chain_step_with_cap(store, kv, deadline, cap);
                let settled = step.step.landed_all || step.step.failed;
                out.progressed |= settled;
                out.resync |= settled;
                out.chain_enqueued += step.step.enqueued;
                out.invalidations += step.invalidations;
                out.offload_failures += step.offload_failures;
                out.record_chain_failed(step.failed_id);
            }
            if matches!(tick, Tick::Wait { .. }) {
                let second = self.poll_offload(store);
                out.progressed |= second.landed;
                out.resync |= second.resync;
                out.state_landed_ok += second.state_landed_ok;
                out.offload_failures += second.offload_failures;
                if second.state_failed_id.is_some() {
                    out.state_failed_id = second.state_failed_id;
                }
                for failed_id in second.chain_failed_ids {
                    out.record_chain_failed(Some(failed_id));
                }
            }
        }
        if matches!(tick, Tick::Full { .. }) {
            self.tier.measure();
        }
        out
    }

    /// The blocks the chain's writes in flight free once they land: the marked
    /// chain of a disk-only state whose blocks are in flight (Splash
    /// `Returning::landingPages`).
    pub(crate) fn landing_pages(
        &self,
        store: &HybridStateStore<C::State>,
        adapter: Option<&PagedKVCacheAdapter>,
    ) -> u32 {
        let mut marks: Vec<u64> = Vec::new();
        if let Some(entry) = self
            .chain
            .as_ref()
            .filter(|cursor| !cursor.in_flight.is_empty())
            .and_then(|cursor| store.get(cursor.id))
            .filter(|entry| entry.ram().is_none())
        {
            marks.push(entry.mark());
        }
        for handed in &self.handed_off_chains {
            if !handed.in_flight.is_empty()
                && let Some(entry) = store.get(handed.id).filter(|entry| entry.ram().is_none())
                && !marks.contains(&entry.mark())
            {
                marks.push(entry.mark());
            }
        }
        if marks.is_empty() {
            return 0;
        }
        adapter
            .map(|adapter| adapter.freed_by_marks(&marks).into_iter().sum())
            .unwrap_or(0)
    }

    /// What the RAM copies whose copies ahead are in flight free once those
    /// land (Splash `Cache::copyingAheadBytes`).
    pub(crate) fn copying_ahead_bytes(&self, store: &HybridStateStore<C::State>) -> u64 {
        self.pending
            .as_ref()
            .and_then(|write| store.get(write.id))
            .filter(|entry| entry.ram().is_some())
            .map_or(0, Entry::state_bytes)
    }

    /// Splash `Cache::persist` with `StateCache::persist`: a copy ahead of
    /// `id`'s RAM copy and its chain. When `head` is true, a persistent prompt
    /// head stays needed even after deeper ordinary turns supersede it.
    pub fn persist(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        kv: Option<&KvPoolHandle>,
        id: EntryId,
        head: bool,
        ctx: C::EncodeCtx<'_>,
    ) -> PersistStep {
        self.persist_with_chain_cap(store, kv, id, head, ctx, None)
    }

    pub(crate) fn persist_with_chain_cap(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        kv: Option<&KvPoolHandle>,
        id: EntryId,
        head: bool,
        ctx: C::EncodeCtx<'_>,
        chain_cap_override: Option<usize>,
    ) -> PersistStep {
        let mut result = PersistStep {
            status: PersistStatus::Refused,
            staged: false,
            resync: false,
            chain_enqueued: 0,
            invalidations: 0,
            offload_failures: 0,
        };
        let settle = |engine: &mut Self, mut res: PersistStep, status: PersistStatus| {
            if engine.chain.as_ref().is_some_and(|cursor| cursor.id == id) {
                engine.chain = None;
            }
            if status != PersistStatus::Durable {
                engine.cancel_handed_off_for(id);
            }
            res.status = status;
            res
        };
        let needed = if head {
            store.get(id).is_some_and(|entry| !entry.checkpoint())
        } else {
            newest_point(store, id)
        };
        if !needed {
            return settle(self, result, PersistStatus::Unneeded);
        }
        if !self.writable() {
            return settle(self, result, PersistStatus::Refused);
        }
        let room = self.persist_room();
        let Some(entry) = store.get(id) else {
            return settle(self, result, PersistStatus::Unneeded);
        };
        if !self.point_fits(entry, room) {
            return settle(self, result, PersistStatus::Refused);
        }
        let now = Instant::now();
        let yields = store.entries().any(|other| {
            other.id() != id
                && other.ram().is_none()
                && other.disk().is_some_and(|copy| copy.chain_owed)
                && !self.verify_backed_off(other.id(), now)
        });
        if entry.disk().is_none() {
            if yields || self.writing() {
                result.status = PersistStatus::Busy;
                return result;
            }
            match self.stage(store, id, room, true, ctx) {
                Staged::Started => {
                    result.staged = true;
                    result.resync = true;
                }
                Staged::Busy => {
                    result.status = PersistStatus::Busy;
                    return result;
                }
                Staged::Refused => return settle(self, result, PersistStatus::Refused),
            }
        }
        let Some(mut copy) = store.get(id).and_then(|entry| entry.disk().copied()) else {
            return settle(self, result, PersistStatus::Refused);
        };
        if !copy.chain_owed {
            if !copy.landed {
                result.status = PersistStatus::Started;
                return result;
            }
            if self.has_active_relabel(id) {
                self.step_relabel(store);
                if self.has_active_relabel(id) {
                    result.status = PersistStatus::Started;
                    return result;
                }
            }
            if self.has_deferred_or_exhausted_relabel(id) {
                return settle(self, result, PersistStatus::Refused);
            }
            let Some((checks, fragment)) = store
                .get(id)
                .map(|entry| anchor_check_keys(&self.tier, entry, copy.key))
            else {
                return settle(self, result, PersistStatus::Unneeded);
            };
            let outcome = self.tier.manager.verify_live_and_touch(&checks);
            if outcome.is_live() {
                self.verify_backoff.remove(&id);
                return settle(self, result, PersistStatus::Durable);
            }
            let state_or_fragment_missing = outcome.missing.contains(&copy.key)
                || fragment.is_some_and(|frag| outcome.missing.contains(&frag));
            if state_or_fragment_missing {
                self.verify_backoff.remove(&id);
                drop_disk_copy(store, &self.tier, id);
                result.invalidations += 1;
                result.resync = true;
                return settle(self, result, PersistStatus::Refused);
            }
            if !outcome.unverified.is_empty() {
                // Transient stat/I/O error (e.g. `PermissionDenied`, `EIO`):
                // never report `Durable` and NEVER call `drop_disk_copy`; keep
                // the committed disk copy intact, mark `chain_owed = true`, and
                // schedule `verify_backoff` so idle wakeups recheck the anchor
                // once the transient error clears (even if `WriteBehind` drops
                // this point on `Refused`).
                if let Some(disk_copy) = store.disk_mut(id) {
                    disk_copy.chain_owed = true;
                }
                self.verify_backoff
                    .insert(id, Instant::now() + self.relabel_retry_backoff);
                result.resync = true;
                result.offload_failures += 1;
                return settle(self, result, PersistStatus::Refused);
            }
            // State blob (and any part-page fragment) is intact, but one or
            // more whole KV blocks disappeared: mark `chain_owed = true` and
            // fall through to `chain_step` so resident blocks are re-uploaded
            // or missing non-resident blocks fail cleanly without ever
            // reporting `Durable`.
            if let Some(disk_copy) = store.disk_mut(id) {
                disk_copy.chain_owed = true;
            }
            copy.chain_owed = true;
            result.resync = true;
        }
        if yields {
            result.status = if copy.landed {
                PersistStatus::Busy
            } else {
                PersistStatus::Started
            };
            return result;
        }
        if self.chain.as_ref().is_none_or(|cursor| cursor.id != id)
            && let Some(entry) = store.get(id)
        {
            // Acquire the replacement cursor's hold BEFORE releasing/dropping
            // the old cursor so shared prefix blocks stay continuously pinned.
            let next = self.new_chain_cursor(id, entry, copy.key, room);
            // Benign handoff in `WriteBehind`: when switching cursors from a
            // healthy entry whose state blob is already landed and still owes
            // its KV chain (and NOT preempted by a disk-only reclaim), release
            // the old cursor's eviction hold and move its in-flight tracking
            // and guard into `handed_off_chains`. That keeps the old cursor's
            // already-enqueued KV blocks alive on the writer while keeping them
            // cancellable on discard/erase/strip/reclaim/drop and attributable
            // on block failure.
            let hand_off_old = entry.ram().is_some()
                && self.chain.as_ref().is_some_and(|old| {
                    !old.in_flight.is_empty()
                        && !self.verify_backed_off(old.id, now)
                        && store
                            .get(old.id)
                            .and_then(|e| e.disk())
                            .is_some_and(|d| d.landed && d.chain_owed)
                });
            if hand_off_old && let Some(old) = self.chain.as_mut() {
                old.guard.release_hold();
                let in_flight = std::mem::take(&mut old.in_flight);
                self.handed_off_chains.push(HandedOffChain {
                    id: old.id,
                    chain_id: old.chain_id,
                    in_flight,
                    guard: Arc::clone(&old.guard),
                });
            }
            self.chain = Some(next);
        }
        let step = match kv {
            Some(kv) => {
                let cap = chain_cap_override.or(C::MAX_CHAIN_CAPTURES_PER_TICK);
                self.chain_step_with_cap(store, kv, Instant::now(), cap)
            }
            None => EngineChainStep::default(),
        };
        result.chain_enqueued = step.step.enqueued;
        result.invalidations += step.invalidations;
        result.offload_failures += step.offload_failures;
        result.resync |= step.step.failed || step.step.landed_all;
        result.status = if step.step.failed || step.deferred_unverified {
            PersistStatus::Refused
        } else if step.step.landed_all {
            self.step_relabel(store);
            if self.has_active_relabel(id) {
                PersistStatus::Started
            } else if self.has_deferred_or_exhausted_relabel(id) {
                PersistStatus::Refused
            } else {
                PersistStatus::Durable
            }
        } else {
            PersistStatus::Started
        };
        result
    }

    /// Splash `QwenCompositeState::canSnapshotToDisk`: the tier takes writes,
    /// the staging buffer is free, and no off-thread relabel occupies the state
    /// lane.
    pub(crate) fn can_snapshot_to_disk(&self) -> bool {
        self.writable() && self.staging.is_some() && self.pending_relabel.is_none()
    }

    /// Waits up to 50 ms, and never past `deadline`, for the writer's next
    /// landing (state/block write or off-thread relabel), and leaves it on the
    /// channel for the next poll. False once `deadline` passed.
    pub fn await_landing(&self, deadline: Instant) -> bool {
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        if self.pending_relabel.is_some() {
            if let Ok(landing) = self.relabel_rx.try_recv() {
                let _ = self.relabel_tx.send(landing);
                return true;
            }
            if self.pending.is_none() && self.chain.is_none() && self.handed_off_chains.is_empty() {
                if let Ok(landing) = self
                    .relabel_rx
                    .recv_timeout((deadline - now).min(Duration::from_millis(50)))
                {
                    let _ = self.relabel_tx.send(landing);
                }
                return true;
            }
            if let Ok(landing) = self.landed_rx.try_recv() {
                let _ = self.landed_tx.send(landing);
                return true;
            }
            if let Ok(landing) = self
                .relabel_rx
                .recv_timeout((deadline - now).min(Duration::from_millis(5)))
            {
                let _ = self.relabel_tx.send(landing);
            }
            return true;
        }
        if self.pending.is_none()
            && self.chain.is_none()
            && self.handed_off_chains.is_empty()
            && let Some(retry_at) = self.next_discard_cleanup_retry_at()
        {
            if retry_at <= now {
                return true;
            }
            std::thread::sleep(
                (retry_at - now)
                    .min(deadline - now)
                    .min(Duration::from_millis(50)),
            );
            return true;
        }
        if let Ok(landing) = self
            .landed_rx
            .recv_timeout((deadline - now).min(Duration::from_millis(50)))
        {
            let _ = self.landed_tx.send(landing);
        }
        true
    }

    /// Reads `id`'s state object into the single reusable staging buffer and
    /// passes the loaded bytes to `decode`. Caller must have ensured the
    /// staging buffer is free (via [`Self::await_landing`] + poll).
    pub fn read_into_staging<R>(
        &mut self,
        store: &HybridStateStore<C::State>,
        id: EntryId,
        decode: impl FnOnce(&C, &[u64], &Entry<C::State>, DiskCopy, &[u8]) -> Option<R>,
    ) -> Option<R> {
        let entry = store.get(id)?;
        let copy = *entry.disk()?;
        let layout = self.layout(entry.depth())?;
        let mut staging = self.staging.take()?;
        let read = (|| {
            self.tier.manager.load_state(
                copy.key,
                self.tier.state_fingerprint,
                &layout,
                entry.extra_keys(),
                &mut staging,
            )?;
            decode(&self.codec, &self.spans, entry, copy, &staging)
        })();
        self.staging = Some(staging);
        if read.is_some() {
            // `load_state` refreshed LRU (and file mtime) on `copy.key`; also
            // refresh the full KV chain (and part-page fragment, if any) so
            // blocks already hot in GPU RAM — and therefore skipped by the cold
            // KV restore walk — stay hot in SSD LRU alongside the state object.
            self.touch_kv_chain(entry);
        }
        read
    }

    /// Adopts persistent state objects of this engine's layout into an empty
    /// store.
    pub fn adopt_all(&mut self, store: &mut HybridStateStore<C::State>, part_pages: bool) -> u64 {
        if !self.tier.persistent || store.entries().next().is_some() {
            return 0;
        }
        let tier = Arc::clone(&self.tier);
        let spans = &self.spans;
        let codec = &self.codec;
        adopt_states_on(store, &tier, spans, &self.geometry, part_pages, |label| {
            codec.adopt_copy(spans, label)
        })
    }

    /// Splash `StateCache::erase`: `id` leaves with its disk copy.
    pub(crate) fn erase(&mut self, store: &mut HybridStateStore<C::State>, id: EntryId) -> bool {
        self.relabel_wanted.retain(|&wanted| wanted != id);
        self.relabel_retries.remove(&id);
        self.verify_backoff.remove(&id);
        if let Some(relabel) = self.pending_relabel.as_mut().filter(|r| r.id == id) {
            relabel.discarded = true;
            relabel._hold = None;
        }
        self.cancel_chain_for(id);
        if let Some(copy) = store.get(id).and_then(|entry| entry.disk().copied())
            && copy.landed
        {
            self.tier.manager.remove(&copy.key);
        }
        store.remove(id)
    }

    /// Splash `StateCache::discardState`: a state with a RAM copy loses only
    /// its disk copy, any other goes. Returns `true` when the entry existed.
    pub fn discard_state(&mut self, store: &mut HybridStateStore<C::State>, id: EntryId) -> bool {
        if store.get(id).is_none() {
            return false;
        }
        self.relabel_wanted.retain(|&wanted| wanted != id);
        self.relabel_retries.remove(&id);
        self.verify_backoff.remove(&id);
        if let Some(relabel) = self.pending_relabel.as_mut().filter(|r| r.id == id) {
            relabel.discarded = true;
            relabel._hold = None;
        }
        self.cancel_chain_for(id);
        drop_disk_copy(store, &self.tier, id);
        true
    }

    /// Strips every disk copy (dropping disk-only entries) and clears any
    /// active chain cursor after closing a temporary tier.
    pub(crate) fn strip_disk_copies(&mut self, store: &mut HybridStateStore<C::State>) {
        let copies: Vec<EntryId> = store
            .entries()
            .filter(|entry| entry.disk().is_some())
            .map(Entry::id)
            .collect();
        for id in copies {
            store.set_disk(id, None);
            if store.get(id).is_some_and(|entry| entry.ram().is_none()) {
                store.remove(id);
            }
        }
        self.chain = None;
        self.handed_off_chains.clear();
        self.pending_replacement = None;
        self.relabel_wanted.clear();
        self.relabel_retries.clear();
        self.verify_backoff.clear();
        self.pending_discard_cleanups.clear();
        self.discard_cleanup_exhausted = false;
        if let Some(relabel) = self.pending_relabel.as_mut() {
            relabel.discarded = true;
            relabel._hold = None;
            self.tier.manager.remove(&relabel.key);
        }
        if let Some(write) = self.pending.as_mut() {
            write._hold = None;
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_chain_cursor_for_test(
        &mut self,
        id: EntryId,
        keys: Vec<ColdCacheKey>,
        landed: usize,
        room: MakeRoom,
    ) {
        let chain_id = self.alloc_chain_id();
        self.chain = Some(ChainCursor {
            id,
            chain_id,
            keys,
            landed,
            in_flight: HashSet::new(),
            room,
            guard: Arc::new(TrackedChainGuard::new(chain_id, None)),
        });
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_relabel_retry_due_now_for_test(&mut self, id: EntryId) {
        self.relabel_retries.entry(id).and_modify(|(_, after)| {
            *after = Instant::now();
        });
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn clear_verify_backoff_for_test(&mut self, id: EntryId) {
        self.verify_backoff.remove(&id);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_verify_backoff_for_test(&mut self, id: EntryId, at: Instant) {
        self.verify_backoff.insert(id, at);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::expect_used)]
    pub fn inject_pending_relabel_landing_for_test(
        &mut self,
        id: EntryId,
        landed: mlx_paged_attn::StateRelabelLanded,
    ) {
        self.pending_relabel = Some(PendingRelabel {
            id,
            key: landed.key,
            _hold: None,
            discarded: false,
        });
        self.relabel_tx
            .send(landed)
            .expect("send failed relabel landing");
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::unwrap_used)]
    pub fn mark_pending_relabel_discarded_for_test(&mut self) {
        self.pending_relabel.as_mut().unwrap().discarded = true;
    }
}

// ---------------------------------------------------------------------------
// Governor-clocked write-behind scheduler (Splash `WriteBehind`).
// ---------------------------------------------------------------------------

/// Splash `WriteBehind::kDelayMilliseconds`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const DELAY_SECONDS: f64 = 10.0;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const DELAY_SECONDS: f64 = 10.0;

/// Splash `WriteBehind::kMinimumTokens`: a shorter point recomputes faster
/// than its state writes.
#[cfg(not(any(test, feature = "test-hooks")))]
pub(crate) const MINIMUM_TOKENS: u32 = 2048;
#[cfg(all(test, not(feature = "test-hooks")))]
pub(crate) const MINIMUM_TOKENS: u32 = 32;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MINIMUM_TOKENS: u32 = 32;

#[derive(Clone, Copy, Debug)]
struct Point {
    id: EntryId,
    due: f64,
    head: bool,
}

impl WriteBehind {
    pub fn new(persistent: bool) -> Self {
        Self {
            copying: persistent,
            ..Self::default()
        }
    }

    pub fn snapshot(&self) -> WriteBehindSnapshot {
        WriteBehindSnapshot {
            waiting: u32::try_from(self.waiting.len()).unwrap_or(u32::MAX),
            ..self.counters
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn stopped(&self) -> Stop {
        self.stopped
    }

    /// Counts a step that settled its point; false while it is in progress.
    pub(crate) fn settle(&mut self, status: PersistStatus) -> bool {
        match status {
            PersistStatus::Durable => self.counters.durable += 1,
            PersistStatus::Unneeded => self.counters.unneeded += 1,
            PersistStatus::Refused => self.counters.refused += 1,
            PersistStatus::Started | PersistStatus::Busy => return false,
        }
        true
    }

    /// Splash `WriteBehind::nextWakeup`: when a step next has work no
    /// landing wakes the model for, the next point not in use falling due.
    pub fn next_wakeup<S: StateBytes>(
        &self,
        store: &HybridStateStore<S>,
        persistent: bool,
    ) -> Option<f64> {
        if !self.copying || matches!(self.stopped, Stop::ClaimWaiting | Stop::Covered) {
            return None;
        }
        let stalled = self.stopped == Stop::Stalled;
        self.waiting
            .iter()
            .find(|point| !point_in_use(store, persistent, point.id))
            .and_then(|point| (!stalled).then_some(point.due))
    }

    /// Earliest waiting point not currently in use, regardless of `Stop::Stalled`
    /// (so throttled CUDA active ticks still observe due work waiting to start or settle).
    pub(crate) fn next_due_entry<S: StateBytes>(
        &self,
        store: &HybridStateStore<S>,
        persistent: bool,
    ) -> Option<(EntryId, f64)> {
        self.waiting
            .iter()
            .find(|point| !point_in_use(store, persistent, point.id))
            .map(|point| (point.id, point.due))
    }

    /// Whether `step` needs to run to enable `copying` or clear a prior
    /// `Stop::ClaimWaiting` / `Stop::Covered` so `next_wakeup` arms for queued
    /// points even before the earliest point falls due.
    pub(crate) fn needs_step_to_arm_wakeup<S: StateBytes>(
        &self,
        store: &HybridStateStore<S>,
        persistent: bool,
        demand_bytes: u64,
    ) -> bool {
        if !(persistent || demand_bytes > 0) {
            return false;
        }
        let needs_state_refresh = !self.copying
            || self.stopped == Stop::ClaimWaiting
            || (!persistent && self.stopped == Stop::Covered && demand_bytes > self.demand_bytes);
        needs_state_refresh
            && self
                .waiting
                .iter()
                .any(|point| !point_in_use(store, persistent, point.id))
    }

    /// Splash `WriteBehind::published`: queues an ordinary point published or
    /// reused `tokens` deep at `now`. Persistent prompt heads (`head && persistent`)
    /// are queued even below `MINIMUM_TOKENS` and survive superseding turns.
    #[allow(clippy::too_many_arguments)]
    pub fn record_published<S: StateBytes>(
        &mut self,
        store: &HybridStateStore<S>,
        writable: bool,
        persistent: bool,
        id: EntryId,
        tokens: u32,
        now: f64,
        head: bool,
    ) {
        let head = head && persistent;
        if !writable
            || (tokens < MINIMUM_TOKENS && !head)
            || store.get(id).is_none_or(|entry| entry.checkpoint())
        {
            return;
        }
        if let Some(existing) = self.waiting.iter_mut().find(|point| point.id == id) {
            if head {
                existing.head = true;
            }
            return;
        }
        self.copying = persistent || self.demand_bytes != 0;
        if !self.copying {
            let mut unneeded = 0;
            self.waiting.retain(|point| {
                let keep = point.head || newest_point(store, point.id);
                unneeded += u64::from(!keep);
                keep
            });
            self.counters.unneeded += unneeded;
        }
        self.waiting.push_back(Point {
            id,
            due: now + DELAY_SECONDS,
            head,
        });
    }

    /// Splash `WriteBehind::run`: steps the points due at `now` and not in
    /// use, in publication order, unless a claim waits for memory on its way
    /// back.
    #[allow(clippy::too_many_arguments)]
    pub fn step<Ctx>(
        &mut self,
        ctx: &mut Ctx,
        now: f64,
        demand_bytes: u64,
        claim_waiting: bool,
        persistent: bool,
        is_in_use: impl Fn(&Ctx, EntryId) -> bool,
        is_demanded: impl Fn(&Ctx, u64) -> bool,
        mut persist: impl FnMut(&mut Ctx, EntryId, bool) -> PersistStatus,
    ) -> bool {
        self.demand_bytes = demand_bytes;
        self.copying = persistent || demand_bytes != 0;
        self.stopped = Stop::None;
        if !self.copying {
            return false;
        }
        if claim_waiting {
            self.stopped = Stop::ClaimWaiting;
            return false;
        }
        let mut settled = false;
        let mut index = 0;
        while let Some(point) = self.waiting.get(index).copied() {
            if point.due > now {
                break;
            }
            if is_in_use(ctx, point.id) {
                index += 1;
                continue;
            }
            if !persistent && !is_demanded(ctx, self.demand_bytes) {
                self.stopped = Stop::Covered;
                break;
            }
            if !self.settle(persist(ctx, point.id, point.head)) {
                self.stopped = Stop::Stalled;
                break;
            }
            self.waiting.remove(index);
            settled = true;
        }
        settled
    }

    /// Splash `WriteBehind::flush` at a clean stop: copies every waiting
    /// point, newest first, until each is durable or given up.
    pub(crate) fn flush<Ctx>(
        &mut self,
        ctx: &mut Ctx,
        mut persist: impl FnMut(&mut Ctx, EntryId, bool) -> PersistStatus,
    ) -> bool {
        loop {
            let Some(point) = self.waiting.back().copied() else {
                return true;
            };
            if !self.settle(persist(ctx, point.id, point.head)) {
                return false;
            }
            self.waiting.pop_back();
        }
    }
}

/// A temporary tier's point whose turn has not ended.
pub(crate) fn point_in_use<S: StateBytes>(
    store: &HybridStateStore<S>,
    persistent: bool,
    id: EntryId,
) -> bool {
    !persistent
        && store
            .get(id)
            .is_some_and(|entry| store.in_use(entry.mark()))
}
