//! Shared Parker-thread prefix disk tier (`PrefixDisk<C>`, `Parker`, `Slot`,
//! `Wake`, `Closer`, `DiskTelemetry`, `Blocks`, `PoolBlocks`) for Pattern B
//! families (`qwen4_exp` and `hy_v4_flash`).
//!
//! ```text
//! model thread ─► host copies of blocks and segments ─► Slot.items (≤ QUEUE_BYTES)
//! parker       ─► offers them to the writer one at a time, measures the cache root
//!                 after a state write, drains once per plan, wakes the model thread
//!                 when the plan is due
//! closer       ─► any thread: the model thread writes the waiting states, the parker
//!                 hands over the copies, the tier drains and closes
//! ```
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use mlx_paged_attn::{
    BlockAllocator, ColdCacheBlock, ColdCacheFingerprint, ColdCacheKey, ColdCacheLayout,
    ColdCacheManager, ColdGroup, ColdLayerBlock, ColdObject, ColdOfferOutcome, ColdSidecar,
    ColdStateLayout, ColdStateObject, EnqueueRefused, Landed, LayerKVPool, MakeRoom, PhysicalBlock,
    state_object_bytes,
};
use napi::{Error, Result};

use crate::disk_tier::binary_codec::{
    draft_segment_key, segment_sidecar_fits, segment_sidecar_layout,
};
use crate::disk_tier::state_disk::{adopt_states, label_of, lineage_keys};
use crate::disk_tier::store::{DiskCopy, Entry, EntryId, HybridStateStore, Lineage, StateBytes};
use crate::disk_tier::{DiskTier, TierHandle};
use crate::transformer::paged_kv_cache_adapter::{
    ColdContextBacking, ColdTierContext, PagedKVCacheAdapter, SeqId,
};

/// Splash `WriteBehind` hands a point over this long after publication.
pub const DELAY: Duration = Duration::from_secs(10);
/// Splash `WriteBehind::kMinimumTokens`: a shorter lineage prefills again
/// faster than its state is written and read back.
pub const MINIMUM_ROWS: usize = 2048;
/// A temporary tier copies while memory dropped a state this recently
/// (Splash `kCopyDemandSeconds`).
pub const DEMAND_WINDOW: Duration = Duration::from_secs(60);
/// A written state whose chain nothing can add to any more is dropped this
/// long after.
pub const GIVE_UP: Duration = Duration::from_secs(10);
/// The wait for a writer slot of one object on the parker thread (an object
/// that finds none stays first in line), for the staging buffer before a
/// read, and what a dispose gives the waiting states.
pub const SLOT_WAIT: Duration = Duration::from_secs(2);
/// The model thread's disk pass copies blocks out at most this often: a copy
/// waits for the GPU.
pub const STEP_TOP_UP: Duration = Duration::from_millis(250);
/// Host copies of blocks and segments waiting for the writer.
pub const QUEUE_BYTES: u64 = 128 << 20;
/// Maximum `PhysicalBlock`s pinned in the parker queue at once for
/// off-model-thread `StorageModeShared` reads, bounding KV-pool pressure.
pub const MAX_PINNED_BLOCKS: usize = 64;
/// Base synthetic [`SeqId`] reserved for parked closed writeback cursors and
/// overflow repair cursors.
const SYNTH_SEQ_BASE: SeqId = 0x8000_0000;
/// Maximum number of parked closed writeback cursors retained while waiting
/// for SSD writeback to drain.
pub const MAX_PARKED_CLOSED_CURSORS: usize = 8;
/// Maximum uncopied draft segment bytes retained across all parked closed
/// writeback cursors before evicting the oldest parked cursors.
pub const MAX_PARKED_CURSOR_SEGMENT_BYTES: u64 = 32 << 20;
/// Conservative fallback per-segment byte estimate when a codec does not
/// report [`PrefixCodec::segment_bytes_hint`].
const DEFAULT_SEGMENT_BYTES_ESTIMATE: u64 = 64 << 10;

/// Extract up to two token-deterministic, block-aligned structural prefix
/// anchors (`BP1`, `BP2`) from `tokens`:
///
/// 1. `BP1` (system + tools preamble end): block row before the first
///    `user_open` in `1..scan_end`, kept if `>= MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS`.
/// 2. `BP2` (pre-`<user_query>` end): ONLY when `first_asst` (`asst_open` at
///    `pos > 0`) exists AND at least two `user_open` occurrences exist in
///    `1..scan_end`, block row before the last `user_open` in `1..scan_end`,
///    kept if `>= MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS` and (when `BP1` is
///    kept) `>= row1 + MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS`.
///
/// Because `scan_end` stops at the first `asst_open` (`pos > 0`), once the
/// first assistant opening exists the returned anchors are bit-exact identical
/// across Turn 1, Turn 2, ..., Turn N.
#[cfg(not(feature = "test-hooks"))]
#[cfg_attr(test, allow(dead_code))]
pub(crate) fn structural_prefix_anchors(
    tokens: &[u32],
    asst_open: &[u32],
    user_open: &[u32],
    block_rows: usize,
) -> Vec<usize> {
    structural_prefix_anchors_with_min(
        tokens,
        asst_open,
        user_open,
        block_rows,
        crate::tools::inkling::MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn structural_prefix_anchors(
    tokens: &[u32],
    asst_open: &[u32],
    user_open: &[u32],
    block_rows: usize,
) -> Vec<usize> {
    structural_prefix_anchors_with_min(
        tokens,
        asst_open,
        user_open,
        block_rows,
        crate::tools::inkling::MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS,
    )
}

/// [`structural_prefix_anchors`] with an explicit minimum token threshold
/// (`min_tokens`), for production (`2048`) and unit tests.
pub(crate) fn structural_prefix_anchors_with_min(
    tokens: &[u32],
    asst_open: &[u32],
    user_open: &[u32],
    block_rows: usize,
    min_tokens: usize,
) -> Vec<usize> {
    if user_open.is_empty() || block_rows == 0 || tokens.len() <= min_tokens {
        return Vec::new();
    }
    let first_asst = if asst_open.is_empty() {
        None
    } else {
        (1..tokens.len()).find(|&pos| tokens[pos..].starts_with(asst_open))
    };
    let scan_end = first_asst.unwrap_or(tokens.len());
    let mut user_positions = Vec::new();
    let mut at = 1usize;
    while at + user_open.len() <= scan_end {
        if tokens[at..scan_end].starts_with(user_open) {
            user_positions.push(at);
            at += user_open.len();
        } else {
            at += 1;
        }
    }
    let Some(&first_user) = user_positions.first() else {
        return Vec::new();
    };
    let mut anchors = Vec::with_capacity(2);
    let row1 = first_user - first_user % block_rows;
    if row1 > 0 && row1 >= min_tokens {
        anchors.push(row1);
    }
    if first_asst.is_some()
        && user_positions.len() >= 2
        && let Some(&last_user) = user_positions.last()
    {
        let row2 = last_user - last_user % block_rows;
        let spaced = anchors
            .first()
            .is_none_or(|&r1| row2 > r1 && row2 >= r1.saturating_add(min_tokens));
        if row2 > 0 && row2 >= min_tokens && spaced {
            anchors.push(row2);
        }
    }
    anchors
}

/// Counters of a prefix disk tier.
#[derive(Default)]
pub struct DiskTelemetry {
    /// 0 off, 1 persistent, 2 temporary.
    pub disk_enabled: AtomicU64,
    /// States waiting for their write, the one in flight included.
    pub waiting: AtomicU64,
    /// States written whose whole chain is on disk.
    pub durable: AtomicU64,
    /// Waiting states not written: their conversation went on, or they are
    /// gone.
    pub unneeded: AtomicU64,
    /// States not written or dropped (chain incomplete, room, encoding, a
    /// failed write, a closed tier), and copies the writer refused.
    pub refused: AtomicU64,
    pub disk_restored: AtomicU64,
    /// States a persistent tier took back at load, on disk only.
    pub adopted: AtomicU64,
    /// States on disk removed because their chain was not.
    pub dropped_chain: AtomicU64,
    /// Blocks and segments copied out and not handed to the writer yet.
    pub owed: AtomicU64,
    pub state_bytes_written: AtomicU64,
}

impl DiskTelemetry {
    pub fn bump(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// The tier as a turn's row reports it: 0 off, 1 persistent, 2
    /// temporary; off once `tier` takes no write any more.
    pub(crate) fn mode(&self, tier: &TierHandle) -> u64 {
        match self.disk_enabled.load(Ordering::Relaxed) {
            mode if tier.is_open() => mode,
            _ => 0,
        }
    }
}

pub fn object_bytes(object: &ColdObject) -> u64 {
    match object {
        ColdObject::Block(block) => block
            .layers
            .iter()
            .map(|layer| (layer.keys.len() + layer.values.len()) as u64)
            .sum(),
        ColdObject::Sidecar(sidecar) => sidecar.tensors.iter().map(|t| t.len() as u64).sum(),
    }
}

/// What the model thread last left for the disk to do.
#[derive(Clone, Copy, Default)]
pub struct Plan {
    /// Bumped when the plan changes, new work is queued, or a prior wake was consumed.
    pub epoch: u64,
    /// When the next waiting point or stuck chain is due.
    pub next_due: Option<Instant>,
    /// A chain is owed: blocks to copy, or a written state whose chain is
    /// not whole yet.
    pub owing: bool,
    /// The model thread's next pass that may copy.
    pub next_step: Option<Instant>,
    /// The model thread asked to be woken at this instant even with no disk
    /// work (Qwen4's idle prefix demotion). None when no such wake is armed.
    pub wake_at: Option<Instant>,
}

/// RAII logical pin (`incref`) on one [`PhysicalBlock`] handed to the parker
/// thread for off-model-thread `StorageModeShared` reads. Dropping releases
/// the pin via `BlockAllocator::free_at(block, Some(0))` so hot-cache LRU
/// recency is untouched while blocks evicted by `purge_prefix_cache` still
/// return cleanly to `free_blocks`.
pub struct PinnedPoolBlock {
    block: Option<Arc<PhysicalBlock>>,
    allocator: Arc<Mutex<BlockAllocator>>,
}

impl PinnedPoolBlock {
    fn block_id(&self) -> Option<u32> {
        self.block.as_ref().map(|block| block.block_id)
    }
}

impl Drop for PinnedPoolBlock {
    fn drop(&mut self) {
        if let Some(block) = self.block.take() {
            let mut allocator = self
                .allocator
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            allocator.free_at(block, Some(0));
        }
    }
}

/// Lightweight descriptor produced on the model thread for a
/// `StorageModeShared` KV block so the parker thread copies its bytes via
/// [`LayerKVPool::read_block_all_layers_into`] off the model thread.
pub struct PinnedBlockSource {
    pinned: PinnedPoolBlock,
    pool: Arc<LayerKVPool>,
    layout: ColdCacheLayout,
    bytes: u64,
}

/// Queued shared-memory block read owned by the parker thread until copied and
/// unpinned.
pub struct PinnedBlockJob {
    pinned: PinnedPoolBlock,
    pool: Arc<LayerKVPool>,
    key: ColdCacheKey,
    fingerprint: ColdCacheFingerprint,
    tokens: Vec<u32>,
    layout: ColdCacheLayout,
    bytes: u64,
}

/// Maximum single `ColdCacheManager::offer` wait slice on the parker thread
/// under SSD backpressure so newly queued `ParkerItem::Pinned` blocks are
/// materialized and unpinned promptly instead of holding foreground KV pool
/// blocks across multi-second stalls.
const OFFER_BACKPRESSURE_SLICE: Duration = Duration::from_millis(25);

/// One queued parker work item: either an already-materialized host object
/// (draft sidecar or host block copy), a pinned `StorageModeShared` block
/// descriptor waiting to be copied off the model thread, or an in-place
/// placeholder while the parker copies that pinned block outside `Slot`'s lock.
pub enum ParkerItem {
    Ready(ColdObject),
    Pinned(PinnedBlockJob),
    Copying {
        id: u64,
        key: ColdCacheKey,
        bytes: u64,
    },
}

fn parker_item_bytes(item: &ParkerItem) -> u64 {
    match item {
        ParkerItem::Ready(object) => object_bytes(object),
        ParkerItem::Pinned(job) => job.bytes,
        ParkerItem::Copying { bytes, .. } => *bytes,
    }
}

fn parker_item_object_key(item: &ParkerItem) -> (ColdCacheKey, ColdGroup) {
    match item {
        ParkerItem::Ready(ColdObject::Block(block)) => (block.key, ColdGroup::Kv),
        ParkerItem::Ready(ColdObject::Sidecar(sidecar)) => (sidecar.key, sidecar.layout.group),
        ParkerItem::Pinned(job) => (job.key, ColdGroup::Kv),
        ParkerItem::Copying { key, .. } => (*key, ColdGroup::Kv),
    }
}

/// State-encoding work discovered by [`PrefixDisk::begin_poll_landings`] that
/// the caller completes via [`PrefixDisk::finish_poll_landings`] once any
/// transient codec sidecar maps (e.g. Qwen4 `PackedDraftWindow`s) are prepared.
pub(crate) enum PollLandingsEncode {
    CloseFlush { deadline: Instant },
    DuePoints { now: Instant },
}

/// Eagerly materialize the first queued `ParkerItem::Pinned` item into an
/// owned host `ParkerItem::Ready` copy (releasing `Slot`'s lock around the
/// host memcpy and immediately dropping its `PinnedPoolBlock`). Returns
/// `(reacquired_slot, materialized_one)`.
fn materialize_next_pinned<'a>(
    parker: &'a Parker,
    mut slot: MutexGuard<'a, Slot>,
    telemetry: &DiskTelemetry,
    read_scratch: &mut Vec<u8>,
) -> (MutexGuard<'a, Slot>, bool) {
    if slot.pinned_blocks == 0 {
        return (slot, false);
    }
    let Some(pos) = slot
        .items
        .iter()
        .position(|item| matches!(item, ParkerItem::Pinned(_)))
    else {
        return (slot, false);
    };
    slot.copy_seq = slot.copy_seq.wrapping_add(1);
    let copy_id = slot.copy_seq;
    let placeholder = match slot.items.get(pos) {
        Some(ParkerItem::Pinned(job)) => Some((job.key, job.bytes)),
        _ => None,
    };
    let Some((copy_key, placeholder_bytes)) = placeholder else {
        return (slot, false);
    };
    let taken = slot.items.get_mut(pos).map(|entry| {
        std::mem::replace(
            entry,
            ParkerItem::Copying {
                id: copy_id,
                key: copy_key,
                bytes: placeholder_bytes,
            },
        )
    });
    let Some(ParkerItem::Pinned(job)) = taken else {
        return (slot, false);
    };
    let bytes = job.bytes;
    drop(slot);
    let copied = materialize_pinned_job(job, read_scratch);
    let mut slot = parker.lock();
    if let Some(cur_pos) = slot
        .items
        .iter()
        .position(|item| matches!(item, ParkerItem::Copying { id, .. } if *id == copy_id))
    {
        slot.pinned_blocks = slot.pinned_blocks.saturating_sub(1);
        match copied {
            Some(object) => {
                if let Some(slot_entry) = slot.items.get_mut(cur_pos) {
                    *slot_entry = ParkerItem::Ready(object);
                }
            }
            None => {
                let _ = slot.items.remove(cur_pos);
                slot.item_bytes = slot.item_bytes.saturating_sub(bytes);
                telemetry.owed.fetch_sub(1, Ordering::Relaxed);
                DiskTelemetry::bump(&telemetry.refused);
            }
        }
    }
    (slot, true)
}

/// Drain the cold writer up to `deadline` by submitting AT MOST ONE
/// [`mlx_paged_attn::DrainBarrier`] and waiting on it in
/// `<= OFFER_BACKPRESSURE_SLICE` increments, eagerly materializing & unpinning
/// any newly queued `ParkerItem::Pinned` blocks between slices so a slow drain
/// neither queues orphan barriers nor holds foreground KV pool blocks pinned.
fn drain_sliced_unpinning(
    parker: &Parker,
    manager: &ColdCacheManager,
    telemetry: &DiskTelemetry,
    deadline: Instant,
    read_scratch: &mut Vec<u8>,
) -> bool {
    let drain_pinned = |read_scratch: &mut Vec<u8>| -> bool {
        let mut slot = parker.lock();
        if slot.stop {
            return true;
        }
        loop {
            let (next_slot, did_one) =
                materialize_next_pinned(parker, slot, telemetry, read_scratch);
            slot = next_slot;
            if !did_one {
                return false;
            }
        }
    };

    // Phase 1: admit ONE barrier onto the writer lane (slicing admission only
    // if the channel itself is full).
    let barrier = loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        let slice = remaining.min(OFFER_BACKPRESSURE_SLICE);
        if let Some(barrier) = manager.begin_drain(slice) {
            break barrier;
        }
        if drain_pinned(read_scratch) {
            return false;
        }
    };

    // Phase 2: wait for that single barrier in short slices, unpinning newly
    // queued `Pinned` items between slices without enqueueing any new barrier.
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        let slice = remaining.min(OFFER_BACKPRESSURE_SLICE);
        if barrier.wait_timeout(slice).is_some() {
            return true;
        }
        if drain_pinned(read_scratch) {
            return false;
        }
    }
}

fn materialize_pinned_job(job: PinnedBlockJob, read_scratch: &mut Vec<u8>) -> Option<ColdObject> {
    let copied = match job.pinned.block_id() {
        Some(block_id) => {
            let k = job.layout.key_bytes_per_layer;
            let v = job.layout.value_bytes_per_layer;
            let num_layers = job.layout.num_layers as usize;
            match k.checked_add(v).and_then(|s| s.checked_mul(num_layers)) {
                Some(total_len) if k > 0 || v > 0 => {
                    read_scratch.resize(total_len, 0);
                    job.pool
                        .read_block_all_layers_into(block_id, read_scratch)
                        .ok()
                        .map(|()| {
                            let stride = k + v;
                            let layers = read_scratch
                                .chunks_exact(stride)
                                .map(|chunk| ColdLayerBlock {
                                    keys: chunk[..k].to_vec(),
                                    values: chunk[k..].to_vec(),
                                })
                                .collect();
                            ColdObject::Block(ColdCacheBlock {
                                key: job.key,
                                fingerprint: job.fingerprint,
                                tokens: job.tokens,
                                layout: job.layout,
                                layers,
                            })
                        })
                }
                _ => None,
            }
        }
        None => None,
    };
    // Always drop/decref the physical block right after the host memcpy so no
    // downstream SSD backpressure can keep foreground KV pool blocks pinned.
    drop(job.pinned);
    copied
}

#[derive(Default)]
pub struct Slot {
    /// Block copies, pinned shared-block descriptors, and draft segments,
    /// first in line first.
    pub items: VecDeque<ParkerItem>,
    pub item_bytes: u64,
    /// Object `(key, group)` currently popped from `items` and being
    /// materialized or offered to `ColdCacheManager::offer_tracked` outside
    /// `Slot`'s lock.
    offering_block: Option<(ColdCacheKey, ColdGroup)>,
    /// Objects accepted by `ColdCacheManager::offer_tracked` as
    /// `(key, group, writer_seq)` that have not yet been retired past
    /// `ColdCacheManager::block_writer_completed_seq()`.
    offered_blocks: VecDeque<(ColdCacheKey, ColdGroup, u64)>,
    /// Live `PhysicalBlock` pins currently held by queued or in-flight
    /// `ParkerItem::Pinned` jobs.
    pinned_blocks: usize,
    /// Monotonic id for in-place `ParkerItem::Copying` placeholders.
    copy_seq: u64,
    flush: u64,
    flushed: u64,
    flush_until: Option<Instant>,
    /// Active [`PrefixDisk::flush_points`] top-up scopes; while non-zero the
    /// parker ignores `read_waiters > 0` so bounded-queue headroom opens up
    /// before [`Parker::flush`] runs.
    flushing_points: u32,
    pub stop: bool,
    pub plan: Plan,
    /// A close asks the model thread to write the waiting states by then.
    pub closing: Option<Instant>,
    /// The model thread's flush of the waiting states ended: true when no
    /// state waited any more and every copy and write it handed landed.
    pub points_flushed: Option<bool>,
    /// A state write went out: the parker measures the cache root.
    pub measure: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    pub measured: u64,
    /// The plan epoch whose wake went out.
    woke: u64,
    /// The idle-wakeup instant that has already woken the model thread, so a
    /// long-lived plan epoch cannot fire it twice.
    idle_woke: Option<Instant>,
    /// The plan epoch for which the writer was drained.
    drained_epoch: u64,
    /// Monotonic count of objects accepted by `ColdCacheManager` (`offer` or
    /// `enqueue_state`). Paired with `drained_gen` so `drain_sliced_unpinning`
    /// never submits redundant barriers when nothing new entered the writer.
    submitted_gen: u64,
    /// Latest `submitted_gen` confirmed flushed by a completed barrier drain.
    drained_gen: u64,
    /// `submitted_gen` at the last plan-driven drain attempt, preventing tight
    /// re-drain loops after a `SLOT_WAIT` timeout until the next plan epoch.
    last_drain_attempt_gen: u64,
    /// Whether `PrefixDisk::owed` is currently non-empty (at least one written
    /// or on-tier state is waiting for its chain to settle on disk).
    states_owed: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    pub drain_runs: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    pub hold: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    pub slot_wait: Option<Duration>,
}

impl Slot {
    fn slot_wait(&self) -> Duration {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(wait) = self.slot_wait {
            return wait;
        }
        SLOT_WAIT
    }

    fn prune_offered_blocks(&mut self, completed_seq: u64) {
        while self
            .offered_blocks
            .front()
            .is_some_and(|&(_, _, writer_seq)| writer_seq <= completed_seq)
        {
            self.offered_blocks.pop_front();
        }
    }
}

pub struct Parker {
    slot: Mutex<Slot>,
    pub wake: Condvar,
    pub done: Condvar,
}

impl Parker {
    pub fn new() -> Self {
        Self {
            slot: Mutex::new(Slot::default()),
            wake: Condvar::new(),
            done: Condvar::new(),
        }
    }

    pub fn lock(&self) -> MutexGuard<'_, Slot> {
        self.slot
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Puts the parker into flush mode before [`PrefixDisk::flush_points`]
    /// tops up the bounded queue, waking a parker paused on `read_waiters > 0`.
    /// Dropping the returned guard restores normal read-waiter pausing.
    pub(crate) fn begin_flush(self: &Arc<Self>) -> FlushGuard {
        let mut slot = self.lock();
        slot.flushing_points = slot.flushing_points.saturating_add(1);
        self.wake.notify_all();
        FlushGuard {
            parker: Arc::clone(self),
        }
    }

    /// Hands every queued copy to the writer and waits until the writer is
    /// past them, until `deadline`. False when a copy was not handed over by
    /// then or the thread stopped first.
    pub fn flush(&self, deadline: Instant) -> bool {
        let mut slot = self.lock();
        slot.flush += 1;
        let target = slot.flush;
        slot.flush_until = Some(deadline);
        self.wake.notify_all();
        while slot.flushed < target && !slot.stop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            slot = self
                .done
                .wait_timeout(slot, left)
                .map(|(guard, _)| guard)
                .unwrap_or_else(|poison| poison.into_inner().0);
        }
        slot.flushed >= target && slot.items.is_empty() && slot.offered_blocks.is_empty()
    }
}

impl Default for Parker {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII guard returned by [`Parker::begin_flush`]; decrements
/// `Slot::flushing_points` on drop so non-shutdown callers restore read-waiter
/// pausing cleanly.
pub(crate) struct FlushGuard {
    parker: Arc<Parker>,
}

impl Drop for FlushGuard {
    fn drop(&mut self) {
        let mut slot = self.parker.lock();
        slot.flushing_points = slot.flushing_points.saturating_sub(1);
    }
}

mod read_wait {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::Parker;

    /// RAII guard held while an async SSD restore is actively reading from disk.
    /// While any guard is live, background write-behind (`due_points`, `top_up`,
    /// and the parker worker) pauses launching new writes to avoid SSD write-vs-read
    /// contention. Dropping the last guard wakes the parker thread.
    pub struct ReadWait {
        pub(super) waiters: Arc<AtomicU32>,
        pub(super) parker: Arc<Parker>,
    }

    impl Drop for ReadWait {
        fn drop(&mut self) {
            if self.waiters.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _slot = self.parker.lock();
                self.parker.wake.notify_all();
            }
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use read_wait::ReadWait;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use read_wait::ReadWait;

/// Hands the queued copies to the writer one at a time, and measures the
/// cache root after a state write went out (that can remove another cache's
/// directory: never on the model thread). With no copy left and a chain
/// owed it drains the writer once per plan, then wakes the model thread once
/// per plan, at the earliest when the plan is due and the model thread's
/// next pass may copy.
pub(crate) fn run(
    parker: Arc<Parker>,
    tier: Arc<DiskTier>,
    telemetry: Arc<DiskTelemetry>,
    wake: Arc<Wake>,
    read_waiters: Arc<AtomicU32>,
) {
    let manager = Arc::clone(&tier.manager);
    let mut read_scratch: Vec<u8> = Vec::new();
    let mut slot = parker.lock();
    loop {
        if slot.stop {
            break;
        }
        if std::mem::take(&mut slot.measure) {
            drop(slot);
            tier.measure();
            slot = parker.lock();
            #[cfg(any(test, feature = "test-hooks"))]
            {
                slot.measured += 1;
            }
            continue;
        }
        // Always materialize queued `ParkerItem::Pinned` descriptors into
        // owned host `ParkerItem::Ready` copies FIRST (even while SSD writes
        // are paused by `read_waiters > 0` or backed up in `manager.offer`),
        // dropping every `PinnedPoolBlock` promptly so SSD backpressure or
        // restores never starve foreground KV block allocation.
        if slot.pinned_blocks > 0 {
            let (next_slot, did_one) =
                materialize_next_pinned(&parker, slot, &telemetry, &mut read_scratch);
            slot = next_slot;
            if did_one {
                continue;
            }
        }
        slot.prune_offered_blocks(manager.block_writer_completed_seq());
        let now = Instant::now();
        let flushing = slot.flush > slot.flushed;
        let until = slot.flush_until.filter(|_| flushing);
        if until.is_some_and(|until| now >= until) {
            slot.flushed = slot.flush;
            parker.done.notify_all();
            continue;
        }
        #[cfg(any(test, feature = "test-hooks"))]
        let held = slot.hold;
        #[cfg(not(any(test, feature = "test-hooks")))]
        let held = false;
        let paused = held
            || (!flushing && slot.flushing_points == 0 && read_waiters.load(Ordering::Acquire) > 0);
        if !paused && let Some(item) = slot.items.pop_front() {
            let bytes = parker_item_bytes(&item);
            let obj_key = parker_item_object_key(&item);
            slot.offering_block = Some(obj_key);
            let wait = now + slot.slot_wait().min(OFFER_BACKPRESSURE_SLICE);
            drop(slot);
            let object = match item {
                ParkerItem::Ready(object) => Some(object),
                ParkerItem::Pinned(job) => {
                    let copied = materialize_pinned_job(job, &mut read_scratch);
                    let mut s = parker.lock();
                    s.pinned_blocks = s.pinned_blocks.saturating_sub(1);
                    copied
                }
                ParkerItem::Copying { .. } => None,
            };
            let Some(object) = object else {
                slot = parker.lock();
                slot.offering_block = None;
                slot.item_bytes = slot.item_bytes.saturating_sub(bytes);
                telemetry.owed.fetch_sub(1, Ordering::Relaxed);
                DiskTelemetry::bump(&telemetry.refused);
                continue;
            };
            let deadline = until.map_or(wait, |until| until.min(wait));
            let sent = manager.offer_tracked(object, deadline);
            slot = parker.lock();
            slot.offering_block = None;
            match sent {
                // No writer slot freed: it stays first in line (already
                // materialized on the host, with no GPU block pinned), so the
                // chain keeps no hole.
                Ok(ColdOfferOutcome::Refused(object)) => {
                    slot.items.push_front(ParkerItem::Ready(object));
                }
                Ok(ColdOfferOutcome::Accepted(writer_seq)) => {
                    slot.item_bytes = slot.item_bytes.saturating_sub(bytes);
                    slot.submitted_gen = slot.submitted_gen.wrapping_add(1);
                    let completed_seq = manager.block_writer_completed_seq();
                    slot.prune_offered_blocks(completed_seq);
                    if writer_seq > completed_seq {
                        slot.offered_blocks
                            .push_back((obj_key.0, obj_key.1, writer_seq));
                    }
                    telemetry.owed.fetch_sub(1, Ordering::Relaxed);
                }
                Err(_) => {
                    slot.item_bytes = slot.item_bytes.saturating_sub(bytes);
                    telemetry.owed.fetch_sub(1, Ordering::Relaxed);
                    DiskTelemetry::bump(&telemetry.refused);
                }
            }
            continue;
        }
        if flushing && slot.items.is_empty() && slot.offered_blocks.is_empty() {
            slot.flushed = slot.flush;
            parker.done.notify_all();
        }
        let still_flushing = slot.flush > slot.flushed;
        let plan = slot.plan;
        let need_drain = slot.drained_gen != slot.submitted_gen
            && (slot.last_drain_attempt_gen != slot.submitted_gen
                || slot.drained_epoch != plan.epoch);
        if !still_flushing
            && !paused
            && slot.items.is_empty()
            && plan.owing
            && slot.states_owed
            && need_drain
        {
            slot.drained_epoch = plan.epoch;
            let target_gen = slot.submitted_gen;
            slot.last_drain_attempt_gen = target_gen;
            #[cfg(any(test, feature = "test-hooks"))]
            {
                slot.drain_runs += 1;
            }
            drop(slot);
            let drained = drain_sliced_unpinning(
                &parker,
                &manager,
                &telemetry,
                Instant::now() + SLOT_WAIT,
                &mut read_scratch,
            );
            slot = parker.lock();
            if drained {
                slot.drained_gen = slot.drained_gen.max(target_gen);
                slot.prune_offered_blocks(manager.block_writer_completed_seq());
            }
            continue;
        }
        let mut wait = Duration::from_secs(3600);
        if !slot.offered_blocks.is_empty() {
            if still_flushing {
                wait = wait.min(Duration::from_millis(1));
            } else if !held {
                wait = wait.min(OFFER_BACKPRESSURE_SLICE);
            }
        }
        let disk_at = (if plan.owing { Some(now) } else { plan.next_due })
            .map(|want| plan.next_step.map_or(want, |step| step.max(want)));
        let disk_at = disk_at.filter(|_| slot.woke != plan.epoch);
        let idle_at = plan.wake_at.filter(|at| slot.idle_woke != Some(*at));
        let at = match (disk_at, idle_at) {
            (Some(disk), Some(idle)) => Some(disk.min(idle)),
            (Some(disk), None) => Some(disk),
            (None, Some(idle)) => Some(idle),
            (None, None) => None,
        };
        if let Some(at) = at {
            if now >= at {
                if disk_at.is_some_and(|disk| disk <= at) {
                    slot.woke = plan.epoch;
                }
                if let Some(idle) = idle_at
                    && idle <= at
                {
                    slot.idle_woke = Some(idle);
                }
                drop(slot);
                wake.fire();
                slot = parker.lock();
                continue;
            }
            wait = wait.min(at - now);
        }
        if let Some(until) = until {
            wait = wait.min(until.saturating_duration_since(now));
        }
        slot = parker
            .wake
            .wait_timeout(slot, wait.max(Duration::from_millis(1)))
            .map(|(guard, _)| guard)
            .unwrap_or_else(|poison| poison.into_inner().0);
    }
}

type WakeCall = Arc<dyn Fn() + Send + Sync>;

/// The call that wakes the model thread for its disk work. A load installs
/// a weak command sender: it holds neither the closer nor the tier.
#[derive(Default)]
pub struct Wake {
    call: Mutex<Option<WakeCall>>,
}

impl Wake {
    fn slot(&self) -> MutexGuard<'_, Option<WakeCall>> {
        self.call
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn is_set(&self) -> bool {
        self.slot().is_some()
    }

    pub fn fire(&self) {
        let call = self.slot().clone();
        if let Some(call) = call {
            call();
        }
    }
}

/// Closes the tier from any thread: the model thread writes the waiting
/// states, the parker hands over the queued copies, then the tier drains
/// its writer and takes no write after.
pub struct Closer {
    pub parker: Arc<Parker>,
    pub(crate) tier: Arc<DiskTier>,
    pub telemetry: Arc<DiskTelemetry>,
    pub wake: Arc<Wake>,
    /// A close waits for the model thread's flush of the waiting states.
    pub closing: AtomicBool,
    /// The one close's outcome once it ended; `Some(None)` while it runs.
    outcome: Mutex<Option<Option<bool>>>,
    ended: Condvar,
}

impl Closer {
    pub(crate) fn new(
        parker: Arc<Parker>,
        tier: Arc<DiskTier>,
        telemetry: Arc<DiskTelemetry>,
        wake: Arc<Wake>,
    ) -> Self {
        Self {
            parker,
            tier,
            telemetry,
            wake,
            closing: AtomicBool::new(false),
            outcome: Mutex::new(None),
            ended: Condvar::new(),
        }
    }

    /// The call that wakes the model thread (a weak command sender).
    pub fn set_wake(&self, call: WakeCall) {
        *self.wake.slot() = Some(call);
    }

    /// A persistent tier: the model thread writes the waiting states newest
    /// first, given all of the time but the last second (at most half of
    /// it), then every queued copy goes to the writer and the tier closes,
    /// by `deadline`; false when the drain missed it. A temporary tier
    /// keeps nothing: its writer stops and its directory goes. One close
    /// runs: a call while it runs waits for its outcome until its own
    /// deadline (false when it has none by then), and a later call gets the
    /// same outcome.
    pub fn close(&self, deadline: Instant) -> bool {
        self.once(deadline, true)
    }

    /// [`Self::close`] without the model thread's flush: the model thread
    /// calls it itself.
    pub fn finish(&self, deadline: Instant) -> bool {
        self.once(deadline, false)
    }

    /// Whether a close has already claimed ownership (`outcome` transitioned
    /// from `None` to `Some(...)`), so overlapping-close tests can synchronize
    /// deterministically instead of sleeping for a fixed wall-clock guess.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn is_close_started(&self) -> bool {
        self.outcome
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .is_some()
    }

    fn once(&self, deadline: Instant, ask_model: bool) -> bool {
        {
            let mut outcome = self
                .outcome
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if outcome.is_some() {
                loop {
                    if let Some(Some(landed)) = *outcome {
                        return landed;
                    }
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return false;
                    }
                    outcome = self
                        .ended
                        .wait_timeout(outcome, left)
                        .map(|(guard, _)| guard)
                        .unwrap_or_else(|poison| poison.into_inner().0);
                }
            }
            *outcome = Some(None);
        }
        let mut flushed = true;
        if self.tier.persistent && self.tier.is_open() {
            if ask_model && self.wake.is_set() {
                flushed = self.flush_on_model_thread(deadline);
            } else if !ask_model {
                flushed = self.parker.lock().points_flushed != Some(false);
            }
        }
        if self.tier.persistent {
            flushed &= self.parker.flush(deadline);
        }
        let landed = self.tier.close(deadline) && flushed;
        self.closing.store(false, Ordering::Release);
        self.telemetry.disk_enabled.store(0, Ordering::Relaxed);
        *self
            .outcome
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(Some(landed));
        self.ended.notify_all();
        landed
    }

    /// Wakes the model thread to write its waiting states and waits for it
    /// until the last second of `deadline` (at most half of what is left).
    /// True when its flush left no state waiting and all it handed landed.
    fn flush_on_model_thread(&self, deadline: Instant) -> bool {
        let left = deadline.saturating_duration_since(Instant::now());
        let until = deadline
            .checked_sub((left / 2).min(Duration::from_secs(1)))
            .unwrap_or(deadline);
        {
            let mut slot = self.parker.lock();
            if slot.stop {
                return false;
            }
            slot.closing = Some(until);
            slot.points_flushed = None;
        }
        self.closing.store(true, Ordering::Release);
        self.wake.fire();
        let mut slot = self.parker.lock();
        while slot.points_flushed.is_none() && !slot.stop {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            slot = self
                .parker
                .done
                .wait_timeout(slot, left)
                .map(|(guard, _)| guard)
                .unwrap_or_else(|poison| poison.into_inner().0);
        }
        slot.points_flushed == Some(true)
    }
}

// ---------------------------------------------------------------------------
// Block sources.
// ---------------------------------------------------------------------------

/// Where a lineage's block bytes come from.
pub trait Blocks {
    /// Settles the writes before the first read of a pass; false when the
    /// source cannot be read now.
    fn begin(&mut self, lineage: &[u32]) -> bool;
    /// Block `i` (hot hash `hot`) of the lineage of the last `begin`: every
    /// pool layer's blobs; `None` when the source no longer holds it.
    fn block(&mut self, i: usize, hot: u64) -> Option<Vec<ColdLayerBlock>>;
    /// Batch-read multiple `(i, hot)` blocks of the lineage of the last `begin`.
    /// Default implementation loops [`Self::block`]; sources backed by a CUDA
    /// paged KV pool override this to issue one batched D2H transfer with a
    /// single stream synchronization.
    ///
    /// Returns the contiguous readable prefix starting from index `0` up to
    /// (but excluding) the first block that is no longer held by the source or
    /// fails to read. A return length shorter than `items.len()` signals a
    /// miss or read failure at `items[out.len()]`.
    fn blocks_batch(&mut self, items: &[(usize, u64)]) -> Vec<Vec<ColdLayerBlock>> {
        let mut out = Vec::with_capacity(items.len());
        for &(i, hot) in items {
            let Some(layers) = self.block(i, hot) else {
                break;
            };
            out.push(layers);
        }
        out
    }
    /// Estimated byte size of one materialized block when known cheaply up
    /// front (used by `PrefixDisk::top_up_inner` to bound multi-block batch
    /// fetches against `queue_bytes`).
    fn block_bytes_hint(&self) -> Option<u64> {
        None
    }
    /// Optional block layout derived directly from the source (e.g. pool
    /// metadata) when the codec does not fix one up front.
    fn layout(&self, _layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
        None
    }
    /// Returns `true` when this source supports zero-copy `StorageModeShared`
    /// pinning so the parker thread copies block bytes off the model thread.
    fn supports_shared_pin(&self) -> bool {
        false
    }
    /// Maximum number of pinned blocks allowed in flight on the parker thread.
    fn max_pinned_blocks(&self) -> usize {
        0
    }
    /// Pin block `i` (hot hash `hot`) via `incref` and return a lightweight
    /// descriptor for the parker thread to copy via
    /// [`LayerKVPool::read_block_all_layers_into`].
    fn pin_shared_block(&mut self, _i: usize, _hot: u64) -> Option<PinnedBlockSource> {
        None
    }
    /// Whether block `hot` is currently resident in this hot block source.
    fn is_hot(&self, _hot: u64) -> bool {
        true
    }
}

/// The paged KV pool's cached blocks.
pub struct PoolBlocks<'a>(pub &'a mut PagedKVCacheAdapter);

impl PoolBlocks<'_> {
    /// Pin a `StorageModeShared` cached block (`incref`) for off-model-thread
    /// copy on the parker thread. Returns `None` if the pool is not all-shared
    /// or `hot` is no longer in the hot prefix cache.
    pub fn pin_block(&mut self, hot: u64) -> Option<PinnedBlockSource> {
        if !self.0.layer_kv_pool().is_all_shared() {
            return None;
        }
        let pool = Arc::clone(self.0.layer_kv_pool());
        let (key_bytes, value_bytes) = pool.block_blob_bytes().ok()?;
        let key_bytes_per_layer = usize::try_from(key_bytes).ok()?;
        let value_bytes_per_layer = usize::try_from(value_bytes).ok()?;
        let num_layers = u32::try_from(pool.num_layers()).ok()?;
        if num_layers == 0 {
            return None;
        }
        let bytes = key_bytes
            .checked_add(value_bytes)?
            .checked_mul(u64::from(num_layers))?;
        let layout = ColdCacheLayout {
            block_size: pool.block_size(),
            num_layers,
            num_kv_heads: pool.config().num_kv_heads,
            head_size: pool.config().head_size,
            cache_dtype: format!("{:?}", pool.cache_dtype()),
            key_bytes_per_layer,
            value_bytes_per_layer,
        };
        let allocator = Arc::clone(self.0.allocator());
        let block = {
            let guard = allocator
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let block = guard.cached_block(hot)?;
            block.incref();
            block
        };
        Some(PinnedBlockSource {
            pinned: PinnedPoolBlock {
                block: Some(block),
                allocator,
            },
            pool,
            layout,
            bytes,
        })
    }
}

impl Blocks for PoolBlocks<'_> {
    fn begin(&mut self, _: &[u32]) -> bool {
        if self.0.is_gpu_sync_faulted() {
            return false;
        }
        if let Err(e) = crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
            "prefix_disk_pool_blocks_begin",
        ) {
            self.0.mark_gpu_sync_faulted();
            tracing::warn!(
                target: "mlx_core::disk_tier",
                "prefix disk capture aborted: GPU stream synchronize failed: {e}"
            );
            return false;
        }
        let had_pending_writes = !self.0.pending_pool_write_arrays_for_eval().is_empty();
        if let Err(e) = self.0.eval_pending_pool_writes() {
            self.0.mark_gpu_sync_faulted();
            tracing::warn!(
                target: "mlx_core::disk_tier",
                "prefix disk capture aborted: could not flush pending pool writes: {e}"
            );
            return false;
        }
        // Only issue the second GPU sync when `eval_pending_pool_writes()`
        // actually submitted lazy native pool writes; otherwise the first sync
        // above already completed all GPU work visible in shared memory.
        if had_pending_writes
            && let Err(e) =
                crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                    "prefix_disk_pool_blocks_begin_post_flush",
                )
        {
            self.0.mark_gpu_sync_faulted();
            tracing::warn!(
                target: "mlx_core::disk_tier",
                "prefix disk capture aborted: post-flush GPU stream synchronize failed: {e}"
            );
            return false;
        }
        true
    }

    fn block(&mut self, _: usize, hot: u64) -> Option<Vec<ColdLayerBlock>> {
        let block = self.0.cached_block(hot)?;
        let layers = self
            .0
            .layer_kv_pool()
            .read_block_all_layers(block.block_id)
            .ok()?;
        Some(
            layers
                .into_iter()
                .map(|(keys, values)| ColdLayerBlock { keys, values })
                .collect(),
        )
    }

    fn blocks_batch(&mut self, items: &[(usize, u64)]) -> Vec<Vec<ColdLayerBlock>> {
        if items.is_empty() {
            return Vec::new();
        }
        if items.len() == 1 {
            let (i, hot) = items[0];
            return self.block(i, hot).into_iter().collect();
        }
        #[cfg(target_os = "macos")]
        {
            let mut out = Vec::with_capacity(items.len());
            for &(i, hot) in items {
                let Some(layers) = self.block(i, hot) else {
                    break;
                };
                out.push(layers);
            }
            out
        }
        #[cfg(not(target_os = "macos"))]
        {
            let block_ids: Vec<u32> = items
                .iter()
                .map_while(|&(_, hot)| self.0.cached_block(hot).map(|b| b.block_id))
                .collect();
            if block_ids.is_empty() {
                return Vec::new();
            }
            if block_ids.len() == 1 {
                let (i, hot) = items[0];
                return self.block(i, hot).into_iter().collect();
            }
            let read_prefix = || -> Option<Vec<Vec<ColdLayerBlock>>> {
                let pool = self.0.layer_kv_pool();
                let (key_blob, value_blob) = pool.block_blob_bytes().ok()?;
                let num_layers = pool.num_layers();
                if num_layers == 0 {
                    return None;
                }
                let key_bytes = usize::try_from(key_blob).ok()?;
                let value_bytes = usize::try_from(value_blob).ok()?;
                let layer_stride = key_bytes.checked_add(value_bytes)?;
                let block_stride = layer_stride.checked_mul(num_layers)?;
                let total_bytes = block_stride.checked_mul(block_ids.len())?;

                let mut flat = Vec::<u8>::new();
                flat.try_reserve_exact(total_bytes).ok()?;
                pool.read_blocks_all_layers_into_uninit(
                    &block_ids,
                    &mut flat.spare_capacity_mut()[..total_bytes],
                )
                .ok()?;
                // SAFETY: `read_blocks_all_layers_into_uninit` returned `Ok(())`,
                // which guarantees every byte in `[0..total_bytes)` was initialized.
                unsafe {
                    flat.set_len(total_bytes);
                }

                let mut out = Vec::with_capacity(block_ids.len());
                for slot_idx in 0..block_ids.len() {
                    let block_base = slot_idx * block_stride;
                    let mut layers = Vec::with_capacity(num_layers);
                    for layer_idx in 0..num_layers {
                        let layer_base = block_base + layer_idx * layer_stride;
                        let k_start = layer_base;
                        let v_start = layer_base + key_bytes;
                        let v_end = v_start + value_bytes;
                        layers.push(ColdLayerBlock {
                            keys: flat[k_start..v_start].to_vec(),
                            values: flat[v_start..v_end].to_vec(),
                        });
                    }
                    out.push(layers);
                }
                Some(out)
            };
            if let Some(out) = read_prefix() {
                return out;
            }
            let mut out = Vec::new();
            for &(i, hot) in &items[..block_ids.len()] {
                let Some(block) = self.block(i, hot) else {
                    break;
                };
                out.push(block);
            }
            out
        }
    }

    fn block_bytes_hint(&self) -> Option<u64> {
        let pool = self.0.layer_kv_pool();
        let (key_bytes, value_bytes) = pool.block_blob_bytes().ok()?;
        let num_layers = u64::try_from(pool.num_layers()).ok()?;
        key_bytes.checked_add(value_bytes)?.checked_mul(num_layers)
    }

    fn layout(&self, layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
        let first = layers.first()?;
        let pool = self.0.layer_kv_pool();
        Some(ColdCacheLayout {
            block_size: pool.block_size(),
            num_layers: pool.num_layers() as u32,
            num_kv_heads: pool.config().num_kv_heads,
            head_size: pool.config().head_size,
            cache_dtype: format!("{:?}", pool.cache_dtype()),
            key_bytes_per_layer: first.keys.len(),
            value_bytes_per_layer: first.values.len(),
        })
    }

    fn supports_shared_pin(&self) -> bool {
        self.0.layer_kv_pool().is_all_shared()
    }

    fn max_pinned_blocks(&self) -> usize {
        if !self.supports_shared_pin() {
            return 0;
        }
        let pool_blocks = self.0.layer_kv_pool().num_blocks() as usize;
        MAX_PINNED_BLOCKS.min((pool_blocks / 4).max(1))
    }

    fn pin_shared_block(&mut self, _: usize, hot: u64) -> Option<PinnedBlockSource> {
        self.pin_block(hot)
    }

    fn is_hot(&self, hot: u64) -> bool {
        self.0.prefix_cached(hot)
    }
}

// ---------------------------------------------------------------------------
// PrefixDisk<C> codec and engine.
// ---------------------------------------------------------------------------

/// How [`PrefixDisk::flush_points`] drains queued cursor blocks and judges
/// completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushPolicy {
    /// Flush waiting points and hand/drain whatever is queued (`qwen4_exp`).
    PointsOnly,
    /// Also loop `top_up_all` until all cursor blocks/segments past one queue
    /// window are copied and require zero owed chains/items/new refusals
    /// (`hy_v4_flash`).
    DrainCursorsStrict,
}

/// What [`PrefixDisk::read_state`] gave back.
pub(crate) enum DiskRead<S> {
    State(S),
    /// The write lane's staging buffer was held in flight and allocating a
    /// transient overflow read-staging buffer failed: the object stays on disk.
    Busy,
    /// A transient OS I/O error or MLX materialization/eval error occurred while
    /// reading the state or a segment: the object remained indexed on disk and
    /// was NOT pruned.
    Io,
    /// It did not read back (missing or confirmed corrupt payload): the object is gone.
    Failed,
}

/// Outcome of reclaiming one state entry through [`PrefixDisk::reclaim_entry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixReclaimOutcome {
    /// Its RAM copy was dropped (or its owed chain settled); its durable SSD
    /// copy remains intact.
    RamDropped,
    /// Its RAM copy was offloaded to SSD and dropped immediately.
    Spilled,
    /// The entry was removed from the store without keeping an SSD copy.
    Erased,
    /// A state write or KV chain upload is in flight; caller must wait for
    /// landing before retrying.
    Pending,
    /// Nothing left in RAM or owed chain marks to reclaim for this entry.
    Nothing,
}

/// Outcome of decoding a verified on-disk state or segment payload.
pub enum DecodeOutcome<T> {
    /// Payload decoded and materialized into MLX arrays.
    Ok(T),
    /// Confirmed invalid/corrupt payload (magic, version, length, shape, truncation,
    /// or framing): caller should prune the SSD object and store entry.
    Corrupt,
    /// Transient MLX runtime allocation or evaluation failure on a structurally valid
    /// payload: caller MUST preserve the SSD object and store entry.
    Materialize(Error),
}

/// Per-model codec and policy for [`PrefixDisk`].
pub trait PrefixCodec {
    type StoreState: StateBytes;
    type DecodedState;
    type Segment: Clone;

    const BLOCK_ROWS: usize;
    const THREAD_NAME: &'static str;
    const LOG_PREFIX: &'static str;
    /// Preserve copied block/segment progress when `start` extends an existing
    /// cursor's lineage.
    const EXTEND_CURSOR: bool;
    const FLUSH_POLICY: FlushPolicy;
    /// Whether `Written::OnTier` counts `owed.bytes` toward
    /// `state_bytes_written` once its chain lands.
    const COUNT_ON_TIER_BYTES: bool;

    fn spans(&self) -> Vec<u64>;
    fn geometry(&self) -> String;
    fn block_layout(&self) -> Option<ColdCacheLayout> {
        None
    }
    fn has_draft(&self) -> bool;
    fn segment_stride(&self) -> usize;
    fn segment_format(&self) -> u32;

    fn state_matches_lane(&self, state: &Self::StoreState, row: usize) -> bool;
    fn state_segment_count(&self, state: &Self::StoreState) -> usize;
    fn expected_segment_count(&self, row: usize, stride: usize) -> usize;

    fn encode_state_into(&self, state: &Self::StoreState, into: &mut [u8]) -> Result<bool>;
    fn decode_state(
        &self,
        bytes: &[u8],
        row: usize,
        segments: Vec<Self::Segment>,
    ) -> Option<Self::DecodedState>;

    /// Like [`Self::decode_state`], distinguishing confirmed payload corruption
    /// from transient MLX materialization/evaluation failures.
    fn try_decode_state(
        &self,
        bytes: &[u8],
        row: usize,
        segments: Vec<Self::Segment>,
    ) -> DecodeOutcome<Self::DecodedState> {
        match self.decode_state(bytes, row, segments) {
            Some(state) => DecodeOutcome::Ok(state),
            None => DecodeOutcome::Corrupt,
        }
    }

    fn encode_segment(&self, stride: usize, segment: &Self::Segment) -> Result<Option<Vec<u8>>>;

    /// Batch-encode `segments` (each of `stride` rows).
    ///
    /// Default implementation loops [`Self::encode_segment`]. Codecs backed by
    /// GPU arrays override this to transfer all segments' tensors in ONE
    /// batched CUDA D2H call.
    ///
    /// Returns `Ok(Some(payloads))` with `payloads.len() == segments.len()` on
    /// success, `Ok(None)` if any segment cannot be encoded, or `Err(e)` on an
    /// MLX runtime failure.
    fn encode_segments_batch(
        &self,
        stride: usize,
        segments: &[Self::Segment],
    ) -> Result<Option<Vec<Vec<u8>>>> {
        let mut out = Vec::with_capacity(segments.len());
        for segment in segments {
            let Some(payload) = self.encode_segment(stride, segment)? else {
                return Ok(None);
            };
            out.push(payload);
        }
        Ok(Some(out))
    }

    /// Estimated encoded byte length of one draft segment when known cheaply up
    /// front (used by [`PrefixDisk::top_up_inner`] to bound multi-segment
    /// [`Self::encode_segments_batch`] chunks against `queue_bytes`).
    fn segment_bytes_hint(&self) -> Option<u64> {
        None
    }

    fn decode_segment(&self, bytes: &[u8]) -> Option<Self::Segment>;

    /// Like [`Self::decode_segment`], distinguishing confirmed payload corruption
    /// from transient MLX materialization/evaluation failures.
    fn try_decode_segment(&self, bytes: &[u8]) -> DecodeOutcome<Self::Segment> {
        match self.decode_segment(bytes) {
            Some(segment) => DecodeOutcome::Ok(segment),
            None => DecodeOutcome::Corrupt,
        }
    }

    fn is_superseded(&self, store: &HybridStateStore<Self::StoreState>, id: EntryId) -> bool {
        store.superseded(id)
    }
}

/// What one turn of a sequence owes the disk: its lineage up to its last
/// point, keyed as the prefix cache keys it, and how far its blocks and
/// draft segments are copied out (or found on disk).
struct Cursor<Seg> {
    lineage: Vec<u32>,
    hot: Vec<u64>,
    cold: Vec<ColdCacheKey>,
    draft_chain: Vec<ColdCacheKey>,
    registered: usize,
    /// Uncopied draft segments starting at segment index `pending_base`.
    /// Segment `k` (`k >= pending_base`) lives at `pending[k - pending_base]`.
    pending: Vec<Seg>,
    pending_base: usize,
    segment_stride: usize,
    blocks: usize,
    segments: usize,
    broken: bool,
    closed: bool,
    /// `true` once a closed cursor has completed a checked `source.begin(...)`
    /// GPU synchronization after `close(seq)`, guaranteeing every KV block
    /// written by that finished turn is visible in `StorageModeShared` host
    /// memory so subsequent `poll_landings` calls can pin remaining batches
    /// off-thread with `skip_begin = true` (zero GPU sync).
    synced_after_close: bool,
}

impl<Seg> Cursor<Seg> {
    fn total_segments(&self) -> usize {
        self.pending_base.saturating_add(self.pending.len())
    }

    fn remaining_segments(&self) -> usize {
        self.total_segments().saturating_sub(self.segments)
    }

    /// Drop any already-copied prefix of `self.pending` so GPU segment
    /// snapshots are never retained past their D2H copy. On a closed cursor
    /// with no remaining segments, also resets `segments` and `pending_base`
    /// to `0` while keeping any remaining KV blocks draining unaffected.
    fn release_copied_segments(&mut self) {
        let copied = self.segments.saturating_sub(self.pending_base);
        if copied > 0 {
            if copied >= self.pending.len() {
                self.pending_base = self.pending_base.saturating_add(self.pending.len());
                self.pending.clear();
                self.pending.shrink_to_fit();
            } else {
                self.pending.drain(..copied);
                self.pending_base = self.pending_base.saturating_add(copied);
            }
        }
        if self.closed && self.pending.is_empty() {
            self.segments = 0;
            self.pending_base = 0;
        }
    }

    /// Drop all remaining uncopied segments and reset segment counters.
    fn clear_pending_segments(&mut self) {
        self.pending.clear();
        self.pending.shrink_to_fit();
        self.pending_base = 0;
        self.segments = 0;
    }
}

/// Maximum entries kept in [`PrefixDisk::negative_intact_cache`] so long
/// sessions with repeated evictions stay bounded in memory.
const MAX_NEGATIVE_INTACT_CACHE: usize = 2048;

/// Maximum KV blocks probed per [`ColdCacheManager::contains_many_in`] lock
/// acquisition in [`PrefixDisk::top_up_inner`]. Keeps index lock hold time and
/// allocation bounded under queue-byte or pinned-block backpressure while still
/// amortizing lock overhead over long chains.
const TOP_UP_PROBE_BATCH: usize = 256;

/// Fallibly allocate a zero-filled `Vec<u8>` of `bytes` without aborting the
/// process on host OOM or capacity overflow.
fn try_alloc_zeroed(bytes: usize) -> Option<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(bytes).ok()?;
    buf.resize(bytes, 0);
    Some(buf)
}

/// The tier's one-slot state lane: the record shape and the one staging buffer
/// every state write goes through (and `read_state` reuses whenever idle,
/// falling back to a transient fallible overflow buffer only while a state
/// write holds `staging` in flight AND the caller explicitly passes an
/// `overflow_staging_budget >= lane.bytes`).
struct Lane {
    spans: Vec<u64>,
    geometry: String,
    bytes: usize,
    staging: Option<Vec<u8>>,
    landed_tx: Sender<Landed>,
    landed_rx: Receiver<Landed>,
    pending: Option<(EntryId, ColdCacheKey)>,
}

impl Lane {
    fn new(spans: Vec<u64>, geometry: String) -> Option<Self> {
        let total = spans.iter().sum::<u64>();
        let bytes = usize::try_from(total).ok().filter(|&bytes| bytes > 0)?;
        let (landed_tx, landed_rx) = std::sync::mpsc::channel();
        Some(Self {
            spans,
            geometry,
            bytes,
            staging: Some(vec![0; bytes]),
            landed_tx,
            landed_rx,
            pending: None,
        })
    }

    fn layout(&self, row: usize) -> Option<ColdStateLayout> {
        Some(ColdStateLayout {
            boundary_tokens: u32::try_from(row).ok()?,
            spans: self.spans.clone(),
            geometry: self.geometry.clone(),
        })
    }
}

#[derive(Clone, Copy)]
struct Point {
    id: EntryId,
    due: Instant,
    /// Structural prefix head (`BP1` / `BP2`): bypasses `is_superseded` so
    /// shared anchors persist to SSD even when a deeper replay state exists.
    head: bool,
}

struct Owed {
    id: EntryId,
    key: ColdCacheKey,
    needs: Vec<(ColdCacheKey, ColdGroup)>,
    landed: usize,
    bytes: u64,
    stuck: Option<Instant>,
}

enum Written {
    Started,
    OnTier,
    Busy,
    Refused,
}

/// Shared Parker-thread prefix disk tier parameterized by [`PrefixCodec`].
pub struct PrefixDisk<C: PrefixCodec> {
    pub(crate) manager: Arc<ColdCacheManager>,
    pub(crate) closer: Arc<Closer>,
    pub(crate) fingerprint: ColdCacheFingerprint,
    pub(crate) codec: C,
    pub delay: Duration,
    /// A lineage shorter than this writes nothing.
    pub minimum: usize,
    /// A written state whose chain can no longer grow is dropped this long
    /// after.
    pub give_up: Duration,
    persistent: bool,
    demand_until: Option<Instant>,
    seen_drops: u64,
    parker: Arc<Parker>,
    read_waiters: Arc<AtomicU32>,
    thread: Option<std::thread::JoinHandle<()>>,
    cursors: HashMap<SeqId, Cursor<C::Segment>>,
    /// FIFO insertion order of parked closed synthetic cursors. Dead entries
    /// (already drained and removed from `self.cursors`) are pruned on removal
    /// and before eviction.
    parked_order: VecDeque<SeqId>,
    /// Next candidate synthetic [`SeqId`] in `[SYNTH_SEQ_BASE, u32::MAX]`.
    next_synth_seq: SeqId,
    pub(crate) telemetry: Arc<DiskTelemetry>,
    skip_once: bool,
    step_after: Instant,
    closed_step_after: Instant,
    lane: Lane,
    points: VecDeque<Point>,
    owed: Vec<Owed>,
    last_judged_writer_seq: u64,
    work_queued_since_plan: bool,
    /// Set by [`Self::drain_seq_now`] when blocks were captured ahead of a
    /// pending state point (for example while `read_waiters > 0` deferred
    /// [`Self::due_points`]), so [`Self::poll_landings`] dispatches the point
    /// once readers clear without disturbing open-turn deferral.
    drained_points_pending: bool,
    closing_by: Option<Instant>,
    /// Memoized positive [`Self::chain_ssd_intact`] verdicts keyed by
    /// `(state_key, row, draft_window)` and stamped with the
    /// `ColdCacheManager::removal_epoch` observed under the index lock.
    intact_cache: RefCell<(u64, HashSet<(ColdCacheKey, usize, Option<usize>)>)>,
    /// Memoized negative [`Self::chain_ssd_intact`] verdicts keyed by
    /// `(state_key, row, draft_window)` storing one exact missing
    /// `(ColdGroup, ColdCacheKey)` witness. Re-probing checks only that single
    /// witness via `contains_in` (one O(1) lock lookup, zero SHA-256 hashes,
    /// valid across all `removal_epoch` changes); if the witness later
    /// reappears on SSD, the entry is evicted and full verification runs.
    negative_intact_cache:
        RefCell<HashMap<(ColdCacheKey, usize, Option<usize>), (ColdGroup, ColdCacheKey)>>,
    #[cfg(any(test, feature = "test-hooks"))]
    intact_cache_hits: std::cell::Cell<u64>,
    #[cfg(any(test, feature = "test-hooks"))]
    intact_cache_misses: std::cell::Cell<u64>,
    #[cfg(any(test, feature = "test-hooks"))]
    pub encoded: usize,
    #[cfg(any(test, feature = "test-hooks"))]
    hold_landings: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    pub step_runs: usize,
    #[cfg(any(test, feature = "test-hooks"))]
    pub landed_states: Vec<ColdCacheKey>,
    #[cfg(any(test, feature = "test-hooks"))]
    pub queue_bytes: u64,
    #[cfg(test)]
    top_up_probe_keys: std::cell::Cell<usize>,
    #[cfg(test)]
    top_up_probe_batches: std::cell::Cell<usize>,
    #[cfg(any(test, feature = "test-hooks"))]
    overflow_read_allocs: std::cell::Cell<usize>,
}

impl<C: PrefixCodec> PrefixDisk<C> {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn open(
        tier: Arc<DiskTier>,
        telemetry: Arc<DiskTelemetry>,
        codec: C,
    ) -> Result<Self> {
        Self::open_inner(tier, telemetry, codec)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn open(tier: Arc<DiskTier>, telemetry: Arc<DiskTelemetry>, codec: C) -> Result<Self> {
        Self::open_inner(tier, telemetry, codec)
    }

    fn open_inner(tier: Arc<DiskTier>, telemetry: Arc<DiskTelemetry>, codec: C) -> Result<Self> {
        let lane = Lane::new(codec.spans(), codec.geometry()).ok_or_else(|| {
            Error::from_reason(format!("{}: no state record shape", C::LOG_PREFIX))
        })?;
        let manager = Arc::clone(&tier.manager);
        let fingerprint = tier.state_fingerprint;
        let persistent = tier.persistent;
        let trimmed = manager.fit_quota();
        if trimmed > 0 {
            tracing::info!(
                "{}: took {trimmed} stored objects off the SSD cache to fit its limit",
                C::LOG_PREFIX
            );
        }
        let parker = Arc::new(Parker::new());
        let read_waiters = Arc::new(AtomicU32::new(0));
        let wake = Arc::new(Wake::default());
        let thread = {
            let (parker, tier, telemetry, wake, read_waiters) = (
                Arc::clone(&parker),
                Arc::clone(&tier),
                Arc::clone(&telemetry),
                Arc::clone(&wake),
                Arc::clone(&read_waiters),
            );
            std::thread::Builder::new()
                .name(C::THREAD_NAME.to_string())
                .spawn(move || run(parker, tier, telemetry, wake, read_waiters))
                .map_err(|e| Error::from_reason(format!("{}: {e}", C::LOG_PREFIX)))?
        };
        telemetry
            .disk_enabled
            .store(if persistent { 1 } else { 2 }, Ordering::Relaxed);
        {
            let wake = Arc::clone(&wake);
            manager.set_landing_wake(Some(Arc::new(move || wake.fire())));
        }
        let closer = Arc::new(Closer::new(
            Arc::clone(&parker),
            tier,
            Arc::clone(&telemetry),
            wake,
        ));
        Ok(Self {
            manager,
            closer,
            fingerprint,
            codec,
            delay: DELAY,
            minimum: MINIMUM_ROWS,
            give_up: GIVE_UP,
            persistent,
            demand_until: None,
            seen_drops: 0,
            parker,
            read_waiters,
            thread: Some(thread),
            cursors: HashMap::new(),
            parked_order: VecDeque::new(),
            next_synth_seq: SYNTH_SEQ_BASE,
            telemetry,
            skip_once: false,
            step_after: Instant::now(),
            closed_step_after: Instant::now(),
            lane,
            points: VecDeque::new(),
            owed: Vec::new(),
            last_judged_writer_seq: 0,
            work_queued_since_plan: false,
            drained_points_pending: false,
            closing_by: None,
            intact_cache: RefCell::new((0, HashSet::new())),
            negative_intact_cache: RefCell::new(HashMap::new()),
            #[cfg(any(test, feature = "test-hooks"))]
            intact_cache_hits: std::cell::Cell::new(0),
            #[cfg(any(test, feature = "test-hooks"))]
            intact_cache_misses: std::cell::Cell::new(0),
            #[cfg(any(test, feature = "test-hooks"))]
            encoded: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            hold_landings: false,
            #[cfg(any(test, feature = "test-hooks"))]
            step_runs: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            landed_states: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            queue_bytes: QUEUE_BYTES,
            #[cfg(test)]
            top_up_probe_keys: std::cell::Cell::new(0),
            #[cfg(test)]
            top_up_probe_batches: std::cell::Cell::new(0),
            #[cfg(any(test, feature = "test-hooks"))]
            overflow_read_allocs: std::cell::Cell::new(0),
        })
    }

    fn queue_bytes(&self) -> u64 {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.queue_bytes
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            QUEUE_BYTES
        }
    }

    pub(crate) fn attach_kv_only(&self, adapter: &mut PagedKVCacheAdapter) {
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&self.manager),
            fingerprint: self.fingerprint,
            backing: ColdContextBacking::KvOnly,
        });
    }

    pub(crate) fn attach_state_only(&self, adapter: &mut PagedKVCacheAdapter) {
        adapter.set_cold_tier(ColdTierContext {
            manager: Arc::clone(&self.manager),
            fingerprint: self.fingerprint,
            backing: ColdContextBacking::StateOnly,
        });
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn acquire_read_wait(&self) -> ReadWait {
        self.acquire_read_wait_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn acquire_read_wait(&self) -> ReadWait {
        self.acquire_read_wait_inner()
    }

    fn acquire_read_wait_inner(&self) -> ReadWait {
        self.read_waiters.fetch_add(1, Ordering::AcqRel);
        ReadWait {
            waiters: Arc::clone(&self.read_waiters),
            parker: Arc::clone(&self.parker),
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_read_waiters(&self) -> bool {
        self.read_waiters.load(Ordering::Acquire) > 0
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_read_waiters(&self) -> bool {
        self.read_waiters.load(Ordering::Acquire) > 0
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn read_waiters(&self) -> u32 {
        self.read_waiters.load(Ordering::Acquire)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn manager(&self) -> &Arc<ColdCacheManager> {
        &self.manager
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn manager(&self) -> &Arc<ColdCacheManager> {
        &self.manager
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn fingerprint(&self) -> ColdCacheFingerprint {
        self.fingerprint
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fingerprint(&self) -> ColdCacheFingerprint {
        self.fingerprint
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn codec(&self) -> &C {
        &self.codec
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn codec(&self) -> &C {
        &self.codec
    }

    pub(crate) fn wake(&self) -> &Arc<Wake> {
        &self.closer.wake
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn lane_layout(&self, row: usize) -> Option<ColdStateLayout> {
        self.lane.layout(row)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn lane_layout(&self, row: usize) -> Option<ColdStateLayout> {
        self.lane.layout(row)
    }

    pub(crate) fn record_restored(&self) {
        self.restored();
    }

    pub(crate) fn record_dropped_chain(&self) {
        DiskTelemetry::bump(&self.telemetry.dropped_chain);
    }

    pub(crate) fn closer(&self) -> Weak<Closer> {
        Arc::downgrade(&self.closer)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn closer_for_test(&self) -> Weak<Closer> {
        self.closer()
    }

    pub(crate) fn tier_handle(&self) -> TierHandle {
        TierHandle::of(Some(&self.closer.tier))
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn tier(&self) -> &Arc<DiskTier> {
        &self.closer.tier
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn hold(&self, hold: bool) {
        self.parker.lock().hold = hold;
        self.parker.wake.notify_all();
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn hold_landings(&mut self, hold: bool) {
        self.hold_landings = hold;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_slot_wait(&self, wait: Duration) {
        self.parker.lock().slot_wait = Some(wait);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn discard_queue(&self) {
        let mut slot = self.parker.lock();
        let dropped = slot.items.len() as u64;
        slot.items.clear();
        slot.item_bytes = 0;
        slot.pinned_blocks = 0;
        self.telemetry.owed.fetch_sub(dropped, Ordering::Relaxed);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn idle(&self) -> bool {
        self.points.is_empty() && self.lane.pending.is_none() && self.owed.is_empty()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn owed_states(&self) -> usize {
        self.owed.len()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn plan_owing(&self) -> bool {
        self.parker.lock().plan.owing
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn plan_epoch(&self) -> u64 {
        self.parker.lock().plan.epoch
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn drain_runs(&self) -> u64 {
        self.parker.lock().drain_runs
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn offered_blocks_len(&self) -> usize {
        let mut slot = self.parker.lock();
        slot.prune_offered_blocks(self.manager.block_writer_completed_seq());
        slot.offered_blocks.len()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn parker_item_bytes(&self) -> u64 {
        self.parker.lock().item_bytes
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn parker_is_offering(&self) -> bool {
        self.parker.lock().offering_block.is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn judge_owed_at_for_test(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        now: Instant,
    ) {
        self.judge_owed(store, now);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn measured(&self) -> u64 {
        self.parker.lock().measured
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn spans(&self) -> &[u64] {
        &self.lane.spans
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn intact_cache_hits(&self) -> u64 {
        self.intact_cache_hits.get()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn intact_cache_misses(&self) -> u64 {
        self.intact_cache_misses.get()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn overflow_read_allocs(&self) -> usize {
        self.overflow_read_allocs.get()
    }

    fn copying(&self) -> bool {
        self.persistent
            || self
                .demand_until
                .is_some_and(|until| Instant::now() < until)
    }

    pub(crate) fn drops(&mut self, total: u64) {
        if total > self.seen_drops {
            self.seen_drops = total;
            self.demand_until = Some(Instant::now() + DEMAND_WINDOW);
        }
    }

    pub(crate) fn reset(&mut self) {
        self.cursors.clear();
        self.parked_order.clear();
        self.next_synth_seq = SYNTH_SEQ_BASE;
        self.last_judged_writer_seq = 0;
        self.intact_cache.get_mut().1.clear();
        self.negative_intact_cache.get_mut().clear();
        self.skip_once = true;
    }

    pub(crate) fn is_persistent(&self) -> bool {
        self.persistent
    }

    pub(crate) fn owes_seq(&self, seq: SeqId) -> bool {
        self.owes(seq)
    }

    /// Extend `keep` with every hot KV block hash belonging to any unbroken
    /// open cursor or closed cursor that still owes blocks to the SSD tier.
    pub(crate) fn extend_active_cursor_hot_hashes(&self, keep: &mut HashSet<u64>) {
        for (&seq, cursor) in &self.cursors {
            if !cursor.broken && (!cursor.closed || self.owes(seq)) {
                keep.extend(cursor.hot.iter().copied());
            }
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn cursor_synced_after_close(&self, seq: SeqId) -> bool {
        self.cursors
            .get(&seq)
            .is_some_and(|cursor| cursor.synced_after_close)
    }

    /// Arm or clear a model-thread wake at `at` even when the disk has no
    /// pending work. Qwen4 uses it to demote inactive prefixes after its idle
    /// delay; the wake is cancelled when a new turn opens.
    pub(crate) fn set_wake_at(&self, at: Option<Instant>) {
        let mut slot = self.parker.lock();
        if slot.plan.wake_at == at {
            return;
        }
        slot.plan.wake_at = at;
        slot.idle_woke = None;
        drop(slot);
        self.parker.wake.notify_all();
    }

    /// Whether no disk work is queued, in flight or owed: no state write in
    /// flight, no chain copy queued, and (while the tier is copying) no state
    /// point waiting to write and no cursor still owing blocks or draft
    /// segments.
    pub(crate) fn quiescent(&self) -> bool {
        if !self.closer.tier.is_open() || self.has_read_waiters() {
            return false;
        }
        let copying = self.copying();
        if self.lane.pending.is_some()
            || !self.owed.is_empty()
            || (copying && self.lane.staging.is_some() && !self.points.is_empty())
        {
            return false;
        }
        // Copies queued to the parker (or popped and being offered) are
        // counted here until the manager accepts them; no state chain may be
        // left half-copied.
        if self.telemetry.owed.load(Ordering::Acquire) != 0 {
            return false;
        }
        if copying && self.cursors.keys().any(|&seq| self.owes(seq)) {
            return false;
        }
        let slot = self.parker.lock();
        slot.items.is_empty() && slot.pinned_blocks == 0
    }

    /// Arm Temp-tier copy demand for [`DEMAND_WINDOW`] so pressure-driven
    /// spills copy both their state blob and KV chain even on temporary tiers.
    pub(crate) fn arm_demand(&mut self) {
        self.demand_until = Some(Instant::now() + DEMAND_WINDOW);
    }

    /// Wake `model` through the governor monitor whenever the underlying cold
    /// cache writer finishes a tracked landing, so waiting claims resume
    /// immediately without waiting for a periodic timer.
    pub(crate) fn wake_model_on_landing(&self, model: u64) {
        if model == 0 {
            return;
        }
        self.manager.set_landing_wake(Some(Arc::new(move || {
            crate::engine::governor::monitor::wake(model);
        })));
    }

    /// Whether the tier still accepts writes.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn writable(&self) -> bool {
        self.closer.tier.is_open()
    }

    /// Whether the tier still accepts writes.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn writable(&self) -> bool {
        self.closer.tier.is_open()
    }

    /// Whether a state write is currently in flight on the single state lane.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn writing(&self) -> bool {
        self.lane.pending.is_some()
    }

    /// Whether a state write is currently in flight on the single state lane.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn writing(&self) -> bool {
        self.lane.pending.is_some()
    }

    /// Whether `entry` and its KV block chain fit in the tier under `room`.
    pub(crate) fn point_fits(&self, entry: &Entry<C::StoreState>, room: MakeRoom) -> bool {
        let Some(layout) = self.lane.layout(entry.depth()) else {
            return false;
        };
        let state = state_object_bytes(&layout, &label_of(entry));
        let block_bytes = self.codec.block_layout().map_or(0u64, |l| {
            ((l.key_bytes_per_layer + l.value_bytes_per_layer) as u64)
                .saturating_mul(u64::from(l.num_layers))
        });
        let row = entry.depth();
        let n = row / C::BLOCK_ROWS;
        if n == 0 || !row.is_multiple_of(C::BLOCK_ROWS) {
            return false;
        }
        let line = Lineage {
            tokens: &entry.tokens()[..row],
            extra_keys: entry.extra_keys(),
            salt: entry.salt(),
        };
        let cold = lineage_keys(ColdGroup::Kv, self.fingerprint, line, C::BLOCK_ROWS as u32);
        let blocks = cold.len() as u64;
        let missing = cold
            .iter()
            .filter(|k| !self.manager.contains_in(k, ColdGroup::Kv))
            .count() as u64;
        let on_disk = entry.disk().is_some_and(|copy| copy.landed);
        let lacking = missing
            .saturating_mul(block_bytes)
            .saturating_add(if on_disk { 0 } else { state });
        let limit = self.closer.tier.limit;
        let taken = self.manager.total_bytes();
        let Some(free) = self.manager.room_above_reserve() else {
            return false;
        };
        match room {
            MakeRoom::Evict => {
                blocks.saturating_mul(block_bytes).saturating_add(state) <= limit
                    && lacking <= free.saturating_add(taken)
            }
            MakeRoom::Refuse => taken <= limit && lacking <= (limit - taken).min(free),
        }
    }

    /// Whether reclaiming RAM-only `id` will spill it to SSD before dropping
    /// RAM (Splash `StateCache::reclaimWrites`). Disposable checkpoints skip
    /// SSD writes and evaporate directly.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reclaim_writes(
        &self,
        store: &HybridStateStore<C::StoreState>,
        id: EntryId,
    ) -> bool {
        self.reclaim_writes_inner(store, id)
    }

    /// Whether reclaiming RAM-only `id` will spill it to SSD before dropping
    /// RAM (Splash `StateCache::reclaimWrites`).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reclaim_writes(&self, store: &HybridStateStore<C::StoreState>, id: EntryId) -> bool {
        self.reclaim_writes_inner(store, id)
    }

    fn reclaim_writes_inner(&self, store: &HybridStateStore<C::StoreState>, id: EntryId) -> bool {
        if !self.closer.tier.is_open() {
            return false;
        }
        store.get(id).is_some_and(|entry| {
            entry.ram().is_some()
                && entry.disk().is_none()
                && !entry.checkpoint()
                && entry.depth() >= C::BLOCK_ROWS
                && !entry.chain().is_empty()
                && self.point_fits(entry, MakeRoom::Evict)
        })
    }

    /// Snapshot KV block keys currently queued or in-flight to `ColdCacheManager`.
    ///
    /// - Items still in `slot.items` or `slot.offering_block` have not yet been
    ///   handed to `ColdCacheManager::offer_tracked` and are unconditionally pending.
    /// - Items remaining in `slot.offered_blocks` after pruning against
    ///   `ColdCacheManager::block_writer_completed_seq()` have
    ///   `writer_seq > completed_seq`, so they are genuinely unfinished in the
    ///   cold writer regardless of unrelated SSD evictions.
    ///
    /// Callers MUST snapshot `pending_kv_keys()` BEFORE probing SSD
    /// (`contains_many_in` / `contains_in`) so a block finishing and retiring
    /// between the two reads is guaranteed to appear either here or in SSD.
    fn pending_kv_keys(&self) -> HashSet<ColdCacheKey> {
        let mut slot = self.parker.lock();
        let completed_seq = self.manager.block_writer_completed_seq();
        slot.prune_offered_blocks(completed_seq);
        let mut pending = HashSet::new();
        for item in &slot.items {
            let (key, group) = parker_item_object_key(item);
            if group == ColdGroup::Kv {
                pending.insert(key);
            }
        }
        if let Some((key, ColdGroup::Kv)) = slot.offering_block {
            pending.insert(key);
        }
        for &(key, group, writer_seq) in &slot.offered_blocks {
            if group == ColdGroup::Kv && writer_seq > completed_seq {
                pending.insert(key);
            }
        }
        pending
    }

    /// Ensure every KV block `0..n` of `id`'s lineage is either indexed on SSD,
    /// already queued/in-flight in the parker/writer, or explicitly queued now
    /// from `source`. Returns `false` immediately if any missing non-pending
    /// block is no longer hot in `source` or cannot be copied/queued (so
    /// `reclaim_entry` knows the chain cannot be made durable and never waits
    /// forever or drops the last usable RAM copy).
    fn ensure_entry_blocks_queued_with_source(
        &mut self,
        store: &HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
        id: EntryId,
    ) -> bool {
        if !self.closer.tier.is_open() {
            return false;
        }
        let Some(entry) = store.get(id) else {
            return false;
        };
        let row = entry.depth();
        let n = row / C::BLOCK_ROWS;
        if n == 0
            || !row.is_multiple_of(C::BLOCK_ROWS)
            || entry.chain().len() < n
            || entry.tokens().len() < row
        {
            return false;
        }
        let hot = entry.chain()[..n].to_vec();
        let lineage = entry.tokens()[..row].to_vec();
        let line = Lineage {
            tokens: &lineage,
            extra_keys: entry.extra_keys(),
            salt: entry.salt(),
        };
        let cold = lineage_keys(ColdGroup::Kv, self.fingerprint, line, C::BLOCK_ROWS as u32);
        if cold.len() != n {
            return false;
        }
        // Snapshot pending/in-flight KV keys BEFORE probing SSD so a block
        // completing and retiring in the writer between the two reads is
        // guaranteed to appear either in `pending` or in `present`.
        let pending = self.pending_kv_keys();
        let Some((present, _)) = self.manager.contains_many_in(ColdGroup::Kv, &cold) else {
            return false;
        };
        if present.iter().all(|&p| p) {
            return true;
        }
        let missing_indices: Vec<usize> = (0..n)
            .filter(|&i| !present[i] && !pending.contains(&cold[i]))
            .collect();
        if missing_indices.is_empty() {
            // Every missing block is already queued or in-flight to ColdCacheManager.
            self.work_queued_since_plan = true;
            return true;
        }
        if missing_indices.iter().any(|&i| !source.is_hot(hot[i])) {
            return false;
        }

        let queue_bytes = self.queue_bytes();
        let (mut bytes, mut pinned) = {
            let slot = self.parker.lock();
            (slot.item_bytes, slot.pinned_blocks)
        };
        let fp = self.fingerprint;
        let fixed_layout = self.codec.block_layout();
        let use_shared_pin = source.supports_shared_pin();
        let max_pinned = source.max_pinned_blocks();
        let mut items: Vec<ParkerItem> = Vec::new();
        let mut begun = false;
        let mut overflow_start: Option<usize> = None;

        for (pos, &i) in missing_indices.iter().enumerate() {
            if bytes >= queue_bytes {
                overflow_start = Some(pos);
                break;
            }
            if !begun {
                if !source.begin(&lineage) {
                    return false;
                }
                begun = true;
            }
            if use_shared_pin && pinned < max_pinned {
                let Some(pinned_src) = source.pin_shared_block(i, hot[i]) else {
                    return false;
                };
                let layout = fixed_layout.clone().unwrap_or(pinned_src.layout);
                let item_bytes = pinned_src.bytes;
                let item = ParkerItem::Pinned(PinnedBlockJob {
                    pinned: pinned_src.pinned,
                    pool: pinned_src.pool,
                    key: cold[i],
                    fingerprint: fp,
                    tokens: lineage[i * C::BLOCK_ROWS..(i + 1) * C::BLOCK_ROWS].to_vec(),
                    layout,
                    bytes: item_bytes,
                });
                bytes += item_bytes;
                pinned += 1;
                items.push(item);
                continue;
            }
            let Some(layers) = source.block(i, hot[i]) else {
                return false;
            };
            let Some(layout) = fixed_layout.clone().or_else(|| source.layout(&layers)) else {
                return false;
            };
            let item = ParkerItem::Ready(ColdObject::Block(ColdCacheBlock {
                key: cold[i],
                fingerprint: fp,
                tokens: lineage[i * C::BLOCK_ROWS..(i + 1) * C::BLOCK_ROWS].to_vec(),
                layout,
                layers,
            }));
            bytes += parker_item_bytes(&item);
            items.push(item);
        }

        if !items.is_empty() {
            self.work_queued_since_plan = true;
            let mut slot = self.parker.lock();
            for item in items {
                slot.item_bytes += parker_item_bytes(&item);
                if matches!(item, ParkerItem::Pinned(_)) {
                    slot.pinned_blocks += 1;
                }
                slot.items.push_back(item);
                self.telemetry.owed.fetch_add(1, Ordering::Relaxed);
            }
            self.parker.wake.notify_all();
        }

        if let Some(start) = overflow_start {
            // Queue-byte backpressure stopped immediate capture partway through:
            // schedule any remaining missing keys not already covered by an
            // un-broken cursor's un-queued suffix onto a closed repair cursor so
            // `top_up_all` queues them once headroom opens.
            let mut cursor_scheduled: HashSet<ColdCacheKey> = HashSet::new();
            for cursor in self.cursors.values() {
                if cursor.broken {
                    continue;
                }
                let target = (cursor.registered / C::BLOCK_ROWS).min(cursor.cold.len());
                if cursor.blocks < target {
                    cursor_scheduled.extend(cursor.cold[cursor.blocks..target].iter().copied());
                }
            }
            let mut repair_hot = Vec::new();
            let mut repair_cold = Vec::new();
            let mut repair_lineage = Vec::new();
            for &i in &missing_indices[start..] {
                if cursor_scheduled.insert(cold[i]) {
                    repair_hot.push(hot[i]);
                    repair_cold.push(cold[i]);
                    repair_lineage
                        .extend_from_slice(&lineage[i * C::BLOCK_ROWS..(i + 1) * C::BLOCK_ROWS]);
                }
            }
            if !repair_cold.is_empty()
                && let Some(synth_seq) = self.alloc_synth_seq()
            {
                let repair_rows = repair_cold.len() * C::BLOCK_ROWS;
                self.cursors.insert(
                    synth_seq,
                    Cursor {
                        hot: repair_hot,
                        lineage: repair_lineage,
                        cold: repair_cold,
                        draft_chain: Vec::new(),
                        registered: repair_rows,
                        pending: Vec::new(),
                        pending_base: 0,
                        segment_stride: 0,
                        blocks: 0,
                        segments: 0,
                        broken: false,
                        closed: true,
                        synced_after_close: begun,
                    },
                );
            }
            self.work_queued_since_plan = true;
        }
        true
    }

    fn requeue_owed_chain(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        id: EntryId,
        key: ColdCacheKey,
        bytes: u64,
    ) -> bool {
        let Some(entry) = store.get(id) else {
            return false;
        };
        let row = entry.depth();
        if row < C::BLOCK_ROWS || !row.is_multiple_of(C::BLOCK_ROWS) {
            return false;
        }
        let line = Lineage {
            tokens: &entry.tokens()[..row],
            extra_keys: entry.extra_keys(),
            salt: entry.salt(),
        };
        let needs: Vec<(ColdCacheKey, ColdGroup)> =
            lineage_keys(ColdGroup::Kv, self.fingerprint, line, C::BLOCK_ROWS as u32)
                .into_iter()
                .map(|k| (k, ColdGroup::Kv))
                .collect();
        if needs.is_empty() {
            return false;
        }
        if let Some(copy) = store.disk_mut(id) {
            copy.chain_owed = true;
        }
        if let Some(existing) = self.owed.iter_mut().find(|o| o.id == id && o.key == key) {
            existing.needs = needs;
            existing.landed = 0;
            existing.stuck = None;
            self.work_queued_since_plan = true;
        } else {
            self.owed.push(Owed {
                id,
                key,
                needs,
                landed: 0,
                bytes: 0,
                stuck: None,
            });
            let _ = bytes;
            self.work_queued_since_plan = true;
        }
        true
    }

    /// Reclaim RAM (and, when `need_pages == true`, KV block marks) for `id`
    /// under governor pressure across all 5 `(ram, disk)` entry states:
    ///
    /// - `allow_wait == true` (patient claim): preserves durable SSD entries
    ///   via `store.drop_ram(id)` (`RamDropped`), spills RAM-only ordinary
    ///   entries via `MakeRoom::Evict` (`Pending` until state + KV chain land,
    ///   then `RamDropped` on retry), and erases checkpoints / unwritable /
    ///   unfit entries (`Erased`).
    /// - `allow_wait == false` (urgent claim): drops RAM immediately if an
    ///   intact durable SSD copy exists (`RamDropped`), otherwise immediately
    ///   erases (`Erased`) — never returning `Pending` and never deadlocking.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reclaim_entry(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        adapter: &mut PagedKVCacheAdapter,
        id: EntryId,
        allow_wait: bool,
        need_pages: bool,
    ) -> PrefixReclaimOutcome {
        self.reclaim_entry_inner(store, adapter, id, allow_wait, need_pages)
    }

    /// Reclaim RAM / KV block marks for `id` under governor pressure.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reclaim_entry(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        adapter: &mut PagedKVCacheAdapter,
        id: EntryId,
        allow_wait: bool,
        need_pages: bool,
    ) -> PrefixReclaimOutcome {
        self.reclaim_entry_inner(store, adapter, id, allow_wait, need_pages)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reclaim_entry_with_blocks_for_test(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
        id: EntryId,
        allow_wait: bool,
        need_pages: bool,
    ) -> PrefixReclaimOutcome {
        self.reclaim_entry_with_source(store, source, id, allow_wait, need_pages)
    }

    fn reclaim_entry_inner(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        adapter: &mut PagedKVCacheAdapter,
        id: EntryId,
        allow_wait: bool,
        need_pages: bool,
    ) -> PrefixReclaimOutcome {
        self.reclaim_entry_with_source(store, &mut PoolBlocks(adapter), id, allow_wait, need_pages)
    }

    fn reclaim_entry_with_source(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
        id: EntryId,
        allow_wait: bool,
        _need_pages: bool,
    ) -> PrefixReclaimOutcome {
        self.take_landings(store);
        self.take_evictions(store);
        self.judge_owed(store, Instant::now());

        let Some((has_ram, disk_copy)) = store
            .get(id)
            .map(|entry| (entry.ram().is_some(), entry.disk().copied()))
        else {
            return PrefixReclaimOutcome::Nothing;
        };

        // Defensive cleanup of impossible `(None, None)` entry.
        if !has_ram && disk_copy.is_none() {
            let _ = store.remove(id);
            return PrefixReclaimOutcome::Nothing;
        }

        // State B: disk-only `(None, Some(copy))`.
        if !has_ram {
            let Some(copy) = disk_copy else {
                return PrefixReclaimOutcome::Nothing;
            };
            if !copy.chain_owed {
                return PrefixReclaimOutcome::Nothing;
            }
            if allow_wait && self.closer.tier.is_open() {
                self.arm_demand();
                let queued = self.ensure_entry_blocks_queued_with_source(store, source, id);
                self.judge_owed(store, Instant::now());
                self.store_plan();
                return match store.get(id).and_then(|e| e.disk().copied()) {
                    None => PrefixReclaimOutcome::Erased,
                    Some(updated) if !updated.chain_owed => PrefixReclaimOutcome::RamDropped,
                    Some(_) if queued => PrefixReclaimOutcome::Pending,
                    Some(_) => {
                        self.owed.retain(|o| o.id != id);
                        self.discard(store, id);
                        PrefixReclaimOutcome::Erased
                    }
                };
            }
            self.owed.retain(|o| o.id != id);
            self.discard(store, id);
            return PrefixReclaimOutcome::Erased;
        }

        // Urgent path (`allow_wait == false`): never returns `Pending`.
        if !allow_wait {
            if let Some(copy) = disk_copy
                && copy.landed
                && !copy.chain_owed
                && store.get(id).is_some_and(|e| {
                    self.chain_ssd_intact_inner(
                        copy.key,
                        e.tokens(),
                        e.extra_keys(),
                        e.salt(),
                        e.depth(),
                        None,
                    )
                })
            {
                self.points.retain(|p| p.id != id);
                let _ = store.drop_ram(id);
                return PrefixReclaimOutcome::RamDropped;
            }
            self.points.retain(|p| p.id != id);
            self.owed.retain(|o| o.id != id);
            if let Some(copy) = disk_copy
                && copy.landed
            {
                self.remove_object(&copy.key);
            }
            let _ = store.remove(id);
            return PrefixReclaimOutcome::Erased;
        }

        // Patient path (`allow_wait == true`): handle existing disk copy first.
        if let Some(copy) = disk_copy {
            if !copy.landed {
                // State C: state blob write in flight.
                if self.closer.tier.is_open() {
                    self.arm_demand();
                    if self.ensure_entry_blocks_queued_with_source(store, source, id) {
                        self.store_plan();
                        return PrefixReclaimOutcome::Pending;
                    }
                }
                self.points.retain(|p| p.id != id);
                self.owed.retain(|o| o.id != id);
                let _ = store.remove(id);
                return PrefixReclaimOutcome::Erased;
            }

            // State D: state blob landed on SSD.
            let intact = !copy.chain_owed
                && store.get(id).is_some_and(|e| {
                    self.chain_ssd_intact_inner(
                        copy.key,
                        e.tokens(),
                        e.extra_keys(),
                        e.salt(),
                        e.depth(),
                        None,
                    )
                });
            if intact {
                self.points.retain(|p| p.id != id);
                let _ = store.drop_ram(id);
                return PrefixReclaimOutcome::RamDropped;
            }

            if !copy.chain_owed {
                // SSD evicted either the state blob or part of its KV chain.
                if !self.manager.contains_in(&copy.key, ColdGroup::DFlash2State) {
                    store.set_disk(id, None);
                    // Fall through to State E (RAM-only spill or erase).
                } else if self.closer.tier.is_open()
                    && self.requeue_owed_chain(store, id, copy.key, copy.bytes)
                {
                    self.arm_demand();
                    let queued = self.ensure_entry_blocks_queued_with_source(store, source, id);
                    self.judge_owed(store, Instant::now());
                    self.store_plan();
                    if store.get(id).is_some_and(|e| {
                        e.disk().is_some_and(|c| c.landed && !c.chain_owed)
                            && self.chain_ssd_intact_inner(
                                copy.key,
                                e.tokens(),
                                e.extra_keys(),
                                e.salt(),
                                e.depth(),
                                None,
                            )
                    }) {
                        self.points.retain(|p| p.id != id);
                        let _ = store.drop_ram(id);
                        return PrefixReclaimOutcome::RamDropped;
                    }
                    if queued {
                        return PrefixReclaimOutcome::Pending;
                    }
                    self.owed.retain(|o| o.id != id);
                    self.remove_object(&copy.key);
                    self.points.retain(|p| p.id != id);
                    let _ = store.remove(id);
                    return PrefixReclaimOutcome::Erased;
                } else {
                    self.owed.retain(|o| o.id != id);
                    self.remove_object(&copy.key);
                    self.points.retain(|p| p.id != id);
                    let _ = store.remove(id);
                    return PrefixReclaimOutcome::Erased;
                }
            } else {
                // `copy.landed && copy.chain_owed`: KV chain still uploading.
                if self.closer.tier.is_open() {
                    self.arm_demand();
                    let queued = self.ensure_entry_blocks_queued_with_source(store, source, id);
                    self.judge_owed(store, Instant::now());
                    self.store_plan();
                    if store.get(id).is_some_and(|e| {
                        e.disk().is_some_and(|c| c.landed && !c.chain_owed)
                            && self.chain_ssd_intact_inner(
                                copy.key,
                                e.tokens(),
                                e.extra_keys(),
                                e.salt(),
                                e.depth(),
                                None,
                            )
                    }) {
                        self.points.retain(|p| p.id != id);
                        let _ = store.drop_ram(id);
                        return PrefixReclaimOutcome::RamDropped;
                    }
                    if queued {
                        return PrefixReclaimOutcome::Pending;
                    }
                }
                self.owed.retain(|o| o.id != id);
                self.remove_object(&copy.key);
                self.points.retain(|p| p.id != id);
                let _ = store.remove(id);
                return PrefixReclaimOutcome::Erased;
            }
        }

        // State E: RAM-only `(Some(_), None)`.
        if self.reclaim_writes_inner(store, id) {
            self.arm_demand();
            let queued = self.ensure_entry_blocks_queued_with_source(store, source, id);
            if !queued {
                self.points.retain(|p| p.id != id);
                let _ = store.remove(id);
                return PrefixReclaimOutcome::Erased;
            }
            if self.lane.pending.is_some() || self.has_read_waiters() {
                self.store_plan();
                return PrefixReclaimOutcome::Pending;
            }
            match self.write_with_room(store, id, MakeRoom::Evict) {
                Written::Started => {
                    self.points.retain(|p| p.id != id);
                    self.store_plan();
                    return PrefixReclaimOutcome::Pending;
                }
                Written::OnTier => {
                    self.points.retain(|p| p.id != id);
                    self.judge_owed(store, Instant::now());
                    self.store_plan();
                    let settled = store.get(id).is_some_and(|e| {
                        e.disk().is_some_and(|c| {
                            c.landed
                                && !c.chain_owed
                                && self.chain_ssd_intact_inner(
                                    c.key,
                                    e.tokens(),
                                    e.extra_keys(),
                                    e.salt(),
                                    e.depth(),
                                    None,
                                )
                        })
                    });
                    if settled {
                        let _ = store.drop_ram(id);
                        return PrefixReclaimOutcome::RamDropped;
                    }
                    return PrefixReclaimOutcome::Pending;
                }
                Written::Busy => {
                    self.store_plan();
                    return PrefixReclaimOutcome::Pending;
                }
                Written::Refused => {
                    DiskTelemetry::bump(&self.telemetry.refused);
                }
            }
        }

        self.points.retain(|p| p.id != id);
        let _ = store.remove(id);
        PrefixReclaimOutcome::Erased
    }

    /// Number of KV pool pages currently held marked exclusively by disk-only
    /// states whose KV chains are in flight to SSD (Splash
    /// `Returning::landingPages`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn landing_pages(
        &self,
        store: &HybridStateStore<C::StoreState>,
        adapter: &PagedKVCacheAdapter,
    ) -> u32 {
        self.landing_pages_inner(store, adapter)
    }

    /// Number of KV pool pages held by disk-only states with chains in flight.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn landing_pages(
        &self,
        store: &HybridStateStore<C::StoreState>,
        adapter: &PagedKVCacheAdapter,
    ) -> u32 {
        self.landing_pages_inner(store, adapter)
    }

    fn landing_pages_inner(
        &self,
        store: &HybridStateStore<C::StoreState>,
        adapter: &PagedKVCacheAdapter,
    ) -> u32 {
        if !self.closer.tier.is_open() || self.owed.is_empty() {
            return 0;
        }
        let marks: Vec<u64> = self
            .owed
            .iter()
            .filter_map(|owed| {
                let entry = store.get(owed.id)?;
                (entry.ram().is_none() && entry.disk().is_some_and(|c| c.chain_owed))
                    .then(|| entry.mark())
            })
            .collect();
        if marks.is_empty() {
            return 0;
        }
        adapter
            .freed_by_marks(&marks)
            .into_iter()
            .fold(0u32, u32::saturating_add)
    }

    /// Snapshot of this prefix disk tier formatted for the governor's
    /// [`crate::engine::governor::governor::DFlash2DiskStatus`] telemetry.
    pub(crate) fn disk_status(&self) -> crate::engine::governor::governor::DFlash2DiskStatus {
        use crate::engine::governor::governor::{DFlash2DiskStatus, DiskMode};
        let tier = &self.closer.tier;
        DFlash2DiskStatus {
            mode: if !tier.is_open() {
                DiskMode::Off
            } else if tier.persistent {
                DiskMode::Persistent
            } else {
                DiskMode::Temp
            },
            limit_bytes: tier.limit,
            held_bytes: tier.held,
            taken_back: self.telemetry.adopted.load(Ordering::Relaxed),
            write_behind_waiting: self.telemetry.waiting.load(Ordering::Relaxed),
            write_behind_durable: self.telemetry.durable.load(Ordering::Relaxed),
            write_behind_unneeded: self.telemetry.unneeded.load(Ordering::Relaxed),
            write_behind_refused: self.telemetry.refused.load(Ordering::Relaxed),
        }
    }

    /// Whether the tier still takes writes and leases objects.
    pub(crate) fn is_open(&self) -> bool {
        self.closer.tier.is_open()
    }

    /// Commit every block write the manager accepted before this call, bounded
    /// by `timeout`. An idle chain demotion checks this before releasing RAM:
    /// a state counts as restorable only once its whole chain reached disk.
    pub(crate) fn drain_writer(&self, timeout: Duration) -> bool {
        self.manager.drain(timeout)
    }

    pub(crate) fn take_skip(&mut self) -> bool {
        std::mem::take(&mut self.skip_once)
    }

    pub(crate) fn skips(&self) -> bool {
        self.skip_once
    }

    pub(crate) fn remove_object(&self, key: &ColdCacheKey) {
        let manager = &self.manager;
        self.closer.tier.while_held(|| manager.remove(key));
    }

    fn sync_waiting(&self) {
        let waiting = self.points.len() + usize::from(self.lane.pending.is_some());
        self.telemetry
            .waiting
            .store(waiting as u64, Ordering::Relaxed);
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn start(
        &mut self,
        seq: SeqId,
        lineage: &[u32],
        keys: &[Vec<u64>],
        hot: &[u64],
        salt: u64,
        segment_stride: usize,
    ) {
        self.start_inner(seq, lineage, keys, hot, salt, segment_stride);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn start(
        &mut self,
        seq: SeqId,
        lineage: &[u32],
        keys: &[Vec<u64>],
        hot: &[u64],
        salt: u64,
        segment_stride: usize,
    ) {
        self.start_inner(seq, lineage, keys, hot, salt, segment_stride);
    }

    fn cursor_owes(cursor: &Cursor<C::Segment>) -> bool {
        !cursor.broken
            && (cursor.blocks < (cursor.registered / C::BLOCK_ROWS).min(cursor.cold.len())
                || cursor.remaining_segments() > 0)
    }

    fn alloc_synth_seq(&mut self) -> Option<SeqId> {
        let start = if self.next_synth_seq < SYNTH_SEQ_BASE {
            SYNTH_SEQ_BASE
        } else {
            self.next_synth_seq
        };
        let mut seq = start;
        loop {
            let next = if seq == u32::MAX {
                SYNTH_SEQ_BASE
            } else {
                seq + 1
            };
            if !self.cursors.contains_key(&seq) {
                self.next_synth_seq = next;
                return Some(seq);
            }
            seq = next;
            if seq == start {
                return None;
            }
        }
    }

    fn prune_parked_order(&mut self) {
        self.parked_order
            .retain(|seq| self.cursors.contains_key(seq));
    }

    fn remove_cursor(&mut self, seq: SeqId) {
        self.cursors.remove(&seq);
        if seq >= SYNTH_SEQ_BASE {
            self.parked_order.retain(|&id| id != seq);
        }
    }

    fn segment_unit_bytes(&self) -> u64 {
        self.codec
            .segment_bytes_hint()
            .filter(|&b| b > 0)
            .unwrap_or(DEFAULT_SEGMENT_BYTES_ESTIMATE)
    }

    fn cursor_segment_bytes(&self, cursor: &Cursor<C::Segment>) -> u64 {
        if cursor.broken {
            return 0;
        }
        (cursor.remaining_segments() as u64).saturating_mul(self.segment_unit_bytes())
    }

    /// Estimated uncopied draft segment bytes retained across all currently
    /// parked closed synthetic cursors.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn parked_cursor_segment_bytes(&self) -> u64 {
        self.parked_cursor_segment_bytes_inner()
    }

    /// Estimated uncopied draft segment bytes retained across all currently
    /// parked closed synthetic cursors.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn parked_cursor_segment_bytes(&self) -> u64 {
        self.parked_cursor_segment_bytes_inner()
    }

    fn parked_cursor_segment_bytes_inner(&self) -> u64 {
        self.parked_order
            .iter()
            .filter_map(|seq| self.cursors.get(seq))
            .fold(0u64, |acc, cursor| {
                acc.saturating_add(self.cursor_segment_bytes(cursor))
            })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn parked_cursor_count(&self) -> usize {
        self.parked_order
            .iter()
            .filter(|seq| self.cursors.contains_key(seq))
            .count()
    }

    /// Iterate over all uncopied draft segments currently retained by unbroken
    /// cursors (open, closed, and parked synthetic cursors) so model-specific
    /// memory accounting can charge cursor-held snapshots without
    /// double-counting segments shared with RAM prefix states.
    pub(crate) fn retained_cursor_segments(&self) -> impl Iterator<Item = &C::Segment> {
        self.cursors
            .values()
            .filter(|cursor| !cursor.broken)
            .flat_map(|cursor| {
                let start = cursor.segments.saturating_sub(cursor.pending_base);
                cursor.pending.get(start..).unwrap_or(&[])
            })
    }

    fn park_closed_cursor(&mut self, mut cursor: Cursor<C::Segment>) {
        if cursor.broken || !cursor.closed {
            return;
        }
        cursor.release_copied_segments();
        if !Self::cursor_owes(&cursor) {
            return;
        }
        let mut new_seg_bytes = self.cursor_segment_bytes(&cursor);
        if new_seg_bytes > MAX_PARKED_CURSOR_SEGMENT_BYTES {
            cursor.clear_pending_segments();
            new_seg_bytes = 0;
            if !Self::cursor_owes(&cursor) {
                return;
            }
        }
        self.prune_parked_order();
        let mut parked_seg_bytes = self.parked_cursor_segment_bytes_inner();
        while self.parked_order.len() >= MAX_PARKED_CLOSED_CURSORS
            || (new_seg_bytes > 0
                && parked_seg_bytes.saturating_add(new_seg_bytes) > MAX_PARKED_CURSOR_SEGMENT_BYTES)
        {
            let Some(oldest) = self.parked_order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.cursors.remove(&oldest) {
                parked_seg_bytes =
                    parked_seg_bytes.saturating_sub(self.cursor_segment_bytes(&evicted));
            }
        }
        let Some(synth_seq) = self.alloc_synth_seq() else {
            return;
        };
        self.cursors.insert(synth_seq, cursor);
        self.parked_order.push_back(synth_seq);
    }

    fn start_inner(
        &mut self,
        seq: SeqId,
        lineage: &[u32],
        keys: &[Vec<u64>],
        hot: &[u64],
        salt: u64,
        segment_stride: usize,
    ) {
        let prev = self.cursors.remove(&seq);
        if lineage.len() < self.minimum {
            if let Some(prev) = prev {
                self.park_closed_cursor(prev);
            }
            return;
        }
        let blocks = hot.len().min(keys.len()).min(lineage.len() / C::BLOCK_ROWS);
        let lineage = lineage[..blocks * C::BLOCK_ROWS].to_vec();
        let fp = self.fingerprint;
        let line = Lineage {
            tokens: &lineage,
            extra_keys: keys,
            salt,
        };
        let cold = lineage_keys(ColdGroup::Kv, fp, line, C::BLOCK_ROWS as u32);
        let draft_chain = if self.codec.has_draft() {
            lineage_keys(ColdGroup::HybridDraft, fp, line, C::BLOCK_ROWS as u32)
        } else {
            Vec::new()
        };
        let kept = if C::EXTEND_CURSOR {
            match prev {
                Some(c)
                    if !c.broken
                        && c.segment_stride == segment_stride
                        && c.cold.len() <= cold.len()
                        && cold[..c.cold.len()] == c.cold[..] =>
                {
                    Some(c)
                }
                Some(c) => {
                    self.park_closed_cursor(c);
                    None
                }
                None => None,
            }
        } else {
            if let Some(c) = prev {
                self.park_closed_cursor(c);
            }
            None
        };
        let (registered, pending, pending_base, done, segments) =
            kept.map_or((0, Vec::new(), 0, 0, 0), |c| {
                (
                    c.registered,
                    c.pending,
                    c.pending_base,
                    c.blocks,
                    c.segments,
                )
            });
        self.cursors.insert(
            seq,
            Cursor {
                hot: hot[..blocks].to_vec(),
                lineage,
                cold,
                draft_chain,
                registered,
                pending,
                pending_base,
                segment_stride,
                blocks: done,
                segments,
                broken: false,
                closed: false,
                synced_after_close: false,
            },
        );
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn published(
        &mut self,
        store: &HybridStateStore<C::StoreState>,
        seq: SeqId,
        row: usize,
        segments: Option<&[C::Segment]>,
        replay: Option<EntryId>,
    ) {
        self.published_with_head(store, seq, row, segments, replay, false);
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn published_with_head(
        &mut self,
        store: &HybridStateStore<C::StoreState>,
        seq: SeqId,
        row: usize,
        segments: Option<&[C::Segment]>,
        replay: Option<EntryId>,
        head: bool,
    ) {
        self.published_with_head_inner(store, seq, row, segments, replay, head);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn published_with_head(
        &mut self,
        store: &HybridStateStore<C::StoreState>,
        seq: SeqId,
        row: usize,
        segments: Option<&[C::Segment]>,
        replay: Option<EntryId>,
        head: bool,
    ) {
        self.published_with_head_inner(store, seq, row, segments, replay, head);
    }

    fn published_with_head_inner(
        &mut self,
        store: &HybridStateStore<C::StoreState>,
        seq: SeqId,
        row: usize,
        segments: Option<&[C::Segment]>,
        replay: Option<EntryId>,
        head: bool,
    ) {
        if let Some(cursor) = self.cursors.get_mut(&seq) {
            if row > cursor.registered {
                cursor.registered = row;
                cursor.synced_after_close = false;
            }
            if let Some(segments) = segments
                && segments.len() > cursor.total_segments()
            {
                let start = cursor.segments.min(segments.len());
                cursor.pending = segments[start..].to_vec();
                cursor.pending_base = start;
                cursor.synced_after_close = false;
            }
        }
        let Some(id) = replay else {
            return;
        };
        if let Some(existing) = self.points.iter_mut().find(|point| point.id == id) {
            if head {
                existing.head = true;
            }
            return;
        }
        if !self.closer.tier.is_open()
            || row < self.minimum
            || store.get(id).is_none_or(|entry| entry.disk().is_some())
            || self.lane.pending.is_some_and(|(pending, _)| pending == id)
        {
            return;
        }
        if !self.copying() {
            let points = std::mem::take(&mut self.points);
            for point in points {
                let gone = store.get(point.id).is_none_or(|entry| {
                    entry.checkpoint() || (!point.head && self.codec.is_superseded(store, point.id))
                });
                if gone {
                    DiskTelemetry::bump(&self.telemetry.unneeded);
                } else {
                    self.points.push_back(point);
                }
            }
        }
        self.points.push_back(Point {
            id,
            due: Instant::now() + self.delay,
            head,
        });
        self.sync_waiting();
    }

    pub(crate) fn cut(&mut self, seq: SeqId, len: usize) {
        if let Some(cursor) = self.cursors.get_mut(&seq)
            && cursor.registered > len
            && cursor.blocks < (cursor.registered / C::BLOCK_ROWS).min(cursor.cold.len())
        {
            cursor.broken = true;
            cursor.clear_pending_segments();
        }
    }

    fn owes(&self, seq: SeqId) -> bool {
        self.cursors.get(&seq).is_some_and(Self::cursor_owes)
    }

    /// Captures all remaining owed KV blocks and draft segments of `seq` into
    /// the bounded host parker queue (`QUEUE_BYTES`) even while peer SSD reads
    /// hold `read_waiters > 0` (GPU -> host RAM copy does not contend with SSD
    /// I/O, and the parker thread pauses SSD offers while `read_waiters > 0`).
    /// Intended for pre-eviction drain right before releasing `seq`'s block
    /// table so its finished cursor is not marked broken.
    pub(crate) fn drain_seq_now(&mut self, seq: SeqId, source: &mut dyn Blocks) -> usize {
        let copied = self.top_up_with_opts(seq, source, false, true, false, None);
        if self
            .cursors
            .get(&seq)
            .is_some_and(|c| c.closed && !Self::cursor_owes(c))
        {
            self.remove_cursor(seq);
        }
        if copied > 0 {
            if !self.points.is_empty() {
                self.drained_points_pending = true;
            }
            self.store_plan();
        }
        copied
    }

    pub(crate) fn top_up(&mut self, seq: SeqId, source: &mut dyn Blocks) {
        self.top_up_inner(seq, source, false, false, None);
    }

    /// Zero-blocking `StorageModeShared` top-up helper for callers on the
    /// model thread (macOS unified memory): pins `Arc<PhysicalBlock>`
    /// descriptors (`incref`, capped at [`MAX_PINNED_BLOCKS`]) and hands them
    /// to the parker thread so `LayerKVPool::read_block_all_layers_into` runs
    /// off `mlx-model`. When `gpu_already_synced` is `true`, the adapter is
    /// not GPU-sync-faulted, no lazy pool writes are pending, and the pool is
    /// all-shared, skips the redundant GPU synchronize in `PoolBlocks::begin`.
    /// Falls back cleanly to the synchronous path on non-shared pools.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn top_up_shared(
        &mut self,
        seq: SeqId,
        adapter: &mut PagedKVCacheAdapter,
        gpu_already_synced: bool,
    ) {
        self.top_up_shared_inner(seq, adapter, gpu_already_synced);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn top_up_shared(
        &mut self,
        seq: SeqId,
        adapter: &mut PagedKVCacheAdapter,
        gpu_already_synced: bool,
    ) {
        self.top_up_shared_inner(seq, adapter, gpu_already_synced);
    }

    fn top_up_shared_inner(
        &mut self,
        seq: SeqId,
        adapter: &mut PagedKVCacheAdapter,
        gpu_already_synced: bool,
    ) {
        if adapter.is_gpu_sync_faulted() {
            return;
        }
        let skip_begin = gpu_already_synced
            && adapter.layer_kv_pool().is_all_shared()
            && adapter.pending_pool_write_arrays_for_eval().is_empty();
        let mut source = PoolBlocks(adapter);
        self.top_up_inner(seq, &mut source, false, skip_begin, None);
    }

    fn top_up_inner(
        &mut self,
        seq: SeqId,
        source: &mut dyn Blocks,
        force: bool,
        skip_begin: bool,
        max_blocks: Option<usize>,
    ) -> usize {
        self.top_up_with_opts(seq, source, force, force, skip_begin, max_blocks)
    }

    fn top_up_with_opts(
        &mut self,
        seq: SeqId,
        source: &mut dyn Blocks,
        force: bool,
        ignore_read_waiters: bool,
        skip_begin: bool,
        max_blocks: Option<usize>,
    ) -> usize {
        if (!ignore_read_waiters && self.has_read_waiters())
            || !self.closer.tier.is_open()
            || !self.copying()
            || !self.owes(seq)
        {
            return 0;
        }
        let queue_bytes = self.queue_bytes();
        let (mut bytes, mut pinned) = {
            let slot = self.parker.lock();
            (slot.item_bytes, slot.pinned_blocks)
        };
        if bytes >= queue_bytes {
            return 0;
        }
        let fp = self.fingerprint;
        let fixed_layout = self.codec.block_layout();
        let est_block_bytes = fixed_layout
            .as_ref()
            .and_then(|l| {
                (l.key_bytes_per_layer as u64)
                    .checked_add(l.value_bytes_per_layer as u64)?
                    .checked_mul(u64::from(l.num_layers))
            })
            .or_else(|| source.block_bytes_hint())
            .filter(|&b| b > 0);
        let use_shared_pin = source.supports_shared_pin();
        let max_pinned = source.max_pinned_blocks();
        let Some(cursor) = self.cursors.get_mut(&seq) else {
            return 0;
        };
        let target = (cursor.registered / C::BLOCK_ROWS).min(cursor.cold.len());
        let mut items: Vec<ParkerItem> = Vec::new();
        let mut begun = skip_begin;
        let mut index_poisoned = false;
        let mut expanded_while_capped = false;
        let mut copied_units = 0usize;
        'blocks: while cursor.blocks < target
            && bytes < queue_bytes
            && max_blocks.is_none_or(|limit| copied_units < limit)
        {
            let can_queue = !use_shared_pin || pinned < max_pinned || force;
            let remaining = target - cursor.blocks;
            let batch_len = if !can_queue && !expanded_while_capped {
                1
            } else {
                TOP_UP_PROBE_BATCH.min(remaining)
            };
            let start = cursor.blocks;
            let Some((present, batch_epoch)) = self
                .manager
                .contains_many_in(ColdGroup::Kv, &cursor.cold[start..start + batch_len])
            else {
                index_poisoned = true;
                break 'blocks;
            };
            #[cfg(test)]
            {
                self.top_up_probe_keys
                    .set(self.top_up_probe_keys.get() + batch_len);
                self.top_up_probe_batches
                    .set(self.top_up_probe_batches.get() + 1);
            }
            let batch_end = present.len();
            let mut offset = 0usize;
            while offset < batch_end {
                if bytes >= queue_bytes || max_blocks.is_some_and(|limit| copied_units >= limit) {
                    break 'blocks;
                }
                let is_present = present[offset];
                let i = cursor.blocks;
                if is_present {
                    cursor.blocks += 1;
                    offset += 1;
                    if !can_queue {
                        expanded_while_capped = true;
                    }
                    continue;
                }
                if use_shared_pin && pinned >= max_pinned && !force {
                    // Pinned-block cap reached during normal top-up: leave the
                    // remaining blocks on the cursor so the parker wakes us once
                    // pinned slots free, keeping `mlx-model` zero-copy.
                    break 'blocks;
                }
                if !begun {
                    if !source.begin(&cursor.lineage) {
                        debug_assert!(items.is_empty());
                        return 0;
                    }
                    begun = true;
                    if cursor.closed {
                        cursor.synced_after_close = true;
                    }
                }
                if use_shared_pin && pinned < max_pinned {
                    let Some(pinned_src) = source.pin_shared_block(i, cursor.hot[i]) else {
                        cursor.broken = true;
                        break 'blocks;
                    };
                    let layout = fixed_layout.clone().unwrap_or(pinned_src.layout);
                    let item_bytes = pinned_src.bytes;
                    let item = ParkerItem::Pinned(PinnedBlockJob {
                        pinned: pinned_src.pinned,
                        pool: pinned_src.pool,
                        key: cursor.cold[i],
                        fingerprint: fp,
                        tokens: cursor.lineage[i * C::BLOCK_ROWS..(i + 1) * C::BLOCK_ROWS].to_vec(),
                        layout,
                        bytes: item_bytes,
                    });
                    bytes += item_bytes;
                    pinned += 1;
                    copied_units += 1;
                    items.push(item);
                    cursor.blocks += 1;
                    offset += 1;
                    if offset < batch_end
                        && bytes < queue_bytes
                        && max_blocks.is_none_or(|limit| copied_units < limit)
                    {
                        match self.manager.removal_epoch() {
                            Some(epoch) if epoch == batch_epoch => {}
                            Some(_) => break,
                            None => {
                                index_poisoned = true;
                                break 'blocks;
                            }
                        }
                    }
                    continue;
                }
                let remaining_budget = max_blocks.map(|limit| limit.saturating_sub(copied_units));
                let mut batch_req: Vec<(usize, u64)> = Vec::new();
                if let Some(est_bb) = est_block_bytes {
                    let mut planned_bytes = bytes;
                    let mut scan = offset;
                    while scan < batch_end
                        && !present[scan]
                        && planned_bytes < queue_bytes
                        && remaining_budget.is_none_or(|rem| batch_req.len() < rem)
                    {
                        let block_idx = cursor.blocks + (scan - offset);
                        batch_req.push((block_idx, cursor.hot[block_idx]));
                        planned_bytes = planned_bytes.saturating_add(est_bb);
                        scan += 1;
                    }
                } else {
                    batch_req.push((i, cursor.hot[i]));
                }
                let req_len = batch_req.len();
                let batch_layers = if req_len == 1 {
                    let (bi, hot) = batch_req[0];
                    let Some(layers) = source.block(bi, hot) else {
                        cursor.broken = true;
                        break 'blocks;
                    };
                    vec![layers]
                } else {
                    source.blocks_batch(&batch_req)
                };
                let got_len = batch_layers.len();
                for ((bi, _), layers) in batch_req.into_iter().zip(batch_layers) {
                    let Some(layout) = fixed_layout.clone().or_else(|| source.layout(&layers))
                    else {
                        cursor.broken = true;
                        break 'blocks;
                    };
                    let item = ParkerItem::Ready(ColdObject::Block(ColdCacheBlock {
                        key: cursor.cold[bi],
                        fingerprint: fp,
                        tokens: cursor.lineage[bi * C::BLOCK_ROWS..(bi + 1) * C::BLOCK_ROWS]
                            .to_vec(),
                        layout,
                        layers,
                    }));
                    bytes += parker_item_bytes(&item);
                    copied_units += 1;
                    items.push(item);
                    cursor.blocks += 1;
                    offset += 1;
                }
                if got_len < req_len {
                    cursor.broken = true;
                    break 'blocks;
                }
                if offset < batch_end
                    && bytes < queue_bytes
                    && max_blocks.is_none_or(|limit| copied_units < limit)
                {
                    match self.manager.removal_epoch() {
                        Some(epoch) if epoch == batch_epoch => {}
                        Some(_) => break,
                        None => {
                            index_poisoned = true;
                            break 'blocks;
                        }
                    }
                }
            }
        }
        let stride = cursor.segment_stride;
        let seg_format = self.codec.segment_format();
        let est_seg_bytes = self.codec.segment_bytes_hint().filter(|&b| b > 0);
        'segments: while !index_poisoned
            && !cursor.broken
            && cursor.remaining_segments() > 0
            && bytes < queue_bytes
            && max_blocks.is_none_or(|limit| copied_units < limit)
        {
            let remaining = cursor.remaining_segments();
            let batch_len = TOP_UP_PROBE_BATCH.min(remaining);
            let start = cursor.segments;
            let mut batch_keys = Vec::with_capacity(batch_len);
            let mut invalid_at: Option<usize> = None;
            for offset in 0..batch_len {
                let k = start + offset;
                if let Some(key) = draft_segment_key(
                    fp,
                    &cursor.draft_chain,
                    &cursor.lineage,
                    C::BLOCK_ROWS,
                    stride,
                    k,
                ) {
                    batch_keys.push(key);
                } else {
                    invalid_at = Some(offset);
                    break;
                }
            }
            if batch_keys.is_empty() {
                cursor.broken = true;
                break 'segments;
            }
            let Some((present, batch_epoch)) = self
                .manager
                .contains_many_in(ColdGroup::HybridDraft, &batch_keys)
            else {
                break 'segments;
            };
            #[cfg(test)]
            {
                self.top_up_probe_keys
                    .set(self.top_up_probe_keys.get() + batch_keys.len());
                self.top_up_probe_batches
                    .set(self.top_up_probe_batches.get() + 1);
            }
            let batch_end = present.len();
            let mut offset = 0usize;
            while offset < batch_end {
                if bytes >= queue_bytes || max_blocks.is_some_and(|limit| copied_units >= limit) {
                    break 'segments;
                }
                if present[offset] {
                    cursor.segments += 1;
                    offset += 1;
                    continue;
                }
                let remaining_budget = max_blocks.map(|limit| limit.saturating_sub(copied_units));
                let run_start = offset;
                let mut run_len = 0usize;
                if let Some(est_sb) = est_seg_bytes {
                    let mut planned_bytes = bytes;
                    let mut scan = offset;
                    while scan < batch_end
                        && !present[scan]
                        && planned_bytes < queue_bytes
                        && remaining_budget.is_none_or(|rem| run_len < rem)
                    {
                        planned_bytes = planned_bytes.saturating_add(est_sb);
                        scan += 1;
                        run_len += 1;
                    }
                } else {
                    run_len = 1;
                }
                let seg_start = cursor.segments;
                let Some(rel_start) = seg_start.checked_sub(cursor.pending_base) else {
                    cursor.broken = true;
                    break 'segments;
                };
                let Some(seg_slice) = cursor
                    .pending
                    .get(rel_start..rel_start.saturating_add(run_len))
                else {
                    cursor.broken = true;
                    break 'segments;
                };
                let payloads = if run_len == 1 {
                    let Some(seg) = seg_slice.first() else {
                        cursor.broken = true;
                        break 'segments;
                    };
                    let Some(payload) = self.codec.encode_segment(stride, seg).ok().flatten()
                    else {
                        cursor.broken = true;
                        break 'segments;
                    };
                    vec![payload]
                } else {
                    let Some(payloads) = self
                        .codec
                        .encode_segments_batch(stride, seg_slice)
                        .ok()
                        .flatten()
                    else {
                        cursor.broken = true;
                        break 'segments;
                    };
                    if payloads.len() != run_len {
                        cursor.broken = true;
                        break 'segments;
                    }
                    payloads
                };
                for (j, payload) in payloads.into_iter().enumerate() {
                    let k = seg_start + j;
                    let key = batch_keys[run_start + j];
                    let Some(layout) = segment_sidecar_layout(
                        ColdGroup::HybridDraft,
                        (k + 1) * stride,
                        seg_format,
                        k + 1,
                        stride,
                        payload.len(),
                    ) else {
                        cursor.broken = true;
                        break 'segments;
                    };
                    let object = ColdSidecar {
                        key,
                        fingerprint: fp,
                        layout,
                        tensors: vec![payload],
                    };
                    let item = ParkerItem::Ready(ColdObject::Sidecar(object));
                    bytes += parker_item_bytes(&item);
                    copied_units += 1;
                    items.push(item);
                    cursor.segments += 1;
                    offset += 1;
                }
                if offset < batch_end
                    && bytes < queue_bytes
                    && max_blocks.is_none_or(|limit| copied_units < limit)
                {
                    match self.manager.removal_epoch() {
                        Some(epoch) if epoch == batch_epoch => {}
                        Some(_) => break,
                        None => break 'segments,
                    }
                }
            }
            if invalid_at.is_some()
                && offset == batch_end
                && bytes < queue_bytes
                && max_blocks.is_none_or(|limit| copied_units < limit)
            {
                cursor.broken = true;
                break 'segments;
            }
        }
        if cursor.broken {
            cursor.clear_pending_segments();
        } else {
            cursor.release_copied_segments();
        }
        if items.is_empty() {
            return copied_units;
        }
        self.work_queued_since_plan = true;
        let mut slot = self.parker.lock();
        for item in items {
            slot.item_bytes += parker_item_bytes(&item);
            if matches!(item, ParkerItem::Pinned(_)) {
                slot.pinned_blocks += 1;
            }
            slot.items.push_back(item);
            self.telemetry.owed.fetch_add(1, Ordering::Relaxed);
        }
        self.parker.wake.notify_all();
        copied_units
    }

    /// Move a finished turn's final state point to the front of the write
    /// queue with `due = now` so a persistent tier starts writing it on the
    /// next `pass()` without waiting [`DELAY`] (10 s) behind non-final
    /// intermediate points (which remain delayed so `is_superseded` can still
    /// drop them before any SSD write).
    pub(crate) fn expedite_point(&mut self, id: EntryId) {
        if !self.persistent {
            return;
        }
        if let Some(pos) = self.points.iter().position(|point| point.id == id)
            && let Some(mut point) = self.points.remove(pos)
        {
            point.due = Instant::now();
            self.points.push_front(point);
        }
    }

    pub(crate) fn close(&mut self, seq: SeqId) {
        if let Some(cursor) = self.cursors.get_mut(&seq)
            && !cursor.closed
        {
            cursor.closed = true;
            cursor.synced_after_close = false;
            cursor.release_copied_segments();
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_open_cursor(&self, seq: SeqId) -> bool {
        self.cursors.get(&seq).is_some_and(|c| !c.closed)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_open_cursor(&self, seq: SeqId) -> bool {
        self.cursors.get(&seq).is_some_and(|c| !c.closed)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn cursor_count(&self) -> usize {
        self.cursors.len()
    }

    fn top_up_all(&mut self, source: &mut dyn Blocks, force: bool) {
        if !force && self.has_read_waiters() {
            return;
        }
        let use_shared_pin = source.supports_shared_pin();
        let owing: Vec<SeqId> = self
            .cursors
            .keys()
            .copied()
            .filter(|&seq| self.owes(seq))
            .collect();
        for seq in owing {
            let skip_begin = use_shared_pin
                && self
                    .cursors
                    .get(&seq)
                    .is_some_and(|c| c.closed && c.synced_after_close);
            self.top_up_inner(seq, source, force, skip_begin, None);
            // If a closed cursor on a shared-pin pool hit `max_pinned` or
            // `queue_bytes` backpressure before `top_up_inner` called
            // `source.begin`, synchronize once here (on turn close / idle pass)
            // so subsequent `poll_landings` calls can pin its remaining blocks
            // off-thread with zero GPU sync.
            if use_shared_pin
                && self.closer.tier.is_open()
                && self.copying()
                && self.owes(seq)
                && let Some(cursor) = self.cursors.get_mut(&seq)
                && cursor.closed
                && !cursor.synced_after_close
                && source.begin(&cursor.lineage)
            {
                cursor.synced_after_close = true;
            }
        }
        let open = self.closer.tier.is_open() && self.copying();
        let done: Vec<SeqId> = self
            .cursors
            .iter()
            .filter(|(_, cursor)| cursor.closed)
            .map(|(&seq, _)| seq)
            .filter(|&seq| !open || !self.owes(seq))
            .collect();
        for seq in done {
            self.remove_cursor(seq);
        }
    }

    pub(crate) fn step(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
    ) -> bool {
        let landed = self.take_landings(store);
        if let Some(deadline) = self.take_close() {
            self.flush_points(store, source, deadline);
            return landed;
        }
        let now = Instant::now();
        if landed || now >= self.step_after {
            self.pass(store, source, now);
        }
        landed
    }

    /// Non-blocking tick during active turns: drain completed background
    /// landings and evictions (plus honour shutdown close flushes) without
    /// running `top_up_all` on open cursors, avoiding mid-decode GPU
    /// `synchronize()` + D2H KV block copy stalls.
    ///
    /// On `StorageModeShared` (`source.supports_shared_pin()`), closed cursors
    /// that already completed a post-close GPU sync (`synced_after_close`) are
    /// drained via `top_up_inner(..., force=false, skip_begin=true)` (zero GPU
    /// sync and zero D2H memcpy on the model thread — only `incref` up to
    /// `max_pinned_blocks` and hand off to the parker thread) and cleaned up
    /// once `!self.owes(seq)`.
    ///
    /// Non-encoding half of [`Self::poll_landings`]: settles landings, checks
    /// for a close flush, applies evictions, drains closed shared-pin cursors
    /// without GPU syncs, and judges owed chains. Returns `(landed, pending)`
    /// where `pending` is `Some` iff the caller must follow up with
    /// [`Self::finish_poll_landings`] (allowing callers such as Qwen4 to build
    /// transient draft-window encode maps lazily ONLY when an encode will
    /// actually run, with zero TOCTOU gap on `Instant::now()` or `closing`).
    pub(crate) fn begin_poll_landings(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
    ) -> (bool, Option<PollLandingsEncode>) {
        let landed = self.take_landings(store);
        if let Some(deadline) = self.take_close() {
            return (landed, Some(PollLandingsEncode::CloseFlush { deadline }));
        }
        self.take_evictions(store);
        let mut cursor_progressed = false;
        if source.supports_shared_pin() && !self.has_read_waiters() {
            let open = self.closer.tier.is_open() && self.copying();
            if open {
                let closed_synced_owing: Vec<SeqId> = self
                    .cursors
                    .iter()
                    .filter(|&(&seq, cursor)| {
                        cursor.closed && cursor.synced_after_close && self.owes(seq)
                    })
                    .map(|(&seq, _)| seq)
                    .collect();
                if !closed_synced_owing.is_empty() {
                    let queue_bytes = self.queue_bytes();
                    let max_pinned = source.max_pinned_blocks();
                    let (item_bytes, pinned_blocks) = {
                        let slot = self.parker.lock();
                        (slot.item_bytes, slot.pinned_blocks)
                    };
                    if item_bytes < queue_bytes {
                        for seq in closed_synced_owing {
                            let needs_pin = self.cursors.get(&seq).is_some_and(|c| {
                                let target = (c.registered / C::BLOCK_ROWS).min(c.cold.len());
                                c.blocks < target
                            });
                            if needs_pin && pinned_blocks >= max_pinned {
                                continue;
                            }
                            let before = self
                                .cursors
                                .get(&seq)
                                .map(|c| (c.blocks, c.segments, c.remaining_segments(), c.broken));
                            self.top_up_inner(seq, source, false, true, None);
                            let after = self
                                .cursors
                                .get(&seq)
                                .map(|c| (c.blocks, c.segments, c.remaining_segments(), c.broken));
                            if after != before {
                                cursor_progressed = true;
                            }
                        }
                    }
                }
            }
            let done: Vec<SeqId> = self
                .cursors
                .iter()
                .filter(|(_, cursor)| cursor.closed && cursor.synced_after_close)
                .map(|(&seq, _)| seq)
                .filter(|&seq| !open || !self.owes(seq))
                .collect();
            for seq in done {
                self.remove_cursor(seq);
                cursor_progressed = true;
            }
        }
        let now = Instant::now();
        let writer_progressed = !self.owed.is_empty()
            && self.manager.block_writer_completed_seq() != self.last_judged_writer_seq;
        let periodic_owed = !self.owed.is_empty() && now >= self.step_after;
        let due_point_ready = self.drained_points_pending
            && !self.has_read_waiters()
            && (self.persistent || self.copying())
            && self.lane.staging.is_some()
            && now >= self.step_after
            && self.points.front().is_some_and(|point| point.due <= now);
        let progressed =
            landed || cursor_progressed || writer_progressed || periodic_owed || due_point_ready;
        if progressed {
            self.judge_owed(store, now);
            if cursor_progressed || periodic_owed || due_point_ready {
                self.step_after = now + STEP_TOP_UP;
            }
            self.store_plan();
        }
        if progressed
            && !self.has_read_waiters()
            && self.lane.staging.is_some()
            && self.points.front().is_some_and(|point| point.due <= now)
        {
            return (landed, Some(PollLandingsEncode::DuePoints { now }));
        }
        (landed, None)
    }

    /// Non-blocking check for a pending shutdown request (`Closer::close()`).
    pub(crate) fn take_close_request(&mut self) -> Option<Instant> {
        self.take_close()
    }

    /// Completes the state-encoding step returned by [`Self::begin_poll_landings`].
    ///
    /// Returns `Some(deadline)` if a shutdown request (`Closer::close()`)
    /// arrived while the caller was preparing sidecars for `DuePoints` and the
    /// routine write was skipped so the caller can prepare close-flush sidecars
    /// and re-invoke with [`PollLandingsEncode::CloseFlush`].
    pub(crate) fn finish_poll_landings(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
        pending: PollLandingsEncode,
    ) -> Option<Instant> {
        match pending {
            PollLandingsEncode::CloseFlush { deadline } => {
                self.flush_points(store, source, deadline);
                None
            }
            PollLandingsEncode::DuePoints { now } => {
                if let Some(deadline) = self.take_close() {
                    return Some(deadline);
                }
                self.due_points(store, now);
                // Pace retries of blocked/in-use due points to `STEP_TOP_UP`
                // so active decode polls never spin calling `due_points` /
                // sidecar packing on every tick.
                if !self.points.is_empty() {
                    self.step_after = now + STEP_TOP_UP;
                }
                self.store_plan();
                None
            }
        }
    }

    /// When a state write lands, a closed cursor progresses, or the cold block
    /// writer advances while `self.owed` is non-empty, runs `judge_owed`,
    /// dispatches already-due queued states if staging is free, and refreshes
    /// the parker plan.
    pub(crate) fn poll_landings(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
    ) -> bool {
        let (landed, pending) = self.begin_poll_landings(store, source);
        if let Some(pending) = pending
            && let Some(deadline) = self.finish_poll_landings(store, source, pending)
        {
            let _ = self.finish_poll_landings(
                store,
                source,
                PollLandingsEncode::CloseFlush { deadline },
            );
        }
        landed
    }

    /// Whether any closed cursor still owes blocks or segments and the
    /// periodic [`STEP_TOP_UP`] closed-drain cadence has elapsed.
    ///
    /// Runs even when [`Self::has_read_waiters`] is true: capturing closed
    /// cursors' GPU blocks/segments into the bounded host RAM parker queue
    /// (`QUEUE_BYTES`) does not touch SSD I/O (the parker thread pauses SSD
    /// offers while `read_waiters > 0`, and `due_points` stays gated on
    /// `has_read_waiters()`).
    pub(crate) fn closed_step_due(&self) -> bool {
        self.closer.tier.is_open()
            && self.copying()
            && Instant::now() >= self.closed_step_after
            && self
                .cursors
                .iter()
                .any(|(&seq, cursor)| cursor.closed && self.owes(seq))
    }

    /// Bounded writeback pass for **closed** cursors while peer turns remain
    /// active on discrete-VRAM backends (`!source.supports_shared_pin()`):
    /// drains completed landings, honors shutdown flushes, runs evictions /
    /// `judge_owed` / `due_points`, and copies at most `max_blocks` combined
    /// KV blocks + draft segments total across closed owing cursors into the
    /// bounded host parker queue (using batched `blocks_batch` /
    /// `encode_segments_batch` D2H, even while peer SSD reads hold
    /// `read_waiters > 0`), leaving open active peer cursors completely
    /// untouched.
    pub(crate) fn step_closed_bounded(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
        max_blocks: usize,
    ) -> bool {
        let landed = self.take_landings(store);
        if let Some(deadline) = self.take_close() {
            self.flush_points(store, source, deadline);
            return landed;
        }
        let now = Instant::now();
        self.step_after = now + STEP_TOP_UP;
        self.closed_step_after = now + STEP_TOP_UP;
        self.take_evictions(store);
        self.judge_owed(store, now);
        self.due_points(store, now);
        let use_shared_pin = source.supports_shared_pin();
        let open = self.closer.tier.is_open() && self.copying();
        if open {
            let mut remaining_blocks = max_blocks;
            let mut closed_owing: Vec<SeqId> = self
                .cursors
                .iter()
                .filter(|&(&seq, cursor)| cursor.closed && self.owes(seq))
                .map(|(&seq, _)| seq)
                .collect();
            closed_owing.sort_unstable();
            for seq in closed_owing {
                let skip_begin = use_shared_pin
                    && self
                        .cursors
                        .get(&seq)
                        .is_some_and(|c| c.closed && c.synced_after_close);
                let copied = self.top_up_with_opts(
                    seq,
                    source,
                    false,
                    true,
                    skip_begin,
                    Some(remaining_blocks),
                );
                remaining_blocks = remaining_blocks.saturating_sub(copied);
                if use_shared_pin
                    && self.closer.tier.is_open()
                    && self.copying()
                    && self.owes(seq)
                    && let Some(cursor) = self.cursors.get_mut(&seq)
                    && cursor.closed
                    && !cursor.synced_after_close
                    && source.begin(&cursor.lineage)
                {
                    cursor.synced_after_close = true;
                }
                if remaining_blocks == 0 {
                    break;
                }
            }
        }
        let done: Vec<SeqId> = self
            .cursors
            .iter()
            .filter(|(_, cursor)| cursor.closed)
            .map(|(&seq, _)| seq)
            .filter(|&seq| !open || !self.owes(seq))
            .collect();
        for seq in done {
            self.remove_cursor(seq);
        }
        self.store_plan();
        landed
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn step_now(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
    ) {
        self.step_now_inner(store, source);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn step_now(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
    ) {
        self.step_now_inner(store, source);
    }

    fn step_now_inner(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
    ) {
        self.take_landings(store);
        if let Some(deadline) = self.take_close() {
            self.flush_points(store, source, deadline);
            return;
        }
        self.pass(store, source, Instant::now());
    }

    fn take_close(&mut self) -> Option<Instant> {
        if !self.closer.closing.swap(false, Ordering::AcqRel) {
            return None;
        }
        Some(self.parker.lock().closing.unwrap_or_else(Instant::now))
    }

    fn pass(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
        now: Instant,
    ) {
        self.step_after = now + STEP_TOP_UP;
        self.closed_step_after = now + STEP_TOP_UP;
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.step_runs += 1;
        }
        self.take_evictions(store);
        self.judge_owed(store, now);
        self.due_points(store, now);
        self.top_up_all(source, false);
        self.store_plan();
    }

    fn take_evictions(&mut self, store: &mut HybridStateStore<C::StoreState>) {
        let evicted = self.manager.take_evicted();
        if evicted.is_empty() {
            return;
        }
        let pending = self.lane.pending.map(|(_, key)| key);
        let hit: Vec<(EntryId, bool)> = store
            .entries()
            .filter(|entry| {
                entry.disk().is_some_and(|copy| {
                    copy.landed && Some(copy.key) != pending && evicted.contains(&copy.key)
                })
            })
            .map(|entry| (entry.id(), entry.ram().is_some()))
            .collect();
        for (id, in_memory) in hit {
            if in_memory {
                store.set_disk(id, None);
            } else {
                store.remove(id);
            }
        }
        self.owed.retain(|owed| !evicted.contains(&owed.key));
    }

    fn store_plan(&mut self) {
        let states_owed = !self.owed.is_empty();
        let owing =
            states_owed || (self.copying() && self.cursors.keys().any(|&seq| self.owes(seq)));
        let mut next_due = None;
        if self.lane.staging.is_some() && self.copying() {
            next_due = self.points.front().map(|point| point.due);
        }
        for owed in &self.owed {
            if let Some(stuck) = owed.stuck {
                let due = stuck + self.give_up;
                next_due = Some(next_due.map_or(due, |next: Instant| next.min(due)));
            }
        }
        let new_work_queued = std::mem::take(&mut self.work_queued_since_plan);
        let has_closed_owing = self.copying()
            && self
                .cursors
                .iter()
                .any(|(&seq, cursor)| cursor.closed && self.owes(seq));
        let next_step = Some(if has_closed_owing {
            self.step_after.min(self.closed_step_after)
        } else {
            self.step_after
        });
        let mut slot = self.parker.lock();
        let prev = slot.plan;
        let prev_states_owed = slot.states_owed;
        slot.states_owed = states_owed;

        let has_pending_work = owing || next_due.is_some();
        let plan_changed =
            prev.owing != owing || prev_states_owed != states_owed || prev.next_due != next_due;
        let need_next_wake = has_pending_work && slot.woke == prev.epoch;
        let bump_epoch = has_pending_work && (plan_changed || new_work_queued || need_next_wake);

        if bump_epoch {
            slot.plan = Plan {
                epoch: prev.epoch + 1,
                next_due,
                owing,
                next_step,
                wake_at: prev.wake_at,
            };
            self.parker.wake.notify_all();
        } else {
            slot.plan.next_due = next_due;
            slot.plan.owing = owing;
            slot.plan.next_step = next_step;
            slot.plan.wake_at = prev.wake_at;
        }
        drop(slot);
        self.sync_waiting();
    }

    fn take_landings(&mut self, store: &mut HybridStateStore<C::StoreState>) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if self.hold_landings {
            return false;
        }
        let mut any = false;
        while let Ok(landing) = self.lane.landed_rx.try_recv() {
            self.settle_landing(store, landing);
            any = true;
        }
        if any {
            self.sync_waiting();
        }
        any
    }

    fn settle_landing(&mut self, store: &mut HybridStateStore<C::StoreState>, landing: Landed) {
        let Landed::State { key, ok, payload } = landing else {
            return;
        };
        self.lane.staging = Some(payload);
        let Some((id, pending)) = self.lane.pending else {
            return;
        };
        if pending != key {
            return;
        }
        self.lane.pending = None;
        let ours = store
            .get(id)
            .and_then(|entry| entry.disk())
            .is_some_and(|copy| copy.key == key);
        if ok {
            #[cfg(any(test, feature = "test-hooks"))]
            self.landed_states.push(key);
            match store.disk_mut(id) {
                Some(copy) if ours => copy.landed = true,
                _ => self.remove_object(&key),
            }
        } else {
            if ours {
                store.set_disk(id, None);
                if store.get(id).is_some_and(|entry| entry.ram().is_none()) {
                    store.remove(id);
                }
            }
            self.owed.retain(|owed| owed.key != key);
            DiskTelemetry::bump(&self.telemetry.refused);
        }
    }

    fn judge_owed(&mut self, store: &mut HybridStateStore<C::StoreState>, now: Instant) {
        if self.owed.is_empty() {
            return;
        }
        // Snapshot in-flight objects (queued/Copying items, `offering_block`,
        // and unretired `offered_blocks` still in the cold writer) BEFORE
        // probing `self.manager.contains_in` below. Because an entry is only
        // retired from `offered_blocks` after the writer has committed it to
        // `self.manager`, any block still queued/writing in the cold writer
        // must appear in either `pending_objects` or `self.manager`.
        let (parker_idle, pending_objects) = {
            let mut slot = self.parker.lock();
            let completed_seq = self.manager.block_writer_completed_seq();
            self.last_judged_writer_seq = completed_seq;
            slot.prune_offered_blocks(completed_seq);
            let idle = slot.item_bytes == 0 && slot.offering_block.is_none();
            let mut pending_objects = HashSet::new();
            for item in &slot.items {
                pending_objects.insert(parker_item_object_key(item));
            }
            if let Some(obj) = slot.offering_block {
                pending_objects.insert(obj);
            }
            for &(key, group, writer_seq) in &slot.offered_blocks {
                if writer_seq > completed_seq {
                    pending_objects.insert((key, group));
                }
            }
            (idle, pending_objects)
        };
        let quiet =
            (!self.copying() || !self.cursors.keys().any(|&seq| self.owes(seq))) && parker_idle;
        let pending = self.lane.pending.map(|(_, key)| key);
        let mut kept = Vec::with_capacity(self.owed.len());
        for mut owed in std::mem::take(&mut self.owed) {
            let copy = store
                .get(owed.id)
                .and_then(|entry| entry.disk())
                .filter(|copy| copy.key == owed.key)
                .copied();
            let Some(copy) = copy else {
                if pending != Some(owed.key) {
                    self.remove_object(&owed.key);
                }
                continue;
            };
            while let Some((key, group)) = owed.needs.get(owed.landed) {
                if !self.manager.contains_in(key, *group) {
                    break;
                }
                owed.landed += 1;
            }
            if owed.landed == owed.needs.len() {
                if copy.landed {
                    // Verify the COMPLETE SSD chain (state blob + every KV block
                    // + every draft segment) in a single index lock acquisition
                    // before clearing `chain_owed = false`, so an earlier block
                    // evicted while later blocks were landing is never missed.
                    let kv_keys: Vec<ColdCacheKey> = owed
                        .needs
                        .iter()
                        .filter_map(|&(key, group)| (group == ColdGroup::Kv).then_some(key))
                        .collect();
                    let draft_keys: Vec<ColdCacheKey> = owed
                        .needs
                        .iter()
                        .filter_map(|&(key, group)| {
                            (group == ColdGroup::HybridDraft).then_some(key)
                        })
                        .collect();
                    match self.manager.contains_all_groups_witness(&[
                        (ColdGroup::DFlash2State, std::slice::from_ref(&copy.key)),
                        (ColdGroup::Kv, kv_keys.as_slice()),
                        (ColdGroup::HybridDraft, draft_keys.as_slice()),
                    ]) {
                        Some((None, _)) => {
                            if let Some(copy) = store.disk_mut(owed.id) {
                                copy.chain_owed = false;
                            }
                            DiskTelemetry::bump(&self.telemetry.durable);
                            self.telemetry
                                .state_bytes_written
                                .fetch_add(owed.bytes, Ordering::Relaxed);
                            continue;
                        }
                        Some((Some((ColdGroup::DFlash2State, _)), _)) => {
                            store.set_disk(owed.id, None);
                            if store
                                .get(owed.id)
                                .is_some_and(|entry| entry.ram().is_none())
                            {
                                store.remove(owed.id);
                            }
                            DiskTelemetry::bump(&self.telemetry.refused);
                            continue;
                        }
                        Some((Some((missing_group, missing_key)), _)) => {
                            if let Some(pos) = owed
                                .needs
                                .iter()
                                .position(|&(k, g)| k == missing_key && g == missing_group)
                            {
                                owed.landed = pos;
                            } else {
                                owed.landed = 0;
                            }
                        }
                        None => {
                            owed.stuck = None;
                            kept.push(owed);
                            continue;
                        }
                    }
                } else {
                    owed.stuck = None;
                    kept.push(owed);
                    continue;
                }
            }
            let has_pending_missing = !pending_objects.is_empty()
                && owed.needs[owed.landed..]
                    .iter()
                    .enumerate()
                    .any(|(offset, &(key, group))| {
                        pending_objects.contains(&(key, group))
                            && (offset == 0 || !self.manager.contains_in(&key, group))
                    });
            if !quiet || has_pending_missing {
                owed.stuck = None;
                kept.push(owed);
                continue;
            }
            let since = *owed.stuck.get_or_insert(now);
            if now.saturating_duration_since(since) >= self.give_up {
                self.remove_object(&owed.key);
                store.set_disk(owed.id, None);
                if store
                    .get(owed.id)
                    .is_some_and(|entry| entry.ram().is_none())
                {
                    store.remove(owed.id);
                }
                DiskTelemetry::bump(&self.telemetry.refused);
                continue;
            }
            kept.push(owed);
        }
        self.owed = kept;
    }

    fn wanted(&self, store: &HybridStateStore<C::StoreState>, point: Point) -> bool {
        let Some(entry) = store.get(point.id) else {
            DiskTelemetry::bump(&self.telemetry.unneeded);
            return false;
        };
        if entry.checkpoint() || (!point.head && self.codec.is_superseded(store, point.id)) {
            DiskTelemetry::bump(&self.telemetry.unneeded);
            return false;
        }
        entry.disk().is_none()
    }

    fn due_points(&mut self, store: &mut HybridStateStore<C::StoreState>, now: Instant) {
        if self.has_read_waiters() {
            return;
        }
        let mut at = 0;
        while let Some(&point) = self.points.get(at) {
            if point.due > now {
                break;
            }
            if !self.wanted(store, point) {
                self.points.remove(at);
                continue;
            }
            if !self.persistent {
                let in_use = store
                    .get(point.id)
                    .is_some_and(|entry| store.in_use(entry.mark()));
                if in_use {
                    at += 1;
                    continue;
                }
                if !self.copying() {
                    break;
                }
            }
            if self.lane.staging.is_none() {
                break;
            }
            match self.write(store, point.id) {
                Written::Started => {
                    self.points.remove(at);
                    break;
                }
                Written::OnTier => {
                    self.points.remove(at);
                }
                Written::Refused => {
                    DiskTelemetry::bump(&self.telemetry.refused);
                    self.points.remove(at);
                }
                Written::Busy => break,
            }
        }
        if self.points.front().is_none_or(|point| point.due > now) {
            self.drained_points_pending = false;
        }
    }

    fn write(&mut self, store: &mut HybridStateStore<C::StoreState>, id: EntryId) -> Written {
        let room = if self.persistent {
            MakeRoom::Evict
        } else {
            MakeRoom::Refuse
        };
        self.write_with_room(store, id, room)
    }

    fn write_with_room(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        id: EntryId,
        room: MakeRoom,
    ) -> Written {
        if !self.closer.tier.is_open() {
            return Written::Refused;
        }
        let Some(entry) = store.get(id) else {
            return Written::Refused;
        };
        let Some(state) = entry.ram() else {
            return Written::Refused;
        };
        let row = entry.depth();
        if !self.codec.state_matches_lane(state, row) {
            return Written::Refused;
        }
        let lineage = Lineage {
            tokens: entry.tokens(),
            extra_keys: entry.extra_keys(),
            salt: entry.salt(),
        };
        let keys = |group| lineage_keys(group, self.fingerprint, lineage, C::BLOCK_ROWS as u32);
        let Some(&key) = keys(ColdGroup::DFlash2State).last() else {
            return Written::Refused;
        };
        let mut needs: Vec<(ColdCacheKey, ColdGroup)> = keys(ColdGroup::Kv)
            .into_iter()
            .map(|key| (key, ColdGroup::Kv))
            .collect();
        let segments = self.codec.state_segment_count(state);
        if segments > 0 {
            let draft_chain = keys(ColdGroup::HybridDraft);
            let stride = self.codec.segment_stride();
            for k in 0..segments {
                let Some(segment) = draft_segment_key(
                    self.fingerprint,
                    &draft_chain,
                    entry.tokens(),
                    C::BLOCK_ROWS,
                    stride,
                    k,
                ) else {
                    return Written::Refused;
                };
                needs.push((segment, ColdGroup::HybridDraft));
            }
        }
        let label = label_of(entry);
        let Some(layout) = self.lane.layout(row) else {
            return Written::Refused;
        };
        let bytes = state_object_bytes(&layout, &label);
        let copy = |landed| DiskCopy {
            key,
            bytes,
            landed,
            window_begin: row as u32,
            chain_owed: true,
        };
        let owed = Owed {
            id,
            key,
            needs,
            landed: 0,
            bytes,
            stuck: None,
        };
        if self.manager.contains_in(&key, ColdGroup::DFlash2State) {
            store.set_disk(id, Some(copy(true)));
            let on_tier_bytes = if C::COUNT_ON_TIER_BYTES { bytes } else { 0 };
            self.owed.push(Owed {
                bytes: on_tier_bytes,
                ..owed
            });
            self.work_queued_since_plan = true;
            return Written::OnTier;
        }
        let Some(mut payload) = self.lane.staging.take() else {
            return Written::Busy;
        };
        if !matches!(self.codec.encode_state_into(state, &mut payload), Ok(true)) {
            self.lane.staging = Some(payload);
            return Written::Refused;
        }
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.encoded += 1;
        }
        let chain: Vec<ColdCacheKey> = owed.needs.iter().map(|(key, _)| *key).collect();
        self.manager.touch(&chain);
        let object = ColdStateObject {
            key,
            fingerprint: self.fingerprint,
            layout,
            label,
            payload,
        };
        match self
            .manager
            .enqueue_state(object, room, self.lane.landed_tx.clone())
        {
            Ok(()) => {
                self.lane.pending = Some((id, key));
                store.set_disk(id, Some(copy(false)));
                self.owed.push(owed);
                self.work_queued_since_plan = true;
                {
                    let mut slot = self.parker.lock();
                    slot.measure = true;
                    slot.submitted_gen = slot.submitted_gen.wrapping_add(1);
                    self.parker.wake.notify_all();
                }
                Written::Started
            }
            Err(EnqueueRefused::Busy(object)) => {
                self.lane.staging = Some(object.payload);
                Written::Busy
            }
            Err(EnqueueRefused::Gone(object)) => {
                self.lane.staging = Some(object.payload);
                Written::Refused
            }
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn owed_items_for_test(&self) -> usize {
        self.owed_items()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn flushing_points_for_test(&self) -> u32 {
        self.parker.lock().flushing_points
    }

    fn owed_items(&self) -> usize {
        self.cursors
            .values()
            .filter(|cursor| !cursor.broken)
            .map(|cursor| {
                let target = (cursor.registered / C::BLOCK_ROWS).min(cursor.cold.len());
                target.saturating_sub(cursor.blocks) + cursor.remaining_segments()
            })
            .sum()
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn flush_points(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
        deadline: Instant,
    ) -> bool {
        self.flush_points_inner(store, source, deadline)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn flush_points(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
        deadline: Instant,
    ) -> bool {
        self.flush_points_inner(store, source, deadline)
    }

    fn flush_points_inner(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
        deadline: Instant,
    ) -> bool {
        let mut complete = true;
        if self.persistent {
            let _flush_guard = self.parker.begin_flush();
            let queue_bytes = self.queue_bytes();
            let refused = self.telemetry.refused.load(Ordering::Relaxed);
            loop {
                self.take_landings(store);
                self.judge_owed(store, Instant::now());
                let (room, before) = match C::FLUSH_POLICY {
                    FlushPolicy::DrainCursorsStrict => (
                        self.parker.lock().item_bytes < queue_bytes,
                        self.owed_items(),
                    ),
                    FlushPolicy::PointsOnly => (false, 0),
                };
                self.top_up_all(source, true);
                let after = match C::FLUSH_POLICY {
                    FlushPolicy::DrainCursorsStrict => self.owed_items(),
                    FlushPolicy::PointsOnly => 0,
                };
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                if self.lane.staging.is_none() {
                    if let Ok(landing) = self
                        .lane
                        .landed_rx
                        .recv_timeout(left.min(Duration::from_millis(50)))
                    {
                        self.settle_landing(store, landing);
                    }
                    continue;
                }
                let Some(point) = self.points.back().copied() else {
                    match C::FLUSH_POLICY {
                        FlushPolicy::PointsOnly => break,
                        FlushPolicy::DrainCursorsStrict => {
                            if after == 0 || (room && after >= before) {
                                break;
                            }
                            std::thread::sleep(left.min(Duration::from_millis(10)));
                            continue;
                        }
                    }
                };
                if !self.wanted(store, point) {
                    self.points.pop_back();
                    continue;
                }
                match self.write(store, point.id) {
                    Written::Started | Written::OnTier => {
                        self.points.pop_back();
                    }
                    Written::Refused => {
                        DiskTelemetry::bump(&self.telemetry.refused);
                        self.points.pop_back();
                    }
                    Written::Busy => {
                        std::thread::sleep(left.min(Duration::from_millis(10)));
                    }
                }
            }
            let handed = self.parker.flush(deadline);
            let drained = self
                .manager
                .drain(deadline.saturating_duration_since(Instant::now()));
            self.take_landings(store);
            self.judge_owed(store, Instant::now());
            self.sync_waiting();
            complete = match C::FLUSH_POLICY {
                FlushPolicy::PointsOnly => {
                    self.points.is_empty() && self.lane.pending.is_none() && handed && drained
                }
                FlushPolicy::DrainCursorsStrict => {
                    self.points.is_empty()
                        && self.lane.pending.is_none()
                        && handed
                        && drained
                        && self.owed.is_empty()
                        && self.owed_items() == 0
                        && self.telemetry.refused.load(Ordering::Relaxed) == refused
                }
            };
        }
        let mut slot = self.parker.lock();
        slot.points_flushed = Some(complete);
        self.parker.done.notify_all();
        complete
    }

    pub(crate) fn dispose(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        source: &mut dyn Blocks,
    ) {
        let by = Instant::now() + self.parker.lock().slot_wait();
        self.flush_points(store, source, by);
        self.closing_by = Some(by);
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn chain_ssd_intact(
        &self,
        state_key: ColdCacheKey,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        row: usize,
        draft_window: Option<usize>,
    ) -> bool {
        self.chain_ssd_intact_inner(state_key, tokens, keys, salt, row, draft_window)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn chain_ssd_intact(
        &self,
        state_key: ColdCacheKey,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        row: usize,
        draft_window: Option<usize>,
    ) -> bool {
        self.chain_ssd_intact_inner(state_key, tokens, keys, salt, row, draft_window)
    }

    fn record_negative_intact_witness(
        &self,
        cache_key: (ColdCacheKey, usize, Option<usize>),
        witness: (ColdGroup, ColdCacheKey),
    ) {
        self.intact_cache.borrow_mut().1.remove(&cache_key);
        let mut neg = self.negative_intact_cache.borrow_mut();
        if neg.len() >= MAX_NEGATIVE_INTACT_CACHE && !neg.contains_key(&cache_key) {
            neg.clear();
        }
        neg.insert(cache_key, witness);
    }

    /// Pure in-memory check (zero disk I/O) that `state_key` (in
    /// `ColdGroup::DFlash2State`), every KV block of `tokens[..row]` (in
    /// `ColdGroup::Kv`), and any required `HybridDraft` segments for
    /// `draft_window` remain indexed in `self.manager`.
    ///
    /// Positive results are memoized per `(state_key, row, draft_window)` at
    /// the `ColdCacheManager::removal_epoch` observed under the single index
    /// lock acquisition; negative results memoize the exact first missing
    /// `(ColdGroup, ColdCacheKey)` witness so repeated checks of degraded
    /// chains stay O(1) (one `contains_in` lookup, zero SHA-256 hashes) across
    /// arbitrary epoch changes and automatically re-verify if the witness is
    /// later re-persisted.
    fn chain_ssd_intact_inner(
        &self,
        state_key: ColdCacheKey,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        row: usize,
        draft_window: Option<usize>,
    ) -> bool {
        let n = row / C::BLOCK_ROWS;
        if n == 0 || !row.is_multiple_of(C::BLOCK_ROWS) || tokens.len() < row {
            return false;
        }
        let cache_key = (state_key, row, draft_window);
        // Negative witness fast path: one O(1) index lookup, zero SHA-256
        // hashes, valid across arbitrary `removal_epoch` and insert changes.
        let cached_witness = self.negative_intact_cache.borrow().get(&cache_key).copied();
        if let Some((witness_group, witness_key)) = cached_witness {
            if !self.manager.contains_in(&witness_key, witness_group) {
                #[cfg(any(test, feature = "test-hooks"))]
                self.intact_cache_hits
                    .set(self.intact_cache_hits.get().saturating_add(1));
                return false;
            }
            self.negative_intact_cache.borrow_mut().remove(&cache_key);
        }
        let Some(current_epoch) = self.manager.removal_epoch() else {
            return false;
        };
        {
            let cache = self.intact_cache.borrow();
            if cache.0 == current_epoch && cache.1.contains(&cache_key) {
                #[cfg(any(test, feature = "test-hooks"))]
                self.intact_cache_hits
                    .set(self.intact_cache_hits.get().saturating_add(1));
                return true;
            }
        }
        #[cfg(any(test, feature = "test-hooks"))]
        self.intact_cache_misses
            .set(self.intact_cache_misses.get().saturating_add(1));
        if !self
            .manager
            .contains_in(&state_key, ColdGroup::DFlash2State)
        {
            self.record_negative_intact_witness(cache_key, (ColdGroup::DFlash2State, state_key));
            return false;
        }
        let line = Lineage {
            tokens: &tokens[..row],
            extra_keys: keys,
            salt,
        };
        let kv_keys = lineage_keys(ColdGroup::Kv, self.fingerprint, line, C::BLOCK_ROWS as u32);
        if kv_keys.len() != n {
            return false;
        }
        let draft_keys = match draft_window {
            Some(stride) if stride > 0 => {
                let count = self.codec.expected_segment_count(row, stride);
                if count == 0 {
                    Vec::new()
                } else {
                    let draft_chain = lineage_keys(
                        ColdGroup::HybridDraft,
                        self.fingerprint,
                        line,
                        C::BLOCK_ROWS as u32,
                    );
                    let Some(keys) = (0..count)
                        .map(|k| {
                            draft_segment_key(
                                self.fingerprint,
                                &draft_chain,
                                tokens,
                                C::BLOCK_ROWS,
                                stride,
                                k,
                            )
                        })
                        .collect::<Option<Vec<_>>>()
                    else {
                        return false;
                    };
                    keys
                }
            }
            _ => Vec::new(),
        };
        let Some((first_missing, epoch)) = self.manager.contains_all_groups_witness(&[
            (ColdGroup::DFlash2State, std::slice::from_ref(&state_key)),
            (ColdGroup::Kv, kv_keys.as_slice()),
            (ColdGroup::HybridDraft, draft_keys.as_slice()),
        ]) else {
            return false;
        };
        match first_missing {
            None => {
                self.negative_intact_cache.borrow_mut().remove(&cache_key);
                let mut cache = self.intact_cache.borrow_mut();
                if epoch != cache.0 {
                    cache.1.clear();
                    cache.0 = epoch;
                }
                cache.1.insert(cache_key);
                true
            }
            Some(witness) => {
                self.record_negative_intact_witness(cache_key, witness);
                false
            }
        }
    }

    pub(crate) fn chain_whole(
        &self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        salt: u64,
        row: usize,
        pad_keys: bool,
        cached: &dyn Fn(u64) -> bool,
        draft_window: Option<usize>,
    ) -> Option<Vec<ColdCacheKey>> {
        let n = row / C::BLOCK_ROWS;
        if n == 0 || !row.is_multiple_of(C::BLOCK_ROWS) || tokens.len() < row {
            return None;
        }
        let padded: Vec<Vec<u64>>;
        let block_keys: &[Vec<u64>] = if keys.len() >= n {
            &keys[..n]
        } else if pad_keys {
            padded = (0..n)
                .map(|i| keys.get(i).cloned().unwrap_or_default())
                .collect();
            &padded
        } else {
            return None;
        };
        let line = Lineage {
            tokens: &tokens[..row],
            extra_keys: block_keys,
            salt,
        };
        let cold = lineage_keys(ColdGroup::Kv, self.fingerprint, line, C::BLOCK_ROWS as u32);
        let hot = mlx_paged_attn::chain_hashes_per_block(
            &tokens[..row],
            C::BLOCK_ROWS as u32,
            block_keys,
            salt,
        );
        let hit = hot.iter().take_while(|&&h| cached(h)).count();
        let cold_suffix = &cold[hit.min(n)..];
        let kv_whole = hot.len() == n
            && cold.len() == n
            && (cold_suffix.is_empty()
                || self
                    .manager
                    .contains_all_groups(&[(ColdGroup::Kv, cold_suffix)])
                    .is_some_and(|(ok, _)| ok));
        if !kv_whole {
            return None;
        }
        match draft_window {
            Some(stride) if stride > 0 => {
                let count = self.codec.expected_segment_count(row, stride);
                if count == 0 {
                    return Some(Vec::new());
                }
                let draft_chain = lineage_keys(
                    ColdGroup::HybridDraft,
                    self.fingerprint,
                    line,
                    C::BLOCK_ROWS as u32,
                );
                (0..count)
                    .map(|k| {
                        draft_segment_key(
                            self.fingerprint,
                            &draft_chain,
                            tokens,
                            C::BLOCK_ROWS,
                            stride,
                            k,
                        )
                    })
                    .collect::<Option<Vec<_>>>()
                    .filter(|keys| {
                        self.manager
                            .contains_all_groups(&[(ColdGroup::HybridDraft, keys.as_slice())])
                            .is_some_and(|(ok, _)| ok)
                    })
            }
            _ => Some(Vec::new()),
        }
    }

    pub(crate) fn discard(&mut self, store: &mut HybridStateStore<C::StoreState>, id: EntryId) {
        if let Some(copy) = store.get(id).and_then(|entry| entry.disk()).copied() {
            self.remove_object(&copy.key);
        }
        store.remove(id);
        DiskTelemetry::bump(&self.telemetry.dropped_chain);
    }

    pub(crate) fn adopt(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        cached_bytes_at_row: impl Fn(usize) -> u64,
    ) -> u64 {
        if !self.persistent || store.entries().next().is_some() {
            return 0;
        }
        let tier = Arc::clone(&self.closer.tier);
        let (spans, geometry) = (self.lane.spans.clone(), self.lane.geometry.clone());
        let has_draft = self.codec.has_draft();
        let stride = self.codec.segment_stride();
        let fp = self.fingerprint;
        let manager = Arc::clone(&self.manager);
        let codec = &self.codec;
        let adopted = adopt_states(store, &tier, &spans, &geometry, |label| {
            let row = label.tokens.len();
            if has_draft {
                let lineage = Lineage {
                    tokens: &label.tokens,
                    extra_keys: &label.extra_keys,
                    salt: label.salt,
                };
                let draft_chain =
                    lineage_keys(ColdGroup::HybridDraft, fp, lineage, C::BLOCK_ROWS as u32);
                let count = codec.expected_segment_count(row, stride);
                for k in 0..count {
                    let key = draft_segment_key(
                        fp,
                        &draft_chain,
                        &label.tokens,
                        C::BLOCK_ROWS,
                        stride,
                        k,
                    )?;
                    if !manager.contains_in(&key, ColdGroup::HybridDraft) {
                        return None;
                    }
                }
            }
            Some((cached_bytes_at_row(row), u32::try_from(row).ok()?))
        });
        self.telemetry.adopted.fetch_add(adopted, Ordering::Relaxed);
        if adopted > 0 {
            tracing::info!(
                "{}: took back {adopted} stored states from the SSD cache",
                C::LOG_PREFIX
            );
        }
        adopted
    }

    /// Extra transient host staging bytes [`Self::read_state`] will need right
    /// now: `0` when the write lane's preallocated `staging` buffer is idle (or
    /// reclaimed via [`Self::take_landings`]), or `self.lane.bytes` while a
    /// background state write still holds `staging` in flight.
    pub(crate) fn read_staging_extra_bytes(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
    ) -> u64 {
        if self.lane.staging.is_none() {
            let _ = self.take_landings(store);
        }
        if self.lane.staging.is_some() {
            0
        } else {
            self.lane.bytes as u64
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_state(
        &mut self,
        store: &mut HybridStateStore<C::StoreState>,
        key: ColdCacheKey,
        row: usize,
        extra_keys: &[Vec<u64>],
        segment_keys: &[ColdCacheKey],
        bound: u64,
        overflow_staging_budget: u64,
    ) -> DiskRead<C::DecodedState> {
        // Reclaim the write lane's staging buffer immediately if a prior write
        // has already landed.
        if self.lane.staging.is_none() {
            let _ = self.take_landings(store);
        }
        let (mut staging, from_write_lane) = if let Some(buf) = self.lane.staging.take() {
            (buf, true)
        } else if overflow_staging_budget >= self.lane.bytes as u64 {
            // Caller explicitly preflighted transient overflow staging: allocate
            // fallibly without stalling behind the in-flight state writer.
            let Some(buf) = try_alloc_zeroed(self.lane.bytes) else {
                return DiskRead::Busy;
            };
            #[cfg(any(test, feature = "test-hooks"))]
            self.overflow_read_allocs
                .set(self.overflow_read_allocs.get() + 1);
            (buf, false)
        } else {
            // Caller did not authorize an overflow buffer: never allocate an
            // unbudgeted second buffer; wait up to slot_wait for the write
            // lane's staging buffer to land.
            let deadline = Instant::now() + self.parker.lock().slot_wait();
            while self.lane.staging.is_none() {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return DiskRead::Busy;
                }
                if let Ok(landing) = self
                    .lane
                    .landed_rx
                    .recv_timeout(left.min(Duration::from_millis(50)))
                {
                    self.settle_landing(store, landing);
                    self.sync_waiting();
                }
            }
            let Some(buf) = self.lane.staging.take() else {
                return DiskRead::Busy;
            };
            (buf, true)
        };
        let stride = self.codec.segment_stride();
        let seg_format = self.codec.segment_format();
        enum InnerRead<S> {
            State(S),
            Io,
            Failed { bad_segment: Option<ColdCacheKey> },
        }
        let read = (|| -> InnerRead<C::DecodedState> {
            let Some(layout) = self.lane.layout(row) else {
                return InnerRead::Failed { bad_segment: None };
            };
            if self
                .manager
                .load_state(key, self.fingerprint, &layout, extra_keys, &mut staging)
                .is_none()
            {
                return if self.manager.contains_in(&key, ColdGroup::DFlash2State) {
                    InnerRead::Io
                } else {
                    InnerRead::Failed { bad_segment: None }
                };
            }
            let mut segments = Vec::with_capacity(segment_keys.len());
            for (k, seg_key) in segment_keys.iter().enumerate() {
                let Some(object) = self.manager.load_object(
                    *seg_key,
                    self.fingerprint,
                    ColdGroup::HybridDraft,
                    bound,
                ) else {
                    return if self.manager.contains_in(seg_key, ColdGroup::HybridDraft) {
                        InnerRead::Io
                    } else {
                        InnerRead::Failed { bad_segment: None }
                    };
                };
                if !segment_sidecar_fits(
                    &object.layout,
                    ColdGroup::HybridDraft,
                    (k + 1) * stride,
                    seg_format,
                    k + 1,
                    stride,
                ) {
                    return InnerRead::Failed {
                        bad_segment: Some(*seg_key),
                    };
                }
                let Some(raw) = object.tensors.first() else {
                    return InnerRead::Failed {
                        bad_segment: Some(*seg_key),
                    };
                };
                let segment = match self.codec.try_decode_segment(raw) {
                    DecodeOutcome::Ok(segment) => segment,
                    DecodeOutcome::Corrupt => {
                        return InnerRead::Failed {
                            bad_segment: Some(*seg_key),
                        };
                    }
                    DecodeOutcome::Materialize(err) => {
                        tracing::warn!(
                            "{}: transient MLX error decoding segment (preserving SSD entry): {}",
                            C::LOG_PREFIX,
                            err.reason
                        );
                        return InnerRead::Io;
                    }
                };
                segments.push(segment);
            }
            match self.codec.try_decode_state(&staging, row, segments) {
                DecodeOutcome::Ok(state) => InnerRead::State(state),
                DecodeOutcome::Corrupt => InnerRead::Failed { bad_segment: None },
                DecodeOutcome::Materialize(err) => {
                    tracing::warn!(
                        "{}: transient MLX error decoding state (preserving SSD entry): {}",
                        C::LOG_PREFIX,
                        err.reason
                    );
                    InnerRead::Io
                }
            }
        })();
        if from_write_lane {
            self.lane.staging = Some(staging);
        } else {
            drop(staging);
        }
        match read {
            InnerRead::State(state) => DiskRead::State(state),
            InnerRead::Io => DiskRead::Io,
            InnerRead::Failed { bad_segment } => {
                if let Some(seg_key) = bad_segment {
                    self.remove_object(&seg_key);
                }
                self.remove_object(&key);
                DiskTelemetry::bump(&self.telemetry.dropped_chain);
                DiskRead::Failed
            }
        }
    }

    pub(crate) fn restored(&self) {
        DiskTelemetry::bump(&self.telemetry.disk_restored);
    }
}

impl<C: PrefixCodec> Drop for PrefixDisk<C> {
    fn drop(&mut self) {
        let wait = self.parker.lock().slot_wait();
        self.closer
            .finish(self.closing_by.unwrap_or_else(|| Instant::now() + wait));
        {
            let mut slot = self.parker.lock();
            slot.stop = true;
            self.parker.wake.notify_all();
            self.parker.done.notify_all();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        // Release any unconsumed `PinnedPoolBlock` handles before returning so
        // no `PhysicalBlock` refcount outlives `PrefixDisk` even if an
        // external `Arc<Closer>` still holds `self.parker`.
        let mut slot = self.parker.lock();
        slot.items.clear();
        slot.item_bytes = 0;
        slot.pinned_blocks = 0;
        slot.offering_block = None;
        slot.offered_blocks.clear();
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use mlx_paged_attn::{
        ColdCacheBlock, ColdCacheFingerprint, ColdCacheKey, ColdCacheLayout, ColdCacheManager,
        ColdGroup, ColdLayerBlock, ColdObject,
    };
    use napi::Result;

    use super::{
        Blocks, DiskRead, DiskTelemetry, FlushPolicy, Landed, PagedKVCacheAdapter, PoolBlocks,
        PrefixCodec, PrefixDisk, PrefixReclaimOutcome, QUEUE_BYTES, TOP_UP_PROBE_BATCH,
        try_alloc_zeroed,
    };
    use crate::disk_tier::store::{HybridStateStore, Lineage, StateBytes, StateClass};
    use crate::disk_tier::{CacheDisk, DiskTierOptions, PersistentIdentity, open_disk_tier};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mlx-prefix-disk-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct DummyState(u64);

    impl StateBytes for DummyState {
        fn state_bytes(&self) -> u64 {
            self.0
        }
    }

    struct DummyCodec;

    impl PrefixCodec for DummyCodec {
        type StoreState = DummyState;
        type DecodedState = Vec<u8>;
        type Segment = Vec<u8>;

        const BLOCK_ROWS: usize = 4;
        const THREAD_NAME: &'static str = "unit-prefix-parker";
        const LOG_PREFIX: &'static str = "unit_prefix_disk";
        const EXTEND_CURSOR: bool = true;
        const FLUSH_POLICY: FlushPolicy = FlushPolicy::DrainCursorsStrict;
        const COUNT_ON_TIER_BYTES: bool = false;

        fn spans(&self) -> Vec<u64> {
            vec![16]
        }

        fn geometry(&self) -> String {
            "unit-dummy-16".to_string()
        }

        fn has_draft(&self) -> bool {
            false
        }

        fn segment_stride(&self) -> usize {
            4
        }

        fn segment_format(&self) -> u32 {
            1
        }

        fn state_matches_lane(&self, _: &DummyState, _: usize) -> bool {
            true
        }

        fn state_segment_count(&self, _: &DummyState) -> usize {
            0
        }

        fn expected_segment_count(&self, _: usize, _: usize) -> usize {
            0
        }

        fn encode_state_into(&self, _: &DummyState, into: &mut [u8]) -> Result<bool> {
            into.fill(0x5A);
            Ok(true)
        }

        fn decode_state(&self, bytes: &[u8], _: usize, _: Vec<Vec<u8>>) -> Option<Vec<u8>> {
            (bytes.len() == 16 && bytes.iter().all(|&b| b == 0x5A)).then(|| bytes.to_vec())
        }

        fn encode_segment(&self, _: usize, _: &Vec<u8>) -> Result<Option<Vec<u8>>> {
            Ok(None)
        }

        fn decode_segment(&self, _: &[u8]) -> Option<Vec<u8>> {
            None
        }
    }

    struct FixedBlocks {
        bytes_per_block: usize,
    }

    impl Blocks for FixedBlocks {
        fn begin(&mut self, _: &[u32]) -> bool {
            true
        }

        fn block(&mut self, i: usize, _: u64) -> Option<Vec<ColdLayerBlock>> {
            Some(vec![ColdLayerBlock {
                keys: vec![(i as u8).wrapping_add(1); self.bytes_per_block],
                values: Vec::new(),
            }])
        }

        fn layout(&self, layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
            let first = layers.first()?;
            Some(ColdCacheLayout {
                block_size: DummyCodec::BLOCK_ROWS as u32,
                num_layers: layers.len() as u32,
                num_kv_heads: 1,
                head_size: 4,
                cache_dtype: "Float16".to_string(),
                key_bytes_per_layer: first.keys.len(),
                value_bytes_per_layer: first.values.len(),
            })
        }
    }

    struct SharedPinCappedBlocks {
        max_pinned: usize,
        begin_calls: usize,
    }

    impl Blocks for SharedPinCappedBlocks {
        fn begin(&mut self, _: &[u32]) -> bool {
            self.begin_calls += 1;
            true
        }

        fn block(&mut self, _: usize, _: u64) -> Option<Vec<ColdLayerBlock>> {
            panic!("shared pin capped test must not fall back to synchronous block copy");
        }

        fn supports_shared_pin(&self) -> bool {
            true
        }

        fn max_pinned_blocks(&self) -> usize {
            self.max_pinned
        }
    }

    fn open_unit_disk_with_persistence(
        dir: &std::path::Path,
        ns: &str,
        persistent: bool,
    ) -> PrefixDisk<DummyCodec> {
        let temp_root = dir.join("tmp");
        std::fs::create_dir_all(&temp_root).unwrap();
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent,
            cache_dir: Some(dir.join("cache")),
            temp_root: Some(temp_root),
        };
        let fp = ColdCacheFingerprint::from_components([ns.as_bytes()]);
        let tier = open_disk_tier(
            &opts,
            || {
                Some(PersistentIdentity {
                    namespace: ns.to_string(),
                    state: fp,
                    kv: fp,
                })
            },
            16,
        )
        .unwrap();
        let telemetry = Arc::new(DiskTelemetry::default());
        let mut disk = PrefixDisk::open_inner(tier, telemetry, DummyCodec).unwrap();
        disk.minimum = DummyCodec::BLOCK_ROWS;
        disk.delay = Duration::ZERO;
        disk
    }

    fn open_unit_disk(dir: &std::path::Path, ns: &str) -> PrefixDisk<DummyCodec> {
        open_unit_disk_with_persistence(dir, ns, true)
    }

    #[test]
    fn try_alloc_zeroed_handles_impossible_and_small_sizes() {
        assert!(try_alloc_zeroed(usize::MAX).is_none());
        assert_eq!(try_alloc_zeroed(16), Some(vec![0u8; 16]));
    }

    #[test]
    fn wake_at_wakes_an_idle_model_thread_with_no_disk_work() {
        let dir = temp_dir("wake-at");
        let disk = open_unit_disk(&dir, "0123456789abcdef0123456789abcdef");
        assert!(disk.quiescent());
        let (tx, rx) = std::sync::mpsc::channel();
        disk.closer().upgrade().unwrap().set_wake(Arc::new(move || {
            let _ = tx.send(());
        }));
        disk.set_wake_at(Some(Instant::now() + Duration::from_millis(40)));
        rx.recv_timeout(Duration::from_secs(2))
            .expect("the parker must wake the idle model thread at wake_at");
        disk.set_wake_at(None);
    }

    #[test]
    fn set_wake_at_does_not_bump_plan_epoch() {
        let dir = temp_dir("wake-at-epoch");
        let disk = open_unit_disk(&dir, "0123456789abcdef0123456789abcdef");
        let (tx, rx) = std::sync::mpsc::channel();
        disk.closer().upgrade().unwrap().set_wake(Arc::new(move || {
            let _ = tx.send(());
        }));
        let epoch_before = disk.plan_epoch();

        disk.set_wake_at(Some(Instant::now() + Duration::from_millis(40)));
        assert_eq!(
            disk.plan_epoch(),
            epoch_before,
            "arming an idle wake_at must not bump plan.epoch"
        );
        rx.recv_timeout(Duration::from_secs(2))
            .expect("the parker must still wake at wake_at without a plan.epoch bump");

        disk.set_wake_at(None);
        assert_eq!(
            disk.plan_epoch(),
            epoch_before,
            "clearing wake_at must not bump plan.epoch"
        );
    }

    #[test]
    fn temporary_tier_with_parked_point_and_no_pressure_is_quiescent() {
        let dir = temp_dir("temp-quiescent");
        let mut disk =
            open_unit_disk_with_persistence(&dir, "0123456789abcdef0123456789abcdef", false);
        assert!(!disk.persistent);
        assert!(!disk.copying());
        assert!(disk.quiescent());

        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);
        let tokens = [1u32, 2, 3, 4];
        let id = store
            .insert(
                Lineage {
                    tokens: &tokens,
                    extra_keys: &[],
                    salt: 0,
                },
                DummyState(16),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;

        // Register a cursor with uncopied blocks and park a state point while
        // the temporary tier has no memory pressure (`!copying()`).
        disk.start_inner(1, &tokens, &[Vec::new()], &[1], 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 1, tokens.len(), None, Some(id), false);
        let mut blocks = FixedBlocks {
            bytes_per_block: 32,
        };
        disk.step_now_inner(&mut store, &mut blocks);

        assert!(
            !disk.points.is_empty(),
            "point stays parked while !copying()"
        );
        assert!(disk.owes(1), "cursor stays uncopied while !copying()");
        assert!(
            disk.quiescent(),
            "temporary tier without memory pressure must report quiescent despite parked work"
        );

        // Once memory pressure opens a demand window (`copying() == true`),
        // the parked point and owing cursor become active work.
        disk.drops(1);
        assert!(disk.copying());
        assert!(
            !disk.quiescent(),
            "temporary tier under memory pressure must not report quiescent with parked work"
        );
    }

    #[test]
    fn read_state_requires_explicit_overflow_budget_when_write_lane_busy() {
        let dir = temp_dir("overflow-budget");
        let mut disk = open_unit_disk(&dir, "0123456789abcdef0123456789abcdef");
        // Keep the wait-and-Busy check fast while exercising the real wait path.
        disk.parker.lock().slot_wait = Some(Duration::from_millis(25));

        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);
        let tokens = [1u32, 2, 3, 4];
        let id = store
            .insert(
                Lineage {
                    tokens: &tokens,
                    extra_keys: &[],
                    salt: 0,
                },
                DummyState(16),
                StateClass::Ordinary,
            )
            .unwrap()
            .id;

        // Write one valid state to SSD and settle it so `key` is readable.
        disk.published_with_head_inner(&store, 1, tokens.len(), None, Some(id), false);
        let mut no_blocks = FixedBlocks {
            bytes_per_block: 32,
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline
            && store
                .get(id)
                .and_then(|e| e.disk())
                .is_none_or(|d| !d.landed)
        {
            disk.step_now_inner(&mut store, &mut no_blocks);
            std::thread::sleep(Duration::from_millis(5));
        }
        let key = store.get(id).unwrap().disk().unwrap().key;
        assert!(disk.lane.staging.is_some());

        // Hold `lane.staging` externally to simulate an in-flight state write.
        let held_staging = disk.lane.staging.take().unwrap();
        let lane_bytes = disk.lane.bytes as u64;
        assert_eq!(lane_bytes, 16);

        // 1. Caller passes budget == 0 (e.g. `hy_v4_flash`): must NOT allocate
        //    an overflow buffer, waits slot_wait, and returns `DiskRead::Busy`.
        let res = disk.read_state(&mut store, key, tokens.len(), &[], &[], 1 << 20, 0);
        assert!(matches!(res, DiskRead::Busy));
        assert_eq!(
            disk.overflow_read_allocs.get(),
            0,
            "budget == 0 must never allocate an unbudgeted overflow buffer"
        );
        assert!(disk.lane.staging.is_none());

        // 2. Partial budget (< lane.bytes) must also refuse overflow allocation.
        let res = disk.read_state(
            &mut store,
            key,
            tokens.len(),
            &[],
            &[],
            1 << 20,
            lane_bytes - 1,
        );
        assert!(matches!(res, DiskRead::Busy));
        assert_eq!(
            disk.overflow_read_allocs.get(),
            0,
            "budget < lane.bytes must never allocate an unbudgeted overflow buffer"
        );

        // 3. Caller explicitly passes `overflow_staging_budget >= lane.bytes`:
        //    restores immediately via transient overflow buffer without stalling
        //    and drops the overflow buffer leaving `lane.staging == None`.
        let started = Instant::now();
        let res = disk.read_state(&mut store, key, tokens.len(), &[], &[], 1 << 20, lane_bytes);
        let elapsed = started.elapsed();
        match res {
            DiskRead::State(bytes) => assert_eq!(bytes, vec![0x5A; 16]),
            other => panic!(
                "budgeted read_state must succeed via transient buffer, got {:?}",
                std::mem::discriminant(&other)
            ),
        }
        assert_eq!(disk.overflow_read_allocs.get(), 1);
        assert!(
            elapsed < Duration::from_secs(1),
            "budgeted overflow read_state must not stall behind writer ({elapsed:?})"
        );
        assert!(
            disk.lane.staging.is_none(),
            "transient overflow buffer must be dropped, not stored into lane.staging"
        );

        // 4. With budget == 0, if the write lands while waiting on `landed_rx`,
        //    `read_state` reclaims `lane.staging` with zero overflow allocation
        //    and restores `lane.staging` on exit.
        disk.parker.lock().slot_wait = Some(Duration::from_secs(2));
        let tx = disk.lane.landed_tx.clone();
        let sender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            let _ = tx.send(Landed::State {
                key,
                ok: true,
                payload: held_staging,
            });
        });
        let res = disk.read_state(&mut store, key, tokens.len(), &[], &[], 1 << 20, 0);
        sender.join().unwrap();
        match res {
            DiskRead::State(bytes) => assert_eq!(bytes, vec![0x5A; 16]),
            other => panic!(
                "read_state with budget == 0 must succeed once write lands, got {:?}",
                std::mem::discriminant(&other)
            ),
        }
        assert_eq!(
            disk.overflow_read_allocs.get(),
            1,
            "reclaiming landed write-lane buffer must not allocate an overflow buffer"
        );
        assert!(
            disk.lane.staging.is_some(),
            "write-lane staging buffer must be restored after read_state"
        );

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn top_up_inner_bounds_probing_under_pin_and_queue_backpressure() {
        let dir = temp_dir("top-up-backpressure");
        let mut disk = open_unit_disk(&dir, "fedcba9876543210fedcba9876543210");
        // Pause parker draining so queue/pin state stays deterministic.
        disk.parker.lock().hold = true;

        let total_blocks = TOP_UP_PROBE_BATCH * 4; // 1024 blocks >> 256 batch
        let tokens: Vec<u32> = (0..(total_blocks * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); total_blocks];
        let hot: Vec<u64> = (1..=total_blocks as u64).collect();
        let store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);

        disk.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 1, tokens.len(), None, None, false);

        // --- Part 1: Shared-pin backpressure (`pinned >= max_pinned`, `!force`) ---
        // Simulate pinned slots full: repeated retries while head key is missing
        // must probe only 1 key per call (O(1)), not the remaining 1024-key suffix.
        disk.parker.lock().pinned_blocks = 2;
        let mut pin_source = SharedPinCappedBlocks {
            max_pinned: 2,
            begin_calls: 0,
        };
        for retry in 1..=10 {
            disk.top_up_inner(1, &mut pin_source, false, false, None);
            assert_eq!(
                disk.cursors.get(&1).unwrap().blocks,
                0,
                "cursor must stay at first un-queued missing key"
            );
            assert_eq!(
                disk.top_up_probe_keys.get(),
                retry,
                "each pin-capped retry on a missing head must probe exactly 1 key"
            );
            assert_eq!(disk.top_up_probe_batches.get(), retry);
        }
        assert_eq!(
            pin_source.begin_calls, 0,
            "pin-capped retries must not call source.begin()"
        );

        // Land the first 300 blocks (> TOP_UP_PROBE_BATCH) onto SSD while still
        // pin-capped: one top_up call should probe 1 key (present) then expand
        // to TOP_UP_PROBE_BATCH chunks, stopping at block 300 without scanning
        // the rest of the 1024-block chain.
        let landed_count = TOP_UP_PROBE_BATCH + 44; // 300
        let layout = ColdCacheLayout {
            block_size: DummyCodec::BLOCK_ROWS as u32,
            num_layers: 1,
            num_kv_heads: 1,
            head_size: 4,
            cache_dtype: "Float16".to_string(),
            key_bytes_per_layer: 16,
            value_bytes_per_layer: 0,
        };
        let keys_to_land: Vec<_> = disk.cursors.get(&1).unwrap().cold[..landed_count].to_vec();
        for (i, key) in keys_to_land.into_iter().enumerate() {
            let block = ColdObject::Block(ColdCacheBlock {
                key,
                fingerprint: disk.fingerprint,
                tokens: tokens[i * DummyCodec::BLOCK_ROWS..(i + 1) * DummyCodec::BLOCK_ROWS]
                    .to_vec(),
                layout: layout.clone(),
                layers: vec![ColdLayerBlock {
                    keys: vec![1u8; 16],
                    values: Vec::new(),
                }],
            });
            assert!(
                disk.manager
                    .offer(block, Instant::now() + Duration::from_secs(5))
                    .unwrap()
                    .is_none()
            );
        }
        assert!(disk.manager.drain(Duration::from_secs(5)));

        disk.top_up_probe_keys.set(0);
        disk.top_up_probe_batches.set(0);
        disk.top_up_inner(1, &mut pin_source, false, false, None);
        assert_eq!(
            disk.cursors.get(&1).unwrap().blocks,
            landed_count,
            "cursor must advance across newly-landed blocks and stop at the first missing key"
        );
        // 1 (head probe) + 256 (batch 1: all present) + 256 (batch 2: hits missing at 300)
        assert_eq!(
            disk.top_up_probe_keys.get(),
            1 + TOP_UP_PROBE_BATCH * 2,
            "must probe in bounded TOP_UP_PROBE_BATCH chunks rather than scanning all {total_blocks} keys"
        );
        assert_eq!(disk.top_up_probe_batches.get(), 3);

        // Subsequent retries while still pin-capped drop right back to 1 key/call.
        disk.top_up_probe_keys.set(0);
        for retry in 1..=5 {
            disk.top_up_inner(1, &mut pin_source, false, false, None);
            assert_eq!(disk.cursors.get(&1).unwrap().blocks, landed_count);
            assert_eq!(disk.top_up_probe_keys.get(), retry);
        }

        // --- Part 2: Tight `queue_bytes` backpressure (`use_shared_pin == false`) ---
        disk.parker.lock().pinned_blocks = 0;
        disk.queue_bytes = 64; // fits 2 blocks of 32 bytes each
        let mut fixed = FixedBlocks {
            bytes_per_block: 32,
        };
        disk.top_up_probe_keys.set(0);
        disk.top_up_probe_batches.set(0);
        disk.top_up_inner(1, &mut fixed, false, false, None);
        assert_eq!(
            disk.cursors.get(&1).unwrap().blocks,
            landed_count + 2,
            "tight queue_bytes must enqueue 2 blocks and stop at the first un-queued key"
        );
        assert_eq!(
            disk.top_up_probe_keys.get(),
            TOP_UP_PROBE_BATCH,
            "must probe at most one TOP_UP_PROBE_BATCH instead of the remaining 724-key suffix"
        );
        assert_eq!(disk.top_up_probe_batches.get(), 1);

        // Retrying while `item_bytes >= queue_bytes` must exit with 0 probes.
        disk.top_up_probe_keys.set(0);
        for _ in 0..5 {
            disk.top_up_inner(1, &mut fixed, false, false, None);
            assert_eq!(disk.cursors.get(&1).unwrap().blocks, landed_count + 2);
            assert_eq!(disk.top_up_probe_keys.get(), 0);
        }

        disk.parker.lock().hold = false;
        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn top_up_inner_reprobes_batch_remainder_after_concurrent_eviction() {
        struct EvictingBlocks {
            manager: Arc<ColdCacheManager>,
            evict_on_block: Option<(usize, ColdCacheKey)>,
            copied: Vec<usize>,
        }

        impl Blocks for EvictingBlocks {
            fn begin(&mut self, _: &[u32]) -> bool {
                true
            }

            fn block(&mut self, i: usize, _: u64) -> Option<Vec<ColdLayerBlock>> {
                if let Some((trigger, key)) = self.evict_on_block
                    && trigger == i
                {
                    assert!(
                        self.manager.remove(&key),
                        "expected pre-landed later key to be evicted during blocking copy"
                    );
                    self.evict_on_block = None;
                }
                self.copied.push(i);
                Some(vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(1); 16],
                    values: Vec::new(),
                }])
            }

            fn layout(&self, layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
                let first = layers.first()?;
                Some(ColdCacheLayout {
                    block_size: DummyCodec::BLOCK_ROWS as u32,
                    num_layers: layers.len() as u32,
                    num_kv_heads: 1,
                    head_size: 4,
                    cache_dtype: "Float16".to_string(),
                    key_bytes_per_layer: first.keys.len(),
                    value_bytes_per_layer: first.values.len(),
                })
            }
        }

        let dir = temp_dir("top-up-reprobe-eviction");
        let mut disk = open_unit_disk(&dir, "11223344556677889900aabbccddeeff");
        disk.parker.lock().hold = true;

        let total_blocks = 6;
        let tokens: Vec<u32> = (0..(total_blocks * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); total_blocks];
        let hot: Vec<u64> = (1..=total_blocks as u64).collect();
        let store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);

        disk.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 1, tokens.len(), None, None, false);

        // Pre-land blocks 2..6 onto SSD while leaving blocks 0 and 1 missing,
        // all within a single `TOP_UP_PROBE_BATCH` (6 < 256).
        let layout = ColdCacheLayout {
            block_size: DummyCodec::BLOCK_ROWS as u32,
            num_layers: 1,
            num_kv_heads: 1,
            head_size: 4,
            cache_dtype: "Float16".to_string(),
            key_bytes_per_layer: 16,
            value_bytes_per_layer: 0,
        };
        let keys = disk.cursors.get(&1).unwrap().cold.clone();
        for (i, &key) in keys.iter().enumerate().skip(2) {
            let block = ColdObject::Block(ColdCacheBlock {
                key,
                fingerprint: disk.fingerprint,
                tokens: tokens[i * DummyCodec::BLOCK_ROWS..(i + 1) * DummyCodec::BLOCK_ROWS]
                    .to_vec(),
                layout: layout.clone(),
                layers: vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(1); 16],
                    values: Vec::new(),
                }],
            });
            assert!(
                disk.manager
                    .offer(block, Instant::now() + Duration::from_secs(5))
                    .unwrap()
                    .is_none()
            );
        }
        assert!(disk.manager.drain(Duration::from_secs(5)));

        // Copying block 0 evicts block 4 (which was `true` in the initial batch
        // snapshot). `top_up_inner` must notice `removal_epoch` advanced, break
        // out of the stale batch, re-probe 1..6, and copy block 4 instead of
        // skipping past it.
        let mut source = EvictingBlocks {
            manager: Arc::clone(&disk.manager),
            evict_on_block: Some((0, keys[4])),
            copied: Vec::new(),
        };
        disk.top_up_probe_keys.set(0);
        disk.top_up_probe_batches.set(0);
        disk.top_up_inner(1, &mut source, false, false, None);

        assert_eq!(
            source.copied,
            vec![0, 1, 4],
            "top_up_inner must re-probe after concurrent eviction and copy evicted block 4"
        );
        assert_eq!(
            disk.cursors.get(&1).unwrap().blocks,
            total_blocks,
            "cursor must advance across all 6 blocks after re-probing"
        );
        assert_eq!(
            disk.top_up_probe_batches.get(),
            2,
            "must run 1 initial probe batch plus 1 re-probe batch after eviction"
        );

        // Release parker hold and drain to confirm all 6 blocks (including
        // re-copied block 4) land cleanly on SSD.
        {
            let mut slot = disk.parker.lock();
            slot.hold = false;
            disk.parker.wake.notify_all();
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && disk.parker.lock().item_bytes > 0 {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(disk.manager.drain(Duration::from_secs(5)));
        let (present, _) = disk.manager.contains_many_in(ColdGroup::Kv, &keys).unwrap();
        assert_eq!(
            present,
            vec![true; total_blocks],
            "all 6 blocks including concurrently-evicted block 4 must be present on SSD"
        );

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reclaim_entry_requeues_evicted_block_behind_live_cursor_and_handles_missing_hot_block() {
        use std::collections::HashSet;

        struct HotToggleBlocks {
            hot_set: HashSet<u64>,
            copied: Vec<usize>,
        }

        impl Blocks for HotToggleBlocks {
            fn begin(&mut self, _: &[u32]) -> bool {
                true
            }

            fn is_hot(&self, hot: u64) -> bool {
                self.hot_set.contains(&hot)
            }

            fn block(&mut self, i: usize, hot: u64) -> Option<Vec<ColdLayerBlock>> {
                if !self.hot_set.contains(&hot) {
                    return None;
                }
                self.copied.push(i);
                Some(vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(1); 16],
                    values: Vec::new(),
                }])
            }

            fn layout(&self, layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
                let first = layers.first()?;
                Some(ColdCacheLayout {
                    block_size: DummyCodec::BLOCK_ROWS as u32,
                    num_layers: layers.len() as u32,
                    num_kv_heads: 1,
                    head_size: 4,
                    cache_dtype: "Float16".to_string(),
                    key_bytes_per_layer: first.keys.len(),
                    value_bytes_per_layer: first.values.len(),
                })
            }
        }

        // --- Part 1: Block 0 evicted from SSD behind live cursor, still hot in PoolBlocks ---
        let dir = temp_dir("reclaim-requeue-evicted-block");
        let mut disk = open_unit_disk(&dir, "aabbccddeeff00112233445566778899");
        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);
        let tokens: Vec<u32> = (0..(3 * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); 3];
        let line = Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        };
        let hot = store.compute_chain(line);
        let id = store
            .insert(line, DummyState(4096), StateClass::Ordinary)
            .unwrap()
            .id;

        let mut source = HotToggleBlocks {
            hot_set: hot.iter().copied().collect(),
            copied: Vec::new(),
        };

        // Start a live (unclosed) cursor and flush state + all 3 KV blocks to SSD.
        disk.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 1, tokens.len(), None, Some(id), true);
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            disk.step_now_inner(&mut store, &mut source);
            if store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && !c.chain_owed)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && !c.chain_owed),
            "entry must start durably landed on SSD"
        );
        // Live cursor is advanced past block 0 (`cursor.blocks == 3`) and still open.
        assert_eq!(disk.cursors.get(&1).unwrap().blocks, 3);
        assert!(!disk.cursors.get(&1).unwrap().closed);

        let cold_keys = disk.cursors.get(&1).unwrap().cold.clone();
        assert!(
            disk.manager
                .contains_all_groups(&[(ColdGroup::Kv, cold_keys.as_slice())])
                .is_some_and(|(ok, _)| ok)
        );

        // Evict block 0 from SSD while keeping it hot in `source` AND keeping
        // the live cursor at `blocks == 3`.
        assert!(disk.manager.remove(&cold_keys[0]));
        assert!(!disk.manager.contains_in(&cold_keys[0], ColdGroup::Kv));
        source.copied.clear();

        // Hold the parker thread so we can inspect queued state before block 0 lands.
        disk.parker.lock().hold = true;

        // Byte-only reclaim (`need_pages == false`) MUST NOT drop RAM while block 0
        // is missing from SSD; it must requeue block 0 and return `Pending`.
        let out_bytes = disk.reclaim_entry_with_source(&mut store, &mut source, id, true, false);
        assert_eq!(
            out_bytes,
            PrefixReclaimOutcome::Pending,
            "byte-only reclaim must return Pending until evicted block 0 lands on SSD"
        );
        assert!(
            store.get(id).is_some_and(|e| e.ram().is_some()),
            "RAM copy must NOT be dropped before evicted block 0 lands on SSD"
        );
        assert_eq!(
            source.copied,
            vec![0],
            "reclaim must explicitly requeue missing block 0 behind the live cursor"
        );

        // Retrying page reclaim (`need_pages == true`) while block 0 is already
        // queued in the parker must return Pending and deduplicate block 0.
        let out_pages = disk.reclaim_entry_with_source(&mut store, &mut source, id, true, true);
        assert_eq!(out_pages, PrefixReclaimOutcome::Pending);
        assert_eq!(
            source.copied,
            vec![0],
            "already-pending block 0 must be deduplicated instead of copied twice"
        );

        // Release parker hold so block 0 lands on SSD.
        {
            let mut slot = disk.parker.lock();
            slot.hold = false;
            disk.parker.wake.notify_all();
        }
        let repair_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < repair_deadline {
            disk.step_now_inner(&mut store, &mut source);
            if store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && !c.chain_owed)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            disk.manager
                .contains_all_groups(&[(ColdGroup::Kv, cold_keys.as_slice())])
                .is_some_and(|(ok, _)| ok),
            "requeued block 0 must land back on SSD"
        );
        assert!(
            store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && !c.chain_owed),
            "entry must settle chain_owed = false once block 0 lands"
        );

        // Now reclaim drops RAM cleanly into a durable disk-only entry.
        let out_final = disk.reclaim_entry_with_source(&mut store, &mut source, id, true, false);
        assert_eq!(out_final, PrefixReclaimOutcome::RamDropped);
        assert!(store.get(id).is_some_and(|e| e.ram().is_none()));
        assert!(
            store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && !c.chain_owed)
        );

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);

        // --- Part 2: Block 0 evicted from BOTH SSD and hot pool behind live cursor ---
        for need_pages in [false, true] {
            let dir2 = temp_dir(&format!("reclaim-evicted-both-{need_pages}"));
            let mut disk2 = open_unit_disk(&dir2, "bbccddeeff00112233445566778899aa");
            let mut store2 = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);
            let id2 = store2
                .insert(line, DummyState(4096), StateClass::Ordinary)
                .unwrap()
                .id;
            let mut source2 = HotToggleBlocks {
                hot_set: hot.iter().copied().collect(),
                copied: Vec::new(),
            };
            disk2.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
            disk2.published_with_head_inner(&store2, 1, tokens.len(), None, Some(id2), true);
            let dl = Instant::now() + Duration::from_secs(5);
            while Instant::now() < dl {
                disk2.step_now_inner(&mut store2, &mut source2);
                if store2
                    .get(id2)
                    .and_then(|e| e.disk())
                    .is_some_and(|c| c.landed && !c.chain_owed)
                {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let state_key = store2.get(id2).unwrap().disk().unwrap().key;
            let cold2 = disk2.cursors.get(&1).unwrap().cold.clone();
            assert_eq!(disk2.cursors.get(&1).unwrap().blocks, 3);

            // Evict block 0 from BOTH SSD and hot pool.
            assert!(disk2.manager.remove(&cold2[0]));
            source2.hot_set.remove(&hot[0]);

            // Under `allow_wait == true`, reclaim must NOT wait forever (`Pending`)
            // and must NOT silently drop RAM into a broken disk-only entry (`RamDropped`);
            // it must immediately clean up and return `Erased`.
            let outcome =
                disk2.reclaim_entry_with_source(&mut store2, &mut source2, id2, true, need_pages);
            assert_eq!(
                outcome,
                PrefixReclaimOutcome::Erased,
                "missing block from both SSD and hot pool must return Erased (need_pages={need_pages})"
            );
            assert!(store2.get(id2).is_none());
            assert!(
                !disk2
                    .manager
                    .contains_in(&state_key, ColdGroup::DFlash2State),
                "broken SSD state blob must be removed on Erased"
            );

            drop(disk2);
            let _ = std::fs::remove_dir_all(&dir2);
        }
    }

    #[test]
    fn judge_owed_rechecks_full_chain_before_clearing_chain_owed() {
        let dir = temp_dir("judge-owed-full-chain");
        let mut disk = open_unit_disk(&dir, "ccddeeff00112233445566778899aabb");
        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);
        let tokens: Vec<u32> = (0..(3 * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); 3];
        let line = Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        };
        let hot = store.compute_chain(line);
        let id = store
            .insert(line, DummyState(4096), StateClass::Ordinary)
            .unwrap()
            .id;

        let layout = ColdCacheLayout {
            block_size: DummyCodec::BLOCK_ROWS as u32,
            num_layers: 1,
            num_kv_heads: 1,
            head_size: 4,
            cache_dtype: "Float16".to_string(),
            key_bytes_per_layer: 16,
            value_bytes_per_layer: 0,
        };
        let cold = crate::disk_tier::state_disk::lineage_keys(
            ColdGroup::Kv,
            disk.fingerprint,
            line,
            DummyCodec::BLOCK_ROWS as u32,
        );
        let fp = disk.fingerprint;
        let put_block = |manager: &Arc<ColdCacheManager>, i: usize| {
            let block = ColdObject::Block(ColdCacheBlock {
                key: cold[i],
                fingerprint: fp,
                tokens: tokens[i * DummyCodec::BLOCK_ROWS..(i + 1) * DummyCodec::BLOCK_ROWS]
                    .to_vec(),
                layout: layout.clone(),
                layers: vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(1); 16],
                    values: Vec::new(),
                }],
            });
            assert!(
                manager
                    .offer(block, Instant::now() + Duration::from_secs(5))
                    .unwrap()
                    .is_none()
            );
            assert!(manager.drain(Duration::from_secs(5)));
        };

        // Pre-land block 0 only, then publish & land the state blob while
        // holding off blocks 1..3.
        put_block(&disk.manager, 0);
        disk.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 1, tokens.len(), None, Some(id), true);
        disk.due_points(&mut store, Instant::now());
        let dl = Instant::now() + Duration::from_secs(5);
        while Instant::now() < dl {
            let _ = disk.take_landings(&mut store);
            if store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed)
        );

        // First judge_owed advances `owed.landed` past block 0 to 1.
        disk.judge_owed(&mut store, Instant::now());
        assert_eq!(disk.owed.len(), 1);
        assert_eq!(disk.owed[0].landed, 1);
        assert!(store.get(id).unwrap().disk().unwrap().chain_owed);

        // Evict block 0, then land blocks 1 and 2.
        assert!(disk.manager.remove(&cold[0]));
        put_block(&disk.manager, 1);
        put_block(&disk.manager, 2);

        // judge_owed must verify the full chain, catch missing block 0, rewind
        // `owed.landed = 0`, and keep `chain_owed == true`.
        disk.judge_owed(&mut store, Instant::now());
        assert!(
            store.get(id).unwrap().disk().unwrap().chain_owed,
            "judge_owed must NOT clear chain_owed when earlier block 0 was evicted"
        );
        assert_eq!(disk.owed.len(), 1);
        assert_eq!(disk.owed[0].landed, 0);

        // Re-land block 0 -> full chain now intact -> chain_owed clears!
        put_block(&disk.manager, 0);
        disk.judge_owed(&mut store, Instant::now());
        assert!(
            !store.get(id).unwrap().disk().unwrap().chain_owed,
            "judge_owed must clear chain_owed once full SSD chain is verified intact"
        );
        assert!(disk.owed.is_empty());

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_only_uploads_without_states_owed_keep_offered_blocks_bounded() {
        let dir = temp_dir("kv-only-offered-bounded");
        let mut disk = open_unit_disk(&dir, "ddeeff00112233445566778899aabbcc");
        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);

        // Upload 4 batches x 40 = 160 KV blocks (> OFFER_RETIRE_BATCH = 32)
        // while keeping `states_owed == false` (checkpoint points are skipped
        // by `wanted()` and never enter `self.owed`).
        const BATCHES: usize = 4;
        const PER_BATCH: usize = 40;
        let total_blocks = BATCHES * PER_BATCH;
        let tokens: Vec<u32> = (0..(total_blocks * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); total_blocks];
        let line = Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        };
        let hot = store.compute_chain(line);
        let cold = crate::disk_tier::state_disk::lineage_keys(
            ColdGroup::Kv,
            disk.fingerprint,
            line,
            DummyCodec::BLOCK_ROWS as u32,
        );
        let mut source = FixedBlocks {
            bytes_per_block: 32,
        };

        for batch in 0..BATCHES {
            let end_blocks = (batch + 1) * PER_BATCH;
            let end_rows = end_blocks * DummyCodec::BLOCK_ROWS;
            let prefix_line = Lineage {
                tokens: &tokens[..end_rows],
                extra_keys: &extra_keys[..end_blocks],
                salt: 0,
            };
            // Publish a disposable checkpoint state so `wanted()` skips it and
            // `states_owed` remains false throughout.
            let ckpt_id = store
                .insert(prefix_line, DummyState(16), StateClass::Checkpoint)
                .unwrap()
                .id;
            disk.start_inner(
                1,
                &tokens[..end_rows],
                &extra_keys[..end_blocks],
                &hot[..end_blocks],
                0,
                DummyCodec::BLOCK_ROWS,
            );
            disk.published_with_head_inner(&store, 1, end_rows, None, Some(ckpt_id), false);
            disk.step_now_inner(&mut store, &mut source);
            assert!(
                disk.owed.is_empty(),
                "checkpoint points must not create states_owed"
            );

            // Wait for parker to hand off every queued block AND retire
            // `offered_blocks` back to 0 on its own once the writer catches up.
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                let (item_bytes, offering, offered_raw_len) = {
                    let slot = disk.parker.lock();
                    (
                        slot.item_bytes,
                        slot.offering_block.is_some(),
                        slot.offered_blocks.len(),
                    )
                };
                if item_bytes == 0 && !offering && offered_raw_len == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(
                disk.parker.lock().offered_blocks.len(),
                0,
                "parker must retire completed offered_blocks back to 0 after batch {batch} without states_owed"
            );
        }

        let (present, _) = disk
            .manager
            .contains_many_in(ColdGroup::Kv, &cold)
            .expect("index not poisoned");
        assert_eq!(
            present,
            vec![true; total_blocks],
            "all {total_blocks} KV-only blocks must persist on SSD"
        );
        assert_eq!(disk.offered_blocks_len(), 0);
        assert_eq!(
            disk.drain_runs(),
            0,
            "KV-only retirement must not run state-owed plan drains"
        );

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn judge_owed_does_not_abandon_state_while_missing_block_is_pending_or_unretired() {
        let dir = temp_dir("judge-owed-pending-protect");
        let mut disk = open_unit_disk(&dir, "eeff00112233445566778899aabbccdd");
        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);
        let tokens: Vec<u32> = (0..(3 * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); 3];
        let line = Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        };
        let hot = store.compute_chain(line);
        let id = store
            .insert(line, DummyState(4096), StateClass::Ordinary)
            .unwrap()
            .id;

        let layout = ColdCacheLayout {
            block_size: DummyCodec::BLOCK_ROWS as u32,
            num_layers: 1,
            num_kv_heads: 1,
            head_size: 4,
            cache_dtype: "Float16".to_string(),
            key_bytes_per_layer: 16,
            value_bytes_per_layer: 0,
        };
        let cold = crate::disk_tier::state_disk::lineage_keys(
            ColdGroup::Kv,
            disk.fingerprint,
            line,
            DummyCodec::BLOCK_ROWS as u32,
        );
        let fp = disk.fingerprint;
        let put_block = |manager: &Arc<ColdCacheManager>, i: usize| {
            let block = ColdObject::Block(ColdCacheBlock {
                key: cold[i],
                fingerprint: fp,
                tokens: tokens[i * DummyCodec::BLOCK_ROWS..(i + 1) * DummyCodec::BLOCK_ROWS]
                    .to_vec(),
                layout: layout.clone(),
                layers: vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(1); 16],
                    values: Vec::new(),
                }],
            });
            assert!(
                manager
                    .offer(block, Instant::now() + Duration::from_secs(5))
                    .unwrap()
                    .is_none()
            );
            assert!(manager.drain(Duration::from_secs(5)));
        };

        // Land blocks 0 and 1 plus the state blob, leaving block 2 missing.
        put_block(&disk.manager, 0);
        put_block(&disk.manager, 1);
        disk.published_with_head_inner(&store, 1, tokens.len(), None, Some(id), true);
        disk.due_points(&mut store, Instant::now());
        let dl = Instant::now() + Duration::from_secs(5);
        while Instant::now() < dl {
            let _ = disk.take_landings(&mut store);
            if store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let state_key = store.get(id).unwrap().disk().unwrap().key;
        assert!(
            disk.manager
                .contains_in(&state_key, ColdGroup::DFlash2State)
        );
        assert!(!disk.manager.contains_in(&cold[2], ColdGroup::Kv));

        // Hold the parker so our injected in-flight states stay deterministic
        // while no cursor owes anything.
        disk.parker.lock().hold = true;
        assert!(disk.cursors.is_empty());

        let t0 = Instant::now();
        let past_give_up = t0 + disk.give_up + Duration::from_secs(5);

        // 1. Missing block in `ParkerItem::Copying`: must NOT start or expire timer.
        {
            let mut slot = disk.parker.lock();
            slot.items.push_back(super::ParkerItem::Copying {
                id: 1,
                key: cold[2],
                bytes: 16,
            });
            slot.item_bytes = 16;
        }
        disk.judge_owed(&mut store, t0);
        disk.judge_owed(&mut store, past_give_up);
        assert!(
            disk.manager
                .contains_in(&state_key, ColdGroup::DFlash2State)
        );
        assert!(store.get(id).unwrap().disk().unwrap().chain_owed);
        assert!(disk.owed[0].stuck.is_none());

        // 2. Missing block in `offering_block` (with `item_bytes == 0`): must NOT expire.
        {
            let mut slot = disk.parker.lock();
            slot.items.clear();
            slot.item_bytes = 0;
            slot.offering_block = Some((cold[2], ColdGroup::Kv));
        }
        disk.judge_owed(&mut store, t0);
        disk.judge_owed(&mut store, past_give_up);
        assert!(
            disk.manager
                .contains_in(&state_key, ColdGroup::DFlash2State)
        );
        assert!(store.get(id).unwrap().disk().unwrap().chain_owed);
        assert!(disk.owed[0].stuck.is_none());

        // 3. Missing block in unretired `offered_blocks` while parker queue is
        //    completely idle (`item_bytes == 0 && offering_block.is_none()`):
        //    must NOT start or expire abandonment timer.
        {
            let mut slot = disk.parker.lock();
            slot.offering_block = None;
            let unretired_seq = disk.manager.block_writer_completed_seq() + 1;
            slot.offered_blocks
                .push_back((cold[2], ColdGroup::Kv, unretired_seq));
        }
        disk.judge_owed(&mut store, t0);
        disk.judge_owed(&mut store, past_give_up);
        assert!(
            disk.manager
                .contains_in(&state_key, ColdGroup::DFlash2State),
            "landed state blob must NOT be deleted while missing block is unretired in offered_blocks"
        );
        assert!(store.get(id).unwrap().disk().unwrap().chain_owed);
        assert_eq!(disk.owed.len(), 1);
        assert!(disk.owed[0].stuck.is_none());
        assert_eq!(disk.telemetry.refused.load(Ordering::Relaxed), 0);

        // Once block 2 lands and the writer watermark advances past
        // `unretired_seq`, `judge_owed` settles `chain_owed = false`.
        put_block(&disk.manager, 2);
        {
            let mut slot = disk.parker.lock();
            slot.prune_offered_blocks(disk.manager.block_writer_completed_seq());
            slot.hold = false;
            disk.parker.wake.notify_all();
        }
        disk.judge_owed(&mut store, Instant::now());
        assert!(
            store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && !c.chain_owed),
            "state must become durable once block 2 lands and retires"
        );
        assert!(disk.owed.is_empty());
        assert_eq!(disk.offered_blocks_len(), 0);

        // Keep `hot` used cleanly.
        let _ = hot;
        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "test-hooks")]
    #[test]
    fn judge_owed_paused_cold_writer_preserves_landed_state_past_give_up() {
        let dir = temp_dir("judge-owed-paused-writer");
        let mut disk = open_unit_disk(&dir, "ff00112233445566778899aabbccddee");
        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);
        let tokens: Vec<u32> = (0..(3 * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); 3];
        let line = Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        };
        let hot = store.compute_chain(line);
        let id = store
            .insert(line, DummyState(4096), StateClass::Ordinary)
            .unwrap()
            .id;

        let layout = ColdCacheLayout {
            block_size: DummyCodec::BLOCK_ROWS as u32,
            num_layers: 1,
            num_kv_heads: 1,
            head_size: 4,
            cache_dtype: "Float16".to_string(),
            key_bytes_per_layer: 16,
            value_bytes_per_layer: 0,
        };
        let cold = crate::disk_tier::state_disk::lineage_keys(
            ColdGroup::Kv,
            disk.fingerprint,
            line,
            DummyCodec::BLOCK_ROWS as u32,
        );
        let fp = disk.fingerprint;
        for (i, &key) in cold.iter().enumerate().take(2) {
            let block = ColdObject::Block(ColdCacheBlock {
                key,
                fingerprint: fp,
                tokens: tokens[i * DummyCodec::BLOCK_ROWS..(i + 1) * DummyCodec::BLOCK_ROWS]
                    .to_vec(),
                layout: layout.clone(),
                layers: vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(1); 16],
                    values: Vec::new(),
                }],
            });
            assert!(
                disk.manager
                    .offer(block, Instant::now() + Duration::from_secs(5))
                    .unwrap()
                    .is_none()
            );
        }
        assert!(disk.manager.drain(Duration::from_secs(5)));

        // Register cursor and land the state blob before pausing the writer.
        disk.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 1, tokens.len(), None, Some(id), true);
        disk.due_points(&mut store, Instant::now());
        let dl = Instant::now() + Duration::from_secs(5);
        while Instant::now() < dl {
            let _ = disk.take_landings(&mut store);
            if store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let state_key = store.get(id).unwrap().disk().unwrap().key;
        assert!(
            disk.manager
                .contains_in(&state_key, ColdGroup::DFlash2State)
        );
        assert!(!disk.manager.contains_in(&cold[2], ColdGroup::Kv));

        // Pause the cold writer so it accepts block 2 into its channel without
        // persisting it yet.
        let pause = disk.manager.pause_writer_for_test().expect("pause writer");
        let mut source = FixedBlocks {
            bytes_per_block: 16,
        };
        disk.step_now_inner(&mut store, &mut source);
        assert!(
            !disk.owes(1),
            "cursor must finish queuing block 2 to the parker"
        );

        // Wait until the parker hands block 2 to `manager.offer` so the parker
        // queue is completely idle while block 2 sits inside the paused writer.
        let offer_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < offer_deadline {
            if disk.parker_item_bytes() == 0
                && !disk.parker_is_offering()
                && disk.offered_blocks_len() == 1
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(disk.parker_item_bytes(), 0);
        assert!(!disk.parker_is_offering());
        assert_eq!(disk.offered_blocks_len(), 1);
        assert!(!disk.manager.contains_in(&cold[2], ColdGroup::Kv));

        // Advance `judge_owed` past the 10-second `give_up` grace period: the
        // landed state blob must NOT be deleted while block 2 is in the paused
        // cold writer.
        let t0 = Instant::now();
        disk.judge_owed(&mut store, t0);
        disk.judge_owed(&mut store, t0 + disk.give_up + Duration::from_secs(5));
        assert!(
            disk.manager
                .contains_in(&state_key, ColdGroup::DFlash2State),
            "landed state blob must NOT be deleted while last KV block is queued in paused writer"
        );
        assert!(
            store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && c.chain_owed),
            "state entry must remain landed and awaiting its chain"
        );
        assert_eq!(disk.owed.len(), 1);
        assert!(disk.owed[0].stuck.is_none());

        // Resume the cold writer and verify block 2 lands, `offered_blocks`
        // retires back to 0, and `judge_owed` marks `chain_owed = false`.
        drop(pause);
        let land_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < land_deadline {
            if disk.manager.contains_in(&cold[2], ColdGroup::Kv) && disk.offered_blocks_len() == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(disk.manager.contains_in(&cold[2], ColdGroup::Kv));
        assert_eq!(disk.offered_blocks_len(), 0);

        disk.judge_owed(&mut store, Instant::now());
        assert!(
            store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && !c.chain_owed),
            "resuming writer must let the state become durable (chain_owed == false)"
        );
        assert!(disk.owed.is_empty());

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn open_unit_disk_with_limits(
        dir: &std::path::Path,
        ns: &str,
        quota_bytes: u64,
        queue_depth: usize,
    ) -> PrefixDisk<DummyCodec> {
        let temp_root = dir.join("tmp");
        std::fs::create_dir_all(&temp_root).unwrap();
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(quota_bytes),
            persistent: true,
            cache_dir: Some(dir.join("cache")),
            temp_root: Some(temp_root),
        };
        let fp = ColdCacheFingerprint::from_components([ns.as_bytes()]);
        let tier = crate::disk_tier::open_disk_tier_with_queue_depth(
            &opts,
            || {
                Some(PersistentIdentity {
                    namespace: ns.to_string(),
                    state: fp,
                    kv: fp,
                })
            },
            16,
            Some(queue_depth),
        )
        .unwrap();
        let telemetry = Arc::new(DiskTelemetry::default());
        let mut disk = PrefixDisk::open_inner(tier, telemetry, DummyCodec).unwrap();
        disk.minimum = DummyCodec::BLOCK_ROWS;
        disk.delay = Duration::ZERO;
        disk
    }

    #[test]
    fn kv_only_write_failure_preserved_across_watermark_retirement_for_drain_and_close() {
        for check_close in [false, true] {
            let label = if check_close {
                "kv-only-fail-preserved-close"
            } else {
                "kv-only-fail-preserved-drain"
            };
            let dir = temp_dir(label);
            // Quota (512 B) is smaller than each 2048 B KV block, so every
            // block write fails deterministically inside the cold writer on all
            // platforms and storage modes without requiring extra hooks.
            let ns = if check_close {
                "11223344556677889900aabbccddeeff"
            } else {
                "223344556677889900aabbccddeeff11"
            };
            let mut disk = open_unit_disk_with_limits(&dir, ns, 512, 8);
            let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);

            const BLOCKS: usize = 8;
            let tokens: Vec<u32> = (0..(BLOCKS * DummyCodec::BLOCK_ROWS) as u32).collect();
            let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); BLOCKS];
            let line = Lineage {
                tokens: &tokens,
                extra_keys: &extra_keys,
                salt: 0,
            };
            let hot = store.compute_chain(line);
            let ckpt_id = store
                .insert(line, DummyState(16), StateClass::Checkpoint)
                .unwrap()
                .id;
            let mut source = FixedBlocks {
                bytes_per_block: 2048,
            };

            disk.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
            disk.published_with_head_inner(&store, 1, tokens.len(), None, Some(ckpt_id), false);
            disk.step_now_inner(&mut store, &mut source);
            assert!(
                disk.owed.is_empty(),
                "KV-only path must keep states_owed false"
            );

            // Wait for parker to offer all blocks and retire `offered_blocks`
            // back to 0 via the lock-free writer watermark (without barriers).
            let dl = Instant::now() + Duration::from_secs(5);
            while Instant::now() < dl {
                let (item_bytes, offering, offered_raw_len) = {
                    let slot = disk.parker.lock();
                    (
                        slot.item_bytes,
                        slot.offering_block.is_some(),
                        slot.offered_blocks.len(),
                    )
                };
                if item_bytes == 0
                    && !offering
                    && offered_raw_len == 0
                    && disk.manager.stats().write_errors >= BLOCKS as u64
                {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(disk.offered_blocks_len(), 0);
            assert_eq!(disk.parker.lock().offered_blocks.len(), 0);
            assert_eq!(disk.drain_runs(), 0);
            assert!(
                disk.manager.stats().write_errors >= BLOCKS as u64,
                "every oversized KV block write must record a write_error"
            );

            // Background watermark retirement must NEVER clear the writer's
            // failure latch before an explicit durability drain or close().
            if check_close {
                let closer = disk.closer().upgrade().expect("live closer");
                let closed_ok = closer.close(Instant::now() + Duration::from_secs(5));
                assert!(
                    !closed_ok,
                    "Closer::close() must still report false after earlier KV-only write failures"
                );
            } else {
                assert!(
                    !disk.manager.drain(Duration::from_secs(5)),
                    "explicit durability drain must still report false after earlier KV-only write failures"
                );
            }

            drop(disk);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[cfg(feature = "test-hooks")]
    #[test]
    fn kv_only_injected_write_failure_preserved_after_subsequent_succeeding_retirements() {
        for check_close in [false, true] {
            let label = if check_close {
                "kv-only-injected-fail-close"
            } else {
                "kv-only-injected-fail-drain"
            };
            let dir = temp_dir(label);
            let ns = if check_close {
                "3344556677889900aabbccddeeff1122"
            } else {
                "44556677889900aabbccddeeff112233"
            };
            let mut disk = open_unit_disk(&dir, ns);
            let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);

            const FAIL_BLOCKS: usize = 4;
            const OK_BLOCKS: usize = 48;
            const TOTAL_BLOCKS: usize = FAIL_BLOCKS + OK_BLOCKS;
            let tokens: Vec<u32> = (0..(TOTAL_BLOCKS * DummyCodec::BLOCK_ROWS) as u32).collect();
            let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); TOTAL_BLOCKS];
            let line = Lineage {
                tokens: &tokens,
                extra_keys: &extra_keys,
                salt: 0,
            };
            let hot = store.compute_chain(line);
            let cold = crate::disk_tier::state_disk::lineage_keys(
                ColdGroup::Kv,
                disk.fingerprint,
                line,
                DummyCodec::BLOCK_ROWS as u32,
            );
            let mut source = FixedBlocks {
                bytes_per_block: 64,
            };

            // Inject a writer space failure for the first 4 KV-only blocks.
            disk.manager.set_space_override_for_test(Some(Box::new(|| {
                Err("injected KV-only write failure".to_string())
            })));
            let fail_rows = FAIL_BLOCKS * DummyCodec::BLOCK_ROWS;
            let fail_ckpt = store
                .insert(
                    Lineage {
                        tokens: &tokens[..fail_rows],
                        extra_keys: &extra_keys[..FAIL_BLOCKS],
                        salt: 0,
                    },
                    DummyState(16),
                    StateClass::Checkpoint,
                )
                .unwrap()
                .id;
            disk.start_inner(
                1,
                &tokens[..fail_rows],
                &extra_keys[..FAIL_BLOCKS],
                &hot[..FAIL_BLOCKS],
                0,
                DummyCodec::BLOCK_ROWS,
            );
            disk.published_with_head_inner(&store, 1, fail_rows, None, Some(fail_ckpt), false);
            disk.step_now_inner(&mut store, &mut source);

            let dl = Instant::now() + Duration::from_secs(5);
            while Instant::now() < dl {
                if disk.parker_item_bytes() == 0
                    && !disk.parker_is_offering()
                    && disk.offered_blocks_len() == 0
                    && disk.manager.stats().write_errors >= FAIL_BLOCKS as u64
                {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(disk.offered_blocks_len(), 0);
            assert!(disk.manager.stats().write_errors >= FAIL_BLOCKS as u64);

            // Clear the failure hook and stream 48 succeeding KV-only blocks
            // so background watermark retirement advances repeatedly across
            // many clean writes.
            disk.manager.set_space_override_for_test(None);
            let ok_ckpt = store
                .insert(line, DummyState(16), StateClass::Checkpoint)
                .unwrap()
                .id;
            disk.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
            disk.published_with_head_inner(&store, 1, tokens.len(), None, Some(ok_ckpt), false);
            disk.step_now_inner(&mut store, &mut source);

            let dl2 = Instant::now() + Duration::from_secs(5);
            while Instant::now() < dl2 {
                let (item_bytes, offering, offered_raw_len) = {
                    let slot = disk.parker.lock();
                    (
                        slot.item_bytes,
                        slot.offering_block.is_some(),
                        slot.offered_blocks.len(),
                    )
                };
                if item_bytes == 0 && !offering && offered_raw_len == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(disk.offered_blocks_len(), 0);
            assert_eq!(disk.parker.lock().offered_blocks.len(), 0);
            assert_eq!(disk.drain_runs(), 0);
            let (present, _) = disk
                .manager
                .contains_many_in(ColdGroup::Kv, &cold[FAIL_BLOCKS..])
                .expect("index not poisoned");
            assert_eq!(
                present,
                vec![true; OK_BLOCKS],
                "all {OK_BLOCKS} subsequent KV-only blocks must persist"
            );

            // Despite 48 succeeding blocks retiring through the watermark, the
            // earlier failure latch must remain preserved for drain()/close().
            if check_close {
                let closer = disk.closer().upgrade().expect("live closer");
                let closed_ok = closer.close(Instant::now() + Duration::from_secs(5));
                assert!(
                    !closed_ok,
                    "Closer::close() must still report false after earlier failure + 48 clean retirements"
                );
            } else {
                assert!(
                    !disk.manager.drain(Duration::from_secs(5)),
                    "explicit drain() must still report false after earlier failure + 48 clean retirements"
                );
            }

            drop(disk);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn kv_only_sustained_channel_saturation_keeps_offered_blocks_bounded() {
        const QUEUE_DEPTH: usize = 4;
        const BATCHES: usize = 8;
        const PER_BATCH: usize = 32;
        const TOTAL_BLOCKS: usize = BATCHES * PER_BATCH;

        let dir = temp_dir("kv-only-sustained-saturation");
        let mut disk = open_unit_disk_with_limits(
            &dir,
            "556677889900aabbccddeeff11223344",
            128 << 20,
            QUEUE_DEPTH,
        );
        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);

        let tokens: Vec<u32> = (0..(TOTAL_BLOCKS * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); TOTAL_BLOCKS];
        let line = Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        };
        let hot = store.compute_chain(line);
        let cold = crate::disk_tier::state_disk::lineage_keys(
            ColdGroup::Kv,
            disk.fingerprint,
            line,
            DummyCodec::BLOCK_ROWS as u32,
        );
        let mut source = FixedBlocks {
            bytes_per_block: 16 * 1024,
        };

        let mut max_raw_offered = 0usize;
        let mut max_pruned_offered = 0usize;
        // Stream 8 back-to-back batches of 32 blocks (256 total >> QUEUE_DEPTH=4)
        // WITHOUT calling explicit `drain()` between batches.
        for batch in 0..BATCHES {
            let end_blocks = (batch + 1) * PER_BATCH;
            let end_rows = end_blocks * DummyCodec::BLOCK_ROWS;
            let prefix_line = Lineage {
                tokens: &tokens[..end_rows],
                extra_keys: &extra_keys[..end_blocks],
                salt: 0,
            };
            let ckpt_id = store
                .insert(prefix_line, DummyState(16), StateClass::Checkpoint)
                .unwrap()
                .id;
            disk.start_inner(
                1,
                &tokens[..end_rows],
                &extra_keys[..end_blocks],
                &hot[..end_blocks],
                0,
                DummyCodec::BLOCK_ROWS,
            );
            disk.published_with_head_inner(&store, 1, end_rows, None, Some(ckpt_id), false);

            let dl = Instant::now() + Duration::from_secs(10);
            while disk.owes(1) && Instant::now() < dl {
                disk.step_now_inner(&mut store, &mut source);
                let raw_len = disk.parker.lock().offered_blocks.len();
                max_raw_offered = max_raw_offered.max(raw_len);
                max_pruned_offered = max_pruned_offered.max(disk.offered_blocks_len());
                if disk.owes(1) {
                    std::thread::yield_now();
                }
            }
            assert!(
                !disk.owes(1),
                "cursor must finish queuing batch {batch} under sustained saturation"
            );
            let raw_len = disk.parker.lock().offered_blocks.len();
            max_raw_offered = max_raw_offered.max(raw_len);
            max_pruned_offered = max_pruned_offered.max(disk.offered_blocks_len());
        }

        // Wait for the writer to catch up (still without calling `drain()`),
        // sampling `offered_blocks` continuously.
        let settle = Instant::now() + Duration::from_secs(15);
        while Instant::now() < settle {
            let (item_bytes, offering, raw_len) = {
                let slot = disk.parker.lock();
                (
                    slot.item_bytes,
                    slot.offering_block.is_some(),
                    slot.offered_blocks.len(),
                )
            };
            max_raw_offered = max_raw_offered.max(raw_len);
            max_pruned_offered = max_pruned_offered.max(disk.offered_blocks_len());
            if item_bytes == 0 && !offering && raw_len == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        // With lock-free writer watermark pruning, `offered_blocks` is bounded
        // by at most the writer's in-flight window (`QUEUE_DEPTH + 1`) even
        // under sustained saturation across 256 blocks without any drain().
        assert!(
            max_raw_offered <= QUEUE_DEPTH + 1,
            "raw offered_blocks len ({max_raw_offered}) exceeded in-flight window ({})",
            QUEUE_DEPTH + 1
        );
        assert!(
            max_pruned_offered <= QUEUE_DEPTH + 1,
            "pruned offered_blocks_len ({max_pruned_offered}) exceeded in-flight window ({})",
            QUEUE_DEPTH + 1
        );
        assert_eq!(disk.offered_blocks_len(), 0);
        assert_eq!(disk.parker.lock().offered_blocks.len(), 0);
        assert_eq!(disk.drain_runs(), 0);

        let (present, _) = disk
            .manager
            .contains_many_in(ColdGroup::Kv, &cold)
            .expect("index not poisoned");
        assert_eq!(
            present,
            vec![true; TOTAL_BLOCKS],
            "all {TOTAL_BLOCKS} blocks must persist under sustained saturation"
        );

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "test-hooks")]
    #[test]
    fn reclaim_entry_preserves_state_when_queued_kv_block_survives_unrelated_ssd_removal() {
        use std::collections::HashSet;

        struct HotToggleBlocks {
            hot_set: HashSet<u64>,
        }

        impl Blocks for HotToggleBlocks {
            fn begin(&mut self, _: &[u32]) -> bool {
                true
            }

            fn is_hot(&self, hot: u64) -> bool {
                self.hot_set.contains(&hot)
            }

            fn block(&mut self, i: usize, hot: u64) -> Option<Vec<ColdLayerBlock>> {
                if !self.hot_set.contains(&hot) {
                    return None;
                }
                Some(vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(1); 16],
                    values: Vec::new(),
                }])
            }

            fn layout(&self, layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
                let first = layers.first()?;
                Some(ColdCacheLayout {
                    block_size: DummyCodec::BLOCK_ROWS as u32,
                    num_layers: layers.len() as u32,
                    num_kv_heads: 1,
                    head_size: 4,
                    cache_dtype: "Float16".to_string(),
                    key_bytes_per_layer: first.keys.len(),
                    value_bytes_per_layer: first.values.len(),
                })
            }
        }

        let dir = temp_dir("reclaim-queued-kv-unrelated-removal");
        let mut disk = open_unit_disk(&dir, "8899aabbccddeeff0011223344556677");
        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);
        let tokens: Vec<u32> = (0..(3 * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); 3];
        let line = Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        };
        let hot = store.compute_chain(line);
        let id = store
            .insert(line, DummyState(4096), StateClass::Ordinary)
            .unwrap()
            .id;

        let layout = ColdCacheLayout {
            block_size: DummyCodec::BLOCK_ROWS as u32,
            num_layers: 1,
            num_kv_heads: 1,
            head_size: 4,
            cache_dtype: "Float16".to_string(),
            key_bytes_per_layer: 16,
            value_bytes_per_layer: 0,
        };
        let cold = crate::disk_tier::state_disk::lineage_keys(
            ColdGroup::Kv,
            disk.fingerprint,
            line,
            DummyCodec::BLOCK_ROWS as u32,
        );
        let fp = disk.fingerprint;
        // Land blocks 0 and 1 plus one unrelated KV block so we can later
        // remove the unrelated block to bump the global `removal_epoch`.
        for (i, &key) in cold.iter().enumerate().take(2) {
            let block = ColdObject::Block(ColdCacheBlock {
                key,
                fingerprint: fp,
                tokens: tokens[i * DummyCodec::BLOCK_ROWS..(i + 1) * DummyCodec::BLOCK_ROWS]
                    .to_vec(),
                layout: layout.clone(),
                layers: vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(1); 16],
                    values: Vec::new(),
                }],
            });
            assert!(
                disk.manager
                    .offer(block, Instant::now() + Duration::from_secs(5))
                    .unwrap()
                    .is_none()
            );
        }
        let unrelated_tokens = vec![99_001u32, 99_002, 99_003, 99_004];
        let unrelated_key =
            ColdCacheKey::chain(ColdGroup::Kv, fp, None, &unrelated_tokens, &[], 0, 0);
        let unrelated_block = ColdObject::Block(ColdCacheBlock {
            key: unrelated_key,
            fingerprint: fp,
            tokens: unrelated_tokens,
            layout,
            layers: vec![ColdLayerBlock {
                keys: vec![0xAB; 16],
                values: Vec::new(),
            }],
        });
        assert!(
            disk.manager
                .offer(unrelated_block, Instant::now() + Duration::from_secs(5))
                .unwrap()
                .is_none()
        );
        assert!(disk.manager.drain(Duration::from_secs(5)));
        assert!(disk.manager.contains_in(&unrelated_key, ColdGroup::Kv));

        // Land the state blob on SSD while block 2 is still missing.
        disk.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 1, tokens.len(), None, Some(id), true);
        disk.due_points(&mut store, Instant::now());
        let dl = Instant::now() + Duration::from_secs(5);
        while Instant::now() < dl {
            let _ = disk.take_landings(&mut store);
            if store
                .get(id)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let state_key = store.get(id).unwrap().disk().unwrap().key;
        assert!(
            disk.manager
                .contains_in(&state_key, ColdGroup::DFlash2State)
        );
        assert!(!disk.manager.contains_in(&cold[2], ColdGroup::Kv));

        // Pause the cold writer, queue block 2 into it via the parker, then
        // release block 2 from the hot GPU pool so it exists ONLY in the paused
        // cold writer queue (`offered_blocks`).
        let pause = disk.manager.pause_writer_for_test().expect("pause writer");
        let mut source = HotToggleBlocks {
            hot_set: hot.iter().copied().collect(),
        };
        disk.step_now_inner(&mut store, &mut source);
        let offer_dl = Instant::now() + Duration::from_secs(5);
        while Instant::now() < offer_dl {
            if disk.parker_item_bytes() == 0
                && !disk.parker_is_offering()
                && disk.offered_blocks_len() == 1
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(disk.offered_blocks_len(), 1);
        assert!(!disk.manager.contains_in(&cold[2], ColdGroup::Kv));

        // Drop block 2 from the hot GPU source and bump `removal_epoch` by
        // removing the unrelated SSD object.
        source.hot_set.remove(&hot[2]);
        let epoch_before = disk.manager.removal_epoch().expect("removal_epoch");
        assert!(disk.manager.remove(&unrelated_key));
        let epoch_after = disk.manager.removal_epoch().expect("removal_epoch");
        assert!(
            epoch_after > epoch_before,
            "removing unrelated SSD object must advance global removal_epoch"
        );

        // Reclaim MUST treat block 2 as pending (returning `Pending`, NOT
        // `Erased`) and preserve both the state entry and its landed SSD blob.
        for need_pages in [false, true] {
            let outcome =
                disk.reclaim_entry_with_source(&mut store, &mut source, id, true, need_pages);
            assert_eq!(
                outcome,
                PrefixReclaimOutcome::Pending,
                "reclaim must return Pending while block 2 is queued in writer even after unrelated SSD removal (need_pages={need_pages})"
            );
            assert!(
                store.get(id).is_some_and(
                    |e| e.ram().is_some() && e.disk().is_some_and(|c| c.landed && c.chain_owed)
                ),
                "reclaim must not drop RAM or erase state while block 2 is queued"
            );
            assert!(
                disk.manager
                    .contains_in(&state_key, ColdGroup::DFlash2State),
                "reclaim must not delete landed state blob while block 2 is queued"
            );
        }

        // Resume the cold writer: block 2 lands, watermark retires it, and a
        // subsequent reclaim drops RAM cleanly into a durable disk-only entry.
        drop(pause);
        let land_dl = Instant::now() + Duration::from_secs(5);
        while Instant::now() < land_dl {
            if disk.manager.contains_in(&cold[2], ColdGroup::Kv) && disk.offered_blocks_len() == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(disk.manager.contains_in(&cold[2], ColdGroup::Kv));
        assert_eq!(disk.offered_blocks_len(), 0);

        let final_outcome =
            disk.reclaim_entry_with_source(&mut store, &mut source, id, true, false);
        assert_eq!(
            final_outcome,
            PrefixReclaimOutcome::RamDropped,
            "reclaim must succeed cleanly once queued block 2 lands"
        );
        assert!(
            store.get(id).is_some_and(
                |e| e.ram().is_none() && e.disk().is_some_and(|c| c.landed && !c.chain_owed)
            ),
            "entry must become durable disk-only after reclaim"
        );
        assert!(
            disk.manager
                .contains_in(&state_key, ColdGroup::DFlash2State)
        );

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn poll_landings_drains_closed_synced_shared_cursor_with_zero_begin_calls() {
        use super::PinnedBlockSource;
        use mlx_paged_attn::{
            BlockAllocator, LayerKVPool, PagedAttentionConfig, metal::MetalDtype,
        };

        struct CountingSharedPoolBlocks<'a> {
            inner: PoolBlocks<'a>,
            begin_calls: usize,
        }

        impl Blocks for CountingSharedPoolBlocks<'_> {
            fn begin(&mut self, lineage: &[u32]) -> bool {
                self.begin_calls += 1;
                self.inner.begin(lineage)
            }

            fn block(&mut self, _: usize, _: u64) -> Option<Vec<ColdLayerBlock>> {
                panic!(
                    "StorageModeShared poll_landings must never fall back to synchronous D2H block copy"
                );
            }

            fn supports_shared_pin(&self) -> bool {
                self.inner.supports_shared_pin()
            }

            fn max_pinned_blocks(&self) -> usize {
                self.inner.max_pinned_blocks()
            }

            fn pin_shared_block(&mut self, i: usize, hot: u64) -> Option<PinnedBlockSource> {
                self.inner.pin_shared_block(i, hot)
            }

            fn is_hot(&self, hot: u64) -> bool {
                self.inner.is_hot(hot)
            }
        }

        let pool_cfg = PagedAttentionConfig {
            block_size: DummyCodec::BLOCK_ROWS as u32,
            num_kv_heads: 1,
            head_size: 8,
            num_layers: 1,
            gpu_memory_mb: 16,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        // 8 blocks -> `max_pinned_blocks = (8 / 4).max(1) = 2`, forcing a
        // 6-block closed cursor to drain across 3 batches.
        let Ok(pool) = LayerKVPool::new(pool_cfg, 8, 8, MetalDtype::BFloat16) else {
            return;
        };
        if !pool.is_all_shared() {
            return;
        }
        let allocator = Arc::new(std::sync::Mutex::new(BlockAllocator::new(
            8,
            8,
            DummyCodec::BLOCK_ROWS as u32,
        )));
        let mut adapter =
            PagedKVCacheAdapter::new(allocator, Arc::new(pool), DummyCodec::BLOCK_ROWS as u32)
                .unwrap();

        let total_blocks = 6usize;
        let tokens: Vec<u32> = (0..(total_blocks * DummyCodec::BLOCK_ROWS) as u32)
            .map(|i| 10 + i)
            .collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); total_blocks];

        adapter.begin_request(1).unwrap();
        adapter.reserve_rows(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();
        let mut store: HybridStateStore<DummyState> =
            HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);
        let lineage = Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        };
        let hot = store.compute_chain(lineage);
        assert_eq!(hot.len(), total_blocks);
        let reg = adapter
            .register_committed_blocks_with_chain(tokens.len(), &extra_keys, 0, &hot)
            .unwrap();
        assert!(reg.is_registered());

        let id = store
            .insert(lineage, DummyState(42), StateClass::Ordinary)
            .unwrap()
            .id;

        let dir = temp_dir("poll-landings-closed-synced");
        let mut disk = open_unit_disk(&dir, "0123456789abcdef0123456789abcdef");
        // Hold parker briefly so `step_now` hits `max_pinned = 2` on batch 1.
        disk.parker.lock().hold = true;

        disk.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 1, tokens.len(), None, Some(id), false);
        disk.expedite_point(id);
        disk.close(1);

        // Open sibling cursor 2 (remains open; must NOT be synced or drained by poll_landings).
        let open_tokens: Vec<u32> = (0..(2 * DummyCodec::BLOCK_ROWS) as u32)
            .map(|i| 1000 + i)
            .collect();
        let open_extra = vec![Vec::new(); 2];
        let open_hot = vec![0xAAAA_0001, 0xAAAA_0002];
        disk.start_inner(
            2,
            &open_tokens,
            &open_extra,
            &open_hot,
            0,
            DummyCodec::BLOCK_ROWS,
        );
        disk.published_with_head_inner(&store, 2, open_tokens.len(), None, None, false);

        let mut source = CountingSharedPoolBlocks {
            inner: PoolBlocks(&mut adapter),
            begin_calls: 0,
        };
        // One turn-close `step_now` syncs seq 1 and pins only the first 2 blocks.
        disk.step_now_inner(&mut store, &mut source);
        let begin_after_close = source.begin_calls;
        assert!(
            begin_after_close >= 1,
            "turn-close step_now must call begin()"
        );
        assert_eq!(disk.cursors.get(&1).unwrap().blocks, 2);
        assert!(disk.cursors.get(&1).unwrap().synced_after_close);
        assert!(!disk.cursors.get(&2).unwrap().closed);
        assert!(!disk.cursors.get(&2).unwrap().synced_after_close);

        // Release parker and drive ONLY `poll_landings`: must drain blocks 2..6
        // and settle `chain_owed = false` with ZERO additional `source.begin()` calls.
        disk.parker.lock().hold = false;
        disk.parker.wake.notify_all();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut settled = false;
        while Instant::now() < deadline {
            disk.poll_landings(&mut store, &mut source);
            if !disk.cursors.contains_key(&1)
                && store
                    .get(id)
                    .and_then(|e| e.disk())
                    .is_some_and(|c| c.landed && !c.chain_owed)
            {
                settled = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            settled,
            "poll_landings must drain remaining closed-cursor blocks and settle chain_owed = false"
        );
        assert_eq!(
            source.begin_calls, begin_after_close,
            "poll_landings must perform ZERO additional source.begin() GPU syncs"
        );
        assert!(
            disk.cursors.contains_key(&2) && !disk.cursors.get(&2).unwrap().closed,
            "open sibling cursor 2 must remain untouched by closed-cursor poll_landings drain"
        );

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn top_up_inner_batches_consecutive_absent_blocks_and_honors_budget_and_errors() {
        struct BatchRecordingBlocks {
            bytes_per_block: usize,
            fail_on: Option<usize>,
            single_calls: Vec<usize>,
            batch_calls: Vec<Vec<usize>>,
        }

        impl BatchRecordingBlocks {
            fn make_block(&self, i: usize) -> Vec<ColdLayerBlock> {
                vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(1); self.bytes_per_block],
                    values: Vec::new(),
                }]
            }
        }

        impl Blocks for BatchRecordingBlocks {
            fn begin(&mut self, _: &[u32]) -> bool {
                true
            }

            fn block(&mut self, i: usize, _: u64) -> Option<Vec<ColdLayerBlock>> {
                self.single_calls.push(i);
                if self.fail_on == Some(i) {
                    return None;
                }
                Some(self.make_block(i))
            }

            fn blocks_batch(&mut self, items: &[(usize, u64)]) -> Vec<Vec<ColdLayerBlock>> {
                self.batch_calls
                    .push(items.iter().map(|&(i, _)| i).collect());
                let mut out = Vec::with_capacity(items.len());
                for &(i, _) in items {
                    if self.fail_on == Some(i) {
                        break;
                    }
                    out.push(self.make_block(i));
                }
                out
            }

            fn block_bytes_hint(&self) -> Option<u64> {
                Some(self.bytes_per_block as u64)
            }

            fn layout(&self, layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
                let first = layers.first()?;
                Some(ColdCacheLayout {
                    block_size: DummyCodec::BLOCK_ROWS as u32,
                    num_layers: layers.len() as u32,
                    num_kv_heads: 1,
                    head_size: 4,
                    cache_dtype: "Float16".to_string(),
                    key_bytes_per_layer: first.keys.len(),
                    value_bytes_per_layer: first.values.len(),
                })
            }
        }

        let dir = temp_dir("top-up-blocks-batch");
        let mut disk = open_unit_disk(&dir, "abcdef0123456789abcdef0123456789");
        disk.parker.lock().hold = true;

        let total_blocks = 6;
        let tokens: Vec<u32> = (0..(total_blocks * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); total_blocks];
        let hot: Vec<u64> = (101..=100 + total_blocks as u64).collect();
        let store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);

        // Pre-land block 2 only -> absent runs are [0, 1] and [3, 4, 5].
        disk.start_inner(1, &tokens, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 1, tokens.len(), None, None, false);
        let keys = disk.cursors.get(&1).unwrap().cold.clone();
        let layout = ColdCacheLayout {
            block_size: DummyCodec::BLOCK_ROWS as u32,
            num_layers: 1,
            num_kv_heads: 1,
            head_size: 4,
            cache_dtype: "Float16".to_string(),
            key_bytes_per_layer: 32,
            value_bytes_per_layer: 0,
        };
        let landed_2 = ColdObject::Block(ColdCacheBlock {
            key: keys[2],
            fingerprint: disk.fingerprint,
            tokens: tokens[2 * DummyCodec::BLOCK_ROWS..3 * DummyCodec::BLOCK_ROWS].to_vec(),
            layout: layout.clone(),
            layers: vec![ColdLayerBlock {
                keys: vec![3u8; 32],
                values: Vec::new(),
            }],
        });
        assert!(
            disk.manager
                .offer(landed_2, Instant::now() + Duration::from_secs(5))
                .unwrap()
                .is_none()
        );
        assert!(disk.manager.drain(Duration::from_secs(5)));

        let mut source = BatchRecordingBlocks {
            bytes_per_block: 32,
            fail_on: None,
            single_calls: Vec::new(),
            batch_calls: Vec::new(),
        };
        disk.top_up_inner(1, &mut source, false, false, None);
        assert_eq!(source.batch_calls, vec![vec![0, 1], vec![3, 4, 5]]);
        assert!(
            source.single_calls.is_empty(),
            "consecutive multi-block runs must use blocks_batch"
        );
        assert_eq!(disk.cursors.get(&1).unwrap().blocks, total_blocks);
        assert_eq!(disk.parker.lock().item_bytes, 5 * 32);

        // Reset parker queue and test tight `queue_bytes = 64` (2 blocks) on a
        // fresh cursor with all 6 blocks absent -> exactly one 2-block batch.
        {
            let mut slot = disk.parker.lock();
            slot.items.clear();
            slot.item_bytes = 0;
        }
        let tokens2: Vec<u32> =
            (1000..1000 + (total_blocks * DummyCodec::BLOCK_ROWS) as u32).collect();
        disk.start_inner(2, &tokens2, &extra_keys, &hot, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 2, tokens2.len(), None, None, false);
        disk.queue_bytes = 64;
        let mut tight = BatchRecordingBlocks {
            bytes_per_block: 32,
            fail_on: None,
            single_calls: Vec::new(),
            batch_calls: Vec::new(),
        };
        disk.top_up_inner(2, &mut tight, false, false, None);
        assert_eq!(tight.batch_calls, vec![vec![0, 1]]);
        assert!(tight.single_calls.is_empty());
        assert_eq!(disk.cursors.get(&2).unwrap().blocks, 2);
        assert_eq!(disk.parker.lock().item_bytes, 64);

        // Test singleton absent block -> falls back to `block()`, not `blocks_batch()`.
        {
            let mut slot = disk.parker.lock();
            slot.items.clear();
            slot.item_bytes = 0;
        }
        disk.queue_bytes = 32; // fits exactly 1 block -> singleton fallback
        let mut singleton = BatchRecordingBlocks {
            bytes_per_block: 32,
            fail_on: None,
            single_calls: Vec::new(),
            batch_calls: Vec::new(),
        };
        disk.top_up_inner(2, &mut singleton, false, false, None);
        assert_eq!(singleton.single_calls, vec![2]);
        assert!(singleton.batch_calls.is_empty());
        assert_eq!(disk.cursors.get(&2).unwrap().blocks, 3);

        // Test `blocks_batch` partial miss at block 4 in `[3, 4, 5]` -> queues
        // the readable prefix (block 3, advancing `cursor.blocks` to 4) and then
        // marks `cursor.broken = true`.
        {
            let mut slot = disk.parker.lock();
            slot.items.clear();
            slot.item_bytes = 0;
        }
        disk.queue_bytes = QUEUE_BYTES;
        let mut failing = BatchRecordingBlocks {
            bytes_per_block: 32,
            fail_on: Some(4),
            single_calls: Vec::new(),
            batch_calls: Vec::new(),
        };
        disk.top_up_inner(2, &mut failing, false, false, None);
        assert_eq!(failing.batch_calls, vec![vec![3, 4, 5]]);
        let cur2 = disk.cursors.get(&2).unwrap();
        assert!(cur2.broken);
        assert_eq!(cur2.blocks, 4);
        assert_eq!(disk.parker.lock().item_bytes, 32);

        disk.parker.lock().hold = false;
        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pool_blocks_batch_matches_single_block_reads() {
        use mlx_paged_attn::{
            BlockAllocator, LayerKVPool, PagedAttentionConfig, metal::MetalDtype,
        };

        let pool_cfg = PagedAttentionConfig {
            block_size: DummyCodec::BLOCK_ROWS as u32,
            num_kv_heads: 2,
            head_size: 8,
            num_layers: 2,
            gpu_memory_mb: 16,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        };
        let Ok(pool) = LayerKVPool::new(pool_cfg, 8, 8, MetalDtype::BFloat16) else {
            return;
        };
        let (key_blob, val_blob) = pool.block_blob_bytes().unwrap();
        let key_len = usize::try_from(key_blob).unwrap();
        let val_len = usize::try_from(val_blob).unwrap();
        let num_layers = pool.num_layers();
        let allocator = Arc::new(std::sync::Mutex::new(BlockAllocator::new(
            8,
            8,
            DummyCodec::BLOCK_ROWS as u32,
        )));
        let mut adapter =
            PagedKVCacheAdapter::new(allocator, Arc::new(pool), DummyCodec::BLOCK_ROWS as u32)
                .unwrap();

        let total_blocks = 4usize;
        let tokens: Vec<u32> = (0..(total_blocks * DummyCodec::BLOCK_ROWS) as u32)
            .map(|i| 50 + i)
            .collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); total_blocks];
        adapter.begin_request(1).unwrap();
        adapter.reserve_rows(tokens.len() as u32).unwrap();
        adapter.record_tokens(&tokens).unwrap();

        let store: HybridStateStore<DummyState> =
            HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);
        let hot = store.compute_chain(Lineage {
            tokens: &tokens,
            extra_keys: &extra_keys,
            salt: 0,
        });
        assert_eq!(hot.len(), total_blocks);
        let reg = adapter
            .register_committed_blocks_with_chain(tokens.len(), &extra_keys, 0, &hot)
            .unwrap();
        assert!(reg.is_registered());

        // Populate each physical block with distinct deterministic byte patterns.
        for (slot, &h) in hot.iter().enumerate() {
            let blk = adapter.cached_block(h).unwrap();
            let layer_bufs: Vec<(Vec<u8>, Vec<u8>)> = (0..num_layers)
                .map(|l| {
                    let k: Vec<u8> = (0..key_len)
                        .map(|j| ((slot * 37 + l * 13 + j) & 0xFF) as u8)
                        .collect();
                    let v: Vec<u8> = (0..val_len)
                        .map(|j| ((slot * 53 + l * 19 + j + 7) & 0xFF) as u8)
                        .collect();
                    (k, v)
                })
                .collect();
            let layer_refs: Vec<(&[u8], &[u8])> = layer_bufs
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            adapter
                .layer_kv_pool()
                .write_block_all_layers(blk.block_id, &layer_refs)
                .unwrap();
        }

        let mut source = PoolBlocks(&mut adapter);
        assert!(source.begin(&tokens));
        assert_eq!(
            source.block_bytes_hint(),
            Some((key_blob + val_blob) * num_layers as u64)
        );

        let items: Vec<(usize, u64)> = hot.iter().copied().enumerate().collect();
        let single: Vec<Vec<ColdLayerBlock>> = items
            .iter()
            .map(|&(i, h)| source.block(i, h).unwrap())
            .collect();
        let batched = source.blocks_batch(&items);
        assert_eq!(batched.len(), single.len());
        for (b_layers, s_layers) in batched.iter().zip(single.iter()) {
            assert_eq!(b_layers.len(), s_layers.len());
            for (bl, sl) in b_layers.iter().zip(s_layers.iter()) {
                assert_eq!(bl.keys, sl.keys);
                assert_eq!(bl.values, sl.values);
            }
        }

        // Empty, singleton, and missing-hot-hash prefix preservation edge cases.
        assert!(source.blocks_batch(&[]).is_empty());
        let one = source.blocks_batch(&[items[1]]);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0][0].keys, single[1][0].keys);
        assert_eq!(one[0][0].values, single[1][0].values);

        // Partial miss at index 1 -> returns 1-block readable prefix matching single[0].
        let prefix1 = source.blocks_batch(&[items[0], (99, 0xDEAD_BEEF_CAFE_BABE)]);
        assert_eq!(prefix1.len(), 1);
        assert_eq!(prefix1[0][0].keys, single[0][0].keys);
        assert_eq!(prefix1[0][0].values, single[0][0].values);

        // Partial miss at index 2 -> returns 2-block readable prefix via batched D2H.
        let prefix2 =
            source.blocks_batch(&[items[0], items[1], (99, 0xDEAD_BEEF_CAFE_BABE), items[2]]);
        assert_eq!(prefix2.len(), 2);
        for (b_layers, s_layers) in prefix2.iter().zip(single[..2].iter()) {
            assert_eq!(b_layers.len(), s_layers.len());
            for (bl, sl) in b_layers.iter().zip(s_layers.iter()) {
                assert_eq!(bl.keys, sl.keys);
                assert_eq!(bl.values, sl.values);
            }
        }

        // Miss at index 0 -> empty readable prefix.
        assert!(
            source
                .blocks_batch(&[(99, 0xDEAD_BEEF_CAFE_BABE), items[0]])
                .is_empty()
        );
    }

    #[test]
    fn step_closed_bounded_advances_closed_cursors_within_budget_and_skips_open_peers() {
        struct BoundedBatchBlocks {
            bytes_per_block: usize,
            begin_calls: usize,
            batch_calls: Vec<Vec<usize>>,
            single_calls: Vec<usize>,
        }

        impl BoundedBatchBlocks {
            fn make_block(&self, i: usize) -> Vec<ColdLayerBlock> {
                vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(1); self.bytes_per_block],
                    values: Vec::new(),
                }]
            }
        }

        impl Blocks for BoundedBatchBlocks {
            fn begin(&mut self, _: &[u32]) -> bool {
                self.begin_calls += 1;
                true
            }

            fn block(&mut self, i: usize, _: u64) -> Option<Vec<ColdLayerBlock>> {
                self.single_calls.push(i);
                Some(self.make_block(i))
            }

            fn blocks_batch(&mut self, items: &[(usize, u64)]) -> Vec<Vec<ColdLayerBlock>> {
                self.batch_calls
                    .push(items.iter().map(|&(i, _)| i).collect());
                items.iter().map(|&(i, _)| self.make_block(i)).collect()
            }

            fn block_bytes_hint(&self) -> Option<u64> {
                Some(self.bytes_per_block as u64)
            }

            fn layout(&self, layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
                let first = layers.first()?;
                Some(ColdCacheLayout {
                    block_size: DummyCodec::BLOCK_ROWS as u32,
                    num_layers: layers.len() as u32,
                    num_kv_heads: 1,
                    head_size: 4,
                    cache_dtype: "Float16".to_string(),
                    key_bytes_per_layer: first.keys.len(),
                    value_bytes_per_layer: first.values.len(),
                })
            }
        }

        let dir = temp_dir("step-closed-bounded");
        let mut disk = open_unit_disk(&dir, "11223344556677889900aabbccddeeff");
        disk.parker.lock().hold = true;

        let closed_blocks = 10usize;
        let open_blocks = 6usize;
        let closed_tokens: Vec<u32> =
            (0..(closed_blocks * DummyCodec::BLOCK_ROWS) as u32).collect();
        let open_tokens: Vec<u32> =
            (5000..5000 + (open_blocks * DummyCodec::BLOCK_ROWS) as u32).collect();
        let closed_extra: Vec<Vec<u64>> = vec![Vec::new(); closed_blocks];
        let open_extra: Vec<Vec<u64>> = vec![Vec::new(); open_blocks];
        let closed_hot: Vec<u64> = (101..=100 + closed_blocks as u64).collect();
        let open_hot: Vec<u64> = (201..=200 + open_blocks as u64).collect();
        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);

        // Seq 1: closed cursor owing 10 blocks.
        disk.start_inner(
            1,
            &closed_tokens,
            &closed_extra,
            &closed_hot,
            0,
            DummyCodec::BLOCK_ROWS,
        );
        disk.published_with_head_inner(&store, 1, closed_tokens.len(), None, None, false);
        disk.close(1);

        // Seq 2: open peer cursor owing 6 blocks (must NEVER be touched).
        disk.start_inner(
            2,
            &open_tokens,
            &open_extra,
            &open_hot,
            0,
            DummyCodec::BLOCK_ROWS,
        );
        disk.published_with_head_inner(&store, 2, open_tokens.len(), None, None, false);

        assert!(disk.closed_step_due());

        let mut source = BoundedBatchBlocks {
            bytes_per_block: 32,
            begin_calls: 0,
            batch_calls: Vec::new(),
            single_calls: Vec::new(),
        };

        // Call 1 (max_blocks = 4): copies blocks 0..4 in one batch, leaves open cursor 2 untouched.
        disk.step_closed_bounded(&mut store, &mut source, 4);
        assert_eq!(source.batch_calls, vec![vec![0, 1, 2, 3]]);
        assert!(source.single_calls.is_empty());
        assert_eq!(source.begin_calls, 1);
        assert_eq!(disk.cursors.get(&1).unwrap().blocks, 4);
        assert_eq!(disk.cursors.get(&2).unwrap().blocks, 0);
        // Immediately after a step, closed_step_due waits for STEP_TOP_UP cadence.
        assert!(!disk.closed_step_due());

        // Call 2 (max_blocks = 4): copies blocks 4..8 in one batch.
        disk.step_closed_bounded(&mut store, &mut source, 4);
        assert_eq!(source.batch_calls, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
        assert!(source.single_calls.is_empty());
        assert_eq!(disk.cursors.get(&1).unwrap().blocks, 8);
        assert_eq!(disk.cursors.get(&2).unwrap().blocks, 0);

        // Call 3 (max_blocks = 4): copies final 2 blocks [8, 9] and removes finished closed cursor 1.
        disk.step_closed_bounded(&mut store, &mut source, 4);
        assert_eq!(
            source.batch_calls,
            vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9]]
        );
        assert!(source.single_calls.is_empty());
        assert!(
            !disk.cursors.contains_key(&1),
            "drained closed cursor 1 must be removed"
        );
        assert_eq!(
            disk.cursors.get(&2).unwrap().blocks,
            0,
            "open peer cursor 2 must remain untouched by step_closed_bounded"
        );
        assert_eq!(disk.parker.lock().item_bytes, (closed_blocks * 32) as u64);

        // Once closed cursors are drained, closed_step_due is false even past cadence.
        disk.closed_step_after = Instant::now() - super::STEP_TOP_UP;
        assert!(!disk.closed_step_due());

        disk.parker.lock().hold = false;
        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct DraftRecordingCodec {
        seg_hint: Option<u64>,
        single_calls: Arc<std::sync::Mutex<Vec<u8>>>,
        batch_calls: Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    }

    impl DraftRecordingCodec {
        fn encode_tag(seg: &[u8]) -> Vec<u8> {
            let mut out = Vec::with_capacity(seg.len() + 4);
            out.extend_from_slice(b"SEG:");
            out.extend_from_slice(seg);
            out
        }
    }

    impl PrefixCodec for DraftRecordingCodec {
        type StoreState = DummyState;
        type DecodedState = Vec<u8>;
        type Segment = Vec<u8>;

        const BLOCK_ROWS: usize = 4;
        const THREAD_NAME: &'static str = "unit-draft-parker";
        const LOG_PREFIX: &'static str = "unit_draft_disk";
        const EXTEND_CURSOR: bool = true;
        const FLUSH_POLICY: FlushPolicy = FlushPolicy::DrainCursorsStrict;
        const COUNT_ON_TIER_BYTES: bool = false;

        fn spans(&self) -> Vec<u64> {
            vec![16]
        }

        fn geometry(&self) -> String {
            "unit-draft-16".to_string()
        }

        fn has_draft(&self) -> bool {
            true
        }

        fn segment_stride(&self) -> usize {
            Self::BLOCK_ROWS
        }

        fn segment_format(&self) -> u32 {
            3
        }

        fn segment_bytes_hint(&self) -> Option<u64> {
            self.seg_hint
        }

        fn state_matches_lane(&self, _: &DummyState, _: usize) -> bool {
            true
        }

        fn state_segment_count(&self, _: &DummyState) -> usize {
            0
        }

        fn expected_segment_count(&self, row: usize, stride: usize) -> usize {
            row.saturating_sub(1) / stride.max(1)
        }

        fn encode_state_into(&self, _: &DummyState, into: &mut [u8]) -> Result<bool> {
            into.fill(0x5A);
            Ok(true)
        }

        fn decode_state(&self, bytes: &[u8], _: usize, _: Vec<Vec<u8>>) -> Option<Vec<u8>> {
            (bytes.len() == 16 && bytes.iter().all(|&b| b == 0x5A)).then(|| bytes.to_vec())
        }

        fn encode_segment(&self, _: usize, segment: &Vec<u8>) -> Result<Option<Vec<u8>>> {
            self.single_calls.lock().unwrap().push(segment[0]);
            Ok(Some(Self::encode_tag(segment)))
        }

        fn encode_segments_batch(
            &self,
            _: usize,
            segments: &[Vec<u8>],
        ) -> Result<Option<Vec<Vec<u8>>>> {
            self.batch_calls
                .lock()
                .unwrap()
                .push(segments.iter().map(|s| s[0]).collect());
            Ok(Some(segments.iter().map(|s| Self::encode_tag(s)).collect()))
        }

        fn decode_segment(&self, bytes: &[u8]) -> Option<Vec<u8>> {
            bytes.strip_prefix(b"SEG:").map(|rest| rest.to_vec())
        }
    }

    fn open_draft_unit_disk(
        dir: &std::path::Path,
        ns: &str,
        seg_hint: Option<u64>,
    ) -> (
        PrefixDisk<DraftRecordingCodec>,
        Arc<std::sync::Mutex<Vec<u8>>>,
        Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    ) {
        let temp_root = dir.join("tmp");
        std::fs::create_dir_all(&temp_root).unwrap();
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(dir.join("cache")),
            temp_root: Some(temp_root),
        };
        let fp = ColdCacheFingerprint::from_components([ns.as_bytes()]);
        let tier = open_disk_tier(
            &opts,
            || {
                Some(PersistentIdentity {
                    namespace: ns.to_string(),
                    state: fp,
                    kv: fp,
                })
            },
            16,
        )
        .unwrap();
        let telemetry = Arc::new(DiskTelemetry::default());
        let single_calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let batch_calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let codec = DraftRecordingCodec {
            seg_hint,
            single_calls: Arc::clone(&single_calls),
            batch_calls: Arc::clone(&batch_calls),
        };
        let mut disk = PrefixDisk::open_inner(tier, telemetry, codec).unwrap();
        disk.minimum = DraftRecordingCodec::BLOCK_ROWS;
        disk.delay = Duration::ZERO;
        (disk, single_calls, batch_calls)
    }

    #[test]
    fn top_up_inner_bounds_and_batches_segments_with_contains_many_in() {
        let dir = temp_dir("top-up-segments-bounded");
        let (mut disk, single_calls, batch_calls) =
            open_draft_unit_disk(&dir, "22334455667788990011aabbccddeeff", Some(20));
        disk.parker.lock().hold = true;

        // 11 blocks -> 10 valid whole draft segments (draft_segment_key needs tokens[(k+1)*4]).
        let total_blocks = 11usize;
        let total_segments = 10usize;
        let tokens: Vec<u32> =
            (0..(total_blocks * DraftRecordingCodec::BLOCK_ROWS) as u32).collect();
        let extra_keys: Vec<Vec<u64>> = vec![Vec::new(); total_blocks];
        let hot: Vec<u64> = (1..=total_blocks as u64).collect();
        let segments: Vec<Vec<u8>> = (0..total_segments).map(|k| vec![k as u8; 16]).collect();
        let store: HybridStateStore<DummyState> =
            HybridStateStore::new(DraftRecordingCodec::BLOCK_ROWS as u32);

        disk.start_inner(
            1,
            &tokens,
            &extra_keys,
            &hot,
            0,
            DraftRecordingCodec::BLOCK_ROWS,
        );
        disk.published_with_head_inner(&store, 1, tokens.len(), Some(&segments), None, false);
        // Simulate blocks already copied so only segments remain on cursor 1.
        disk.cursors.get_mut(&1).unwrap().blocks = total_blocks;

        let mut source = FixedBlocks {
            bytes_per_block: 32,
        };

        // Call 1 (budget = 4): probes all 10 segment keys in 1 batch, encodes 0..4 in 1 batch.
        disk.top_up_probe_keys.set(0);
        disk.top_up_probe_batches.set(0);
        let c1 = disk.top_up_inner(1, &mut source, false, false, Some(4));
        assert_eq!(c1, 4);
        assert_eq!(disk.top_up_probe_batches.get(), 1);
        assert_eq!(disk.top_up_probe_keys.get(), total_segments);
        assert_eq!(disk.cursors.get(&1).unwrap().segments, 4);
        assert_eq!(*batch_calls.lock().unwrap(), vec![vec![0u8, 1, 2, 3]]);
        assert!(single_calls.lock().unwrap().is_empty());

        // Call 2 (budget = 4): resumes cleanly at segment 4, encodes 4..8 in 1 batch.
        let c2 = disk.top_up_inner(1, &mut source, false, false, Some(4));
        assert_eq!(c2, 4);
        assert_eq!(disk.cursors.get(&1).unwrap().segments, 8);
        assert_eq!(
            *batch_calls.lock().unwrap(),
            vec![vec![0u8, 1, 2, 3], vec![4, 5, 6, 7]]
        );

        // Call 3 (budget = 4): finishes final 2 segments [8, 9] and clears owes(1).
        let c3 = disk.top_up_inner(1, &mut source, false, false, Some(4));
        assert_eq!(c3, 2);
        assert_eq!(disk.cursors.get(&1).unwrap().segments, total_segments);
        assert!(!disk.owes(1));
        assert_eq!(
            *batch_calls.lock().unwrap(),
            vec![vec![0u8, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9]]
        );
        assert!(single_calls.lock().unwrap().is_empty());

        // Shared budget across blocks + segments on cursor 2:
        // 2 remaining blocks + 5 remaining segments with budget = 4 -> 2 blocks + 2 segments.
        let tokens2: Vec<u32> =
            (2000..2000 + (6 * DraftRecordingCodec::BLOCK_ROWS) as u32).collect();
        let extra2: Vec<Vec<u64>> = vec![Vec::new(); 6];
        let hot2: Vec<u64> = (100..106).collect();
        let segs2: Vec<Vec<u8>> = (10..15).map(|k| vec![k as u8; 16]).collect();
        disk.start_inner(
            2,
            &tokens2,
            &extra2,
            &hot2,
            0,
            DraftRecordingCodec::BLOCK_ROWS,
        );
        disk.published_with_head_inner(&store, 2, tokens2.len(), Some(&segs2), None, false);
        disk.cursors.get_mut(&2).unwrap().blocks = 4; // 2 blocks remaining (4, 5)
        batch_calls.lock().unwrap().clear();

        let shared1 = disk.top_up_inner(2, &mut source, false, false, Some(4));
        assert_eq!(shared1, 4);
        assert_eq!(disk.cursors.get(&2).unwrap().blocks, 6);
        assert_eq!(disk.cursors.get(&2).unwrap().segments, 2);
        assert_eq!(*batch_calls.lock().unwrap(), vec![vec![10u8, 11]]);

        let shared2 = disk.top_up_inner(2, &mut source, false, false, Some(4));
        assert_eq!(shared2, 3);
        assert_eq!(disk.cursors.get(&2).unwrap().segments, 5);
        assert!(!disk.owes(2));
        assert_eq!(
            *batch_calls.lock().unwrap(),
            vec![vec![10u8, 11], vec![12, 13, 14]]
        );

        disk.parker.lock().hold = false;
        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn step_closed_bounded_drains_segment_only_closed_cursor_without_starving() {
        let dir = temp_dir("step-closed-bounded-segments");
        let (mut disk, single_calls, batch_calls) =
            open_draft_unit_disk(&dir, "33445566778899001122aabbccddeeff", Some(20));
        disk.parker.lock().hold = true;

        let closed_blocks = 11usize;
        let closed_segs_count = 10usize;
        let open_blocks = 5usize;
        let open_segs_count = 4usize;

        let closed_tokens: Vec<u32> =
            (0..(closed_blocks * DraftRecordingCodec::BLOCK_ROWS) as u32).collect();
        let open_tokens: Vec<u32> =
            (8000..8000 + (open_blocks * DraftRecordingCodec::BLOCK_ROWS) as u32).collect();
        let closed_extra: Vec<Vec<u64>> = vec![Vec::new(); closed_blocks];
        let open_extra: Vec<Vec<u64>> = vec![Vec::new(); open_blocks];
        let closed_hot: Vec<u64> = (101..=100 + closed_blocks as u64).collect();
        let open_hot: Vec<u64> = (201..=200 + open_blocks as u64).collect();
        let closed_segs: Vec<Vec<u8>> = (0..closed_segs_count).map(|k| vec![k as u8; 16]).collect();
        let open_segs: Vec<Vec<u8>> = (50..50 + open_segs_count)
            .map(|k| vec![k as u8; 16])
            .collect();
        let mut store = HybridStateStore::new(DraftRecordingCodec::BLOCK_ROWS as u32);

        // Seq 1: closed cursor with 0 remaining blocks and 10 remaining segments.
        disk.start_inner(
            1,
            &closed_tokens,
            &closed_extra,
            &closed_hot,
            0,
            DraftRecordingCodec::BLOCK_ROWS,
        );
        disk.published_with_head_inner(
            &store,
            1,
            closed_tokens.len(),
            Some(&closed_segs),
            None,
            false,
        );
        disk.cursors.get_mut(&1).unwrap().blocks = closed_blocks;
        disk.close(1);

        // Seq 2: open peer cursor with 0 remaining blocks and 4 remaining segments (must stay untouched).
        disk.start_inner(
            2,
            &open_tokens,
            &open_extra,
            &open_hot,
            0,
            DraftRecordingCodec::BLOCK_ROWS,
        );
        disk.published_with_head_inner(&store, 2, open_tokens.len(), Some(&open_segs), None, false);
        disk.cursors.get_mut(&2).unwrap().blocks = open_blocks;

        assert!(
            disk.closed_step_due(),
            "closed cursor with 0 remaining blocks and >0 remaining segments must be due"
        );

        let mut source = FixedBlocks {
            bytes_per_block: 32,
        };

        // Call 1 (budget = 4): drains segments 0..4.
        disk.step_closed_bounded(&mut store, &mut source, 4);
        assert_eq!(disk.cursors.get(&1).unwrap().segments, 4);
        assert_eq!(disk.cursors.get(&2).unwrap().segments, 0);
        assert_eq!(*batch_calls.lock().unwrap(), vec![vec![0u8, 1, 2, 3]]);

        // Call 2 (budget = 4): drains segments 4..8.
        disk.step_closed_bounded(&mut store, &mut source, 4);
        assert_eq!(disk.cursors.get(&1).unwrap().segments, 8);
        assert_eq!(disk.cursors.get(&2).unwrap().segments, 0);
        assert_eq!(
            *batch_calls.lock().unwrap(),
            vec![vec![0u8, 1, 2, 3], vec![4, 5, 6, 7]]
        );

        // Call 3 (budget = 4): drains final segments 8..10 and removes finished closed cursor 1.
        disk.step_closed_bounded(&mut store, &mut source, 4);
        assert!(
            !disk.cursors.contains_key(&1),
            "drained segment-only closed cursor 1 must be removed"
        );
        assert_eq!(
            disk.cursors.get(&2).unwrap().segments,
            0,
            "open peer cursor 2 must remain untouched by step_closed_bounded"
        );
        assert_eq!(
            *batch_calls.lock().unwrap(),
            vec![vec![0u8, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9]]
        );
        assert!(single_calls.lock().unwrap().is_empty());

        disk.closed_step_after = Instant::now() - super::STEP_TOP_UP;
        assert!(!disk.closed_step_due());

        disk.parker.lock().hold = false;
        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn top_up_inner_batch_segment_encoding_matches_single_segment_keys_and_payloads() {
        let dir_batch = temp_dir("seg-equiv-batch");
        let dir_single = temp_dir("seg-equiv-single");
        let ns = "44556677889900112233aabbccddeeff";
        let (mut disk_batch, single_b, batch_b) = open_draft_unit_disk(&dir_batch, ns, Some(20));
        let (mut disk_single, single_s, batch_s) = open_draft_unit_disk(&dir_single, ns, None);
        disk_batch.parker.lock().hold = true;
        disk_single.parker.lock().hold = true;

        let total_blocks = 7usize;
        let total_segments = 6usize;
        let tokens: Vec<u32> =
            (0..(total_blocks * DraftRecordingCodec::BLOCK_ROWS) as u32).collect();
        let extra: Vec<Vec<u64>> = vec![Vec::new(); total_blocks];
        let hot: Vec<u64> = (1..=total_blocks as u64).collect();
        let segments: Vec<Vec<u8>> = (0..total_segments)
            .map(|k| vec![(k as u8).wrapping_add(11); 16])
            .collect();
        let store: HybridStateStore<DummyState> =
            HybridStateStore::new(DraftRecordingCodec::BLOCK_ROWS as u32);

        for disk in [&mut disk_batch, &mut disk_single] {
            disk.start_inner(1, &tokens, &extra, &hot, 0, DraftRecordingCodec::BLOCK_ROWS);
            disk.published_with_head_inner(&store, 1, tokens.len(), Some(&segments), None, false);
            disk.cursors.get_mut(&1).unwrap().blocks = total_blocks;
        }

        // Pre-land segment 2 on both tiers so absent runs split into [0, 1] and [3, 4, 5].
        let pre_k = 2usize;
        let pre_key = super::draft_segment_key(
            disk_batch.fingerprint,
            &disk_batch.cursors.get(&1).unwrap().draft_chain,
            &tokens,
            DraftRecordingCodec::BLOCK_ROWS,
            DraftRecordingCodec::BLOCK_ROWS,
            pre_k,
        )
        .unwrap();
        let pre_payload = DraftRecordingCodec::encode_tag(&segments[pre_k]);
        let pre_layout = super::segment_sidecar_layout(
            ColdGroup::HybridDraft,
            (pre_k + 1) * DraftRecordingCodec::BLOCK_ROWS,
            3,
            pre_k + 1,
            DraftRecordingCodec::BLOCK_ROWS,
            pre_payload.len(),
        )
        .unwrap();
        for disk in [&disk_batch, &disk_single] {
            let obj = ColdObject::Sidecar(super::ColdSidecar {
                key: pre_key,
                fingerprint: disk.fingerprint,
                layout: pre_layout.clone(),
                tensors: vec![pre_payload.clone()],
            });
            assert!(
                disk.manager
                    .offer(obj, Instant::now() + Duration::from_secs(5))
                    .unwrap()
                    .is_none()
            );
            assert!(disk.manager.drain(Duration::from_secs(5)));
        }

        let mut source = FixedBlocks {
            bytes_per_block: 32,
        };
        assert_eq!(
            disk_batch.top_up_inner(1, &mut source, false, false, None),
            5
        );
        assert_eq!(
            disk_single.top_up_inner(1, &mut source, false, false, None),
            5
        );

        // Batched disk must have invoked encode_segments_batch for [0, 1] and [3, 4, 5].
        assert_eq!(
            *batch_b.lock().unwrap(),
            vec![vec![11u8, 12], vec![14, 15, 16]]
        );
        assert!(single_b.lock().unwrap().is_empty());
        // Single-hintless disk must have invoked encode_segment one by one.
        assert!(batch_s.lock().unwrap().is_empty());
        assert_eq!(*single_s.lock().unwrap(), vec![11u8, 12, 14, 15, 16]);

        // Extract enqueued sidecars from both parker queues and verify exact identity.
        let extract = |disk: &PrefixDisk<DraftRecordingCodec>| {
            let slot = disk.parker.lock();
            slot.items
                .iter()
                .map(|item| match item {
                    super::ParkerItem::Ready(ColdObject::Sidecar(sc)) => (
                        sc.key,
                        sc.fingerprint,
                        sc.layout.clone(),
                        sc.tensors.clone(),
                    ),
                    _ => panic!("expected Ready(Sidecar)"),
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(extract(&disk_batch), extract(&disk_single));

        disk_batch.parker.lock().hold = false;
        disk_single.parker.lock().hold = false;
        drop(disk_batch);
        drop(disk_single);
        let _ = std::fs::remove_dir_all(&dir_batch);
        let _ = std::fs::remove_dir_all(&dir_single);
    }

    #[test]
    fn start_inner_parks_partially_drained_closed_cursor_across_prompt_change_and_short_prompt() {
        let dir = temp_dir("park-closed-cursor-on-prompt-change");
        let (mut disk, _single_calls, _batch_calls) =
            open_draft_unit_disk(&dir, "55667788990011223344aabbccddeeff", Some(20));
        // Require at least 2 blocks (8 tokens) so a 1-block prompt exercises `< minimum`.
        disk.minimum = DraftRecordingCodec::BLOCK_ROWS * 2;
        let stride = DraftRecordingCodec::BLOCK_ROWS;
        let mut store: HybridStateStore<DummyState> = HybridStateStore::new(stride as u32);
        let mut source = FixedBlocks {
            bytes_per_block: 32,
        };

        // Peer seq 2: open and active throughout — must stay completely untouched.
        let peer_blocks = 4usize;
        let peer_segs_count = 3usize;
        let peer_tokens: Vec<u32> = (90_000..90_000 + (peer_blocks * stride) as u32).collect();
        let peer_extra: Vec<Vec<u64>> = vec![Vec::new(); peer_blocks];
        let peer_hot: Vec<u64> = (9_001..=9_000 + peer_blocks as u64).collect();
        let peer_segs: Vec<Vec<u8>> = (90..90 + peer_segs_count)
            .map(|k| vec![k as u8; 16])
            .collect();
        disk.start_inner(2, &peer_tokens, &peer_extra, &peer_hot, 0, stride);
        disk.published_with_head_inner(&store, 2, peer_tokens.len(), Some(&peer_segs), None, false);

        // --- Case A: owner replaces partially drained closed cursor with a different prompt >= minimum ---
        let p1_blocks = 6usize;
        let p1_segs_count = 5usize;
        let p1_tokens: Vec<u32> = (1_000..1_000 + (p1_blocks * stride) as u32).collect();
        let p1_extra: Vec<Vec<u64>> = vec![Vec::new(); p1_blocks];
        let p1_hot: Vec<u64> = (101..=100 + p1_blocks as u64).collect();
        let p1_segs: Vec<Vec<u8>> = (1..=p1_segs_count).map(|k| vec![k as u8; 16]).collect();
        disk.start_inner(1, &p1_tokens, &p1_extra, &p1_hot, 0, stride);
        disk.published_with_head_inner(&store, 1, p1_tokens.len(), Some(&p1_segs), None, false);
        let p1_cold = disk.cursors.get(&1).unwrap().cold.clone();
        let p1_seg_keys: Vec<ColdCacheKey> = (0..p1_segs_count)
            .map(|k| {
                super::draft_segment_key(
                    disk.fingerprint,
                    &disk.cursors.get(&1).unwrap().draft_chain,
                    &p1_tokens,
                    stride,
                    stride,
                    k,
                )
                .unwrap()
            })
            .collect();
        disk.close(1);

        // Close pass with small budget = 4 copies 4/6 KV blocks, leaving 2 KV blocks + 5 segments.
        disk.step_closed_bounded(&mut store, &mut source, 4);
        assert_eq!(disk.cursors.get(&1).unwrap().blocks, 4);
        assert_eq!(disk.cursors.get(&1).unwrap().segments, 0);
        assert_eq!(disk.cursors.get(&2).unwrap().blocks, 0);
        assert_eq!(disk.cursors.get(&2).unwrap().segments, 0);

        // Immediately start a completely different prompt (>= minimum) on the same owner seq 1.
        let p2_blocks = 5usize;
        let p2_segs_count = 4usize;
        let p2_tokens: Vec<u32> = (20_000..20_000 + (p2_blocks * stride) as u32).collect();
        let p2_extra: Vec<Vec<u64>> = vec![Vec::new(); p2_blocks];
        let p2_hot: Vec<u64> = (201..=200 + p2_blocks as u64).collect();
        let p2_segs: Vec<Vec<u8>> = (21..21 + p2_segs_count)
            .map(|k| vec![k as u8; 16])
            .collect();
        disk.start_inner(1, &p2_tokens, &p2_extra, &p2_hot, 0, stride);
        disk.published_with_head_inner(&store, 1, p2_tokens.len(), Some(&p2_segs), None, false);

        // Seq 1 now holds the open p2 cursor; p1's closed cursor must be parked at a synthetic seq.
        assert!(disk.has_open_cursor(1));
        assert_eq!(disk.cursors.get(&1).unwrap().blocks, 0);
        assert_eq!(disk.cursors.get(&1).unwrap().segments, 0);
        let parked_a: Vec<super::SeqId> = disk
            .cursors
            .keys()
            .copied()
            .filter(|&seq| seq >= 0x8000_0000)
            .collect();
        assert_eq!(
            parked_a.len(),
            1,
            "partially drained p1 cursor must be parked"
        );
        let parked_a_seq = parked_a[0];
        assert!(disk.cursors.get(&parked_a_seq).unwrap().closed);
        assert!(disk.owes(parked_a_seq));

        // Hot hashes of the parked p1 cursor must stay protected while draining.
        let mut protected = std::collections::HashSet::new();
        disk.extend_active_cursor_hot_hashes(&mut protected);
        for &h in &p1_hot {
            assert!(
                protected.contains(&h),
                "parked p1 hot hash {h} must be protected"
            );
        }

        // Subsequent bounded closed steps drain p1's remaining 2 KV blocks + 5 segments
        // while p2 (open on seq 1) and peer (open on seq 2) remain completely untouched.
        disk.step_closed_bounded(&mut store, &mut source, 3); // 2 blocks + 1 segment
        assert_eq!(disk.cursors.get(&parked_a_seq).unwrap().blocks, p1_blocks);
        assert_eq!(disk.cursors.get(&parked_a_seq).unwrap().segments, 1);
        assert_eq!(disk.cursors.get(&1).unwrap().blocks, 0);
        assert_eq!(disk.cursors.get(&1).unwrap().segments, 0);
        assert_eq!(disk.cursors.get(&2).unwrap().blocks, 0);
        assert_eq!(disk.cursors.get(&2).unwrap().segments, 0);

        disk.step_closed_bounded(&mut store, &mut source, 3); // 3 segments (1..4)
        assert_eq!(disk.cursors.get(&parked_a_seq).unwrap().segments, 4);

        disk.step_closed_bounded(&mut store, &mut source, 3); // final segment (4..5) + remove
        assert!(
            !disk.cursors.contains_key(&parked_a_seq),
            "drained parked p1 cursor must be removed"
        );
        assert_eq!(disk.cursors.get(&1).unwrap().blocks, 0);
        assert_eq!(disk.cursors.get(&1).unwrap().segments, 0);
        assert_eq!(disk.cursors.get(&2).unwrap().blocks, 0);
        assert_eq!(disk.cursors.get(&2).unwrap().segments, 0);

        // --- Case B: owner replaces partially drained closed cursor with a short prompt < minimum ---
        let p2_cold = disk.cursors.get(&1).unwrap().cold.clone();
        let p2_seg_keys: Vec<ColdCacheKey> = (0..p2_segs_count)
            .map(|k| {
                super::draft_segment_key(
                    disk.fingerprint,
                    &disk.cursors.get(&1).unwrap().draft_chain,
                    &p2_tokens,
                    stride,
                    stride,
                    k,
                )
                .unwrap()
            })
            .collect();
        disk.close(1);

        // Close pass with small budget = 3 copies 3/5 KV blocks, leaving 2 KV blocks + 4 segments.
        disk.step_closed_bounded(&mut store, &mut source, 3);
        assert_eq!(disk.cursors.get(&1).unwrap().blocks, 3);
        assert_eq!(disk.cursors.get(&1).unwrap().segments, 0);

        // Immediately submit a short prompt (< minimum = 8 tokens) on seq 1.
        let short_tokens: Vec<u32> = vec![77, 78, 79, 80];
        let short_extra: Vec<Vec<u64>> = vec![Vec::new()];
        let short_hot: Vec<u64> = vec![777];
        disk.start_inner(1, &short_tokens, &short_extra, &short_hot, 0, stride);

        // Seq 1 has no cursor (< minimum), while p2's closed cursor is parked at a synthetic seq.
        assert!(!disk.cursors.contains_key(&1));
        let parked_b: Vec<super::SeqId> = disk
            .cursors
            .keys()
            .copied()
            .filter(|&seq| seq >= 0x8000_0000)
            .collect();
        assert_eq!(
            parked_b.len(),
            1,
            "partially drained p2 cursor must be parked"
        );
        let parked_b_seq = parked_b[0];
        assert!(disk.cursors.get(&parked_b_seq).unwrap().closed);
        assert!(disk.owes(parked_b_seq));

        // Hot hashes of parked p2 must stay protected; cut/close on owner seq 1 must not disrupt it.
        protected.clear();
        disk.extend_active_cursor_hot_hashes(&mut protected);
        for &h in &p2_hot {
            assert!(
                protected.contains(&h),
                "parked p2 hot hash {h} must be protected"
            );
        }
        disk.cut(1, 0);
        disk.close(1);
        assert!(
            !disk.cursors.get(&parked_b_seq).unwrap().broken,
            "cut/close on owner seq 1 must not break parked cursor"
        );

        // Drain p2's remaining 2 KV blocks + 4 segments via bounded steps.
        disk.step_closed_bounded(&mut store, &mut source, 3); // 2 blocks + 1 segment
        assert_eq!(disk.cursors.get(&parked_b_seq).unwrap().blocks, p2_blocks);
        assert_eq!(disk.cursors.get(&parked_b_seq).unwrap().segments, 1);

        disk.step_closed_bounded(&mut store, &mut source, 3); // final 3 segments + remove
        assert!(
            !disk.cursors.contains_key(&parked_b_seq),
            "drained parked p2 cursor must be removed"
        );
        assert_eq!(
            disk.cursors.get(&2).unwrap().blocks,
            0,
            "open peer seq 2 must remain untouched"
        );
        assert_eq!(
            disk.cursors.get(&2).unwrap().segments,
            0,
            "open peer seq 2 segments must remain untouched"
        );

        // Drained parked cursors must no longer hold hot-hash protection.
        protected.clear();
        disk.extend_active_cursor_hot_hashes(&mut protected);
        for &h in p1_hot.iter().chain(&p2_hot) {
            assert!(
                !protected.contains(&h),
                "drained cursor hot hash {h} must be released"
            );
        }
        for &h in &peer_hot {
            assert!(protected.contains(&h));
        }

        // Flush parker -> manager -> SSD and verify EVERY KV block and draft segment landed.
        assert!(disk.parker.flush(Instant::now() + Duration::from_secs(5)));
        assert!(disk.manager.drain(Duration::from_secs(5)));
        for (idx, key) in p1_cold.iter().enumerate() {
            assert!(
                disk.manager.contains_in(key, ColdGroup::Kv),
                "p1 KV block {idx} must land on SSD"
            );
        }
        for (idx, key) in p1_seg_keys.iter().enumerate() {
            assert!(
                disk.manager.contains_in(key, ColdGroup::HybridDraft),
                "p1 draft segment {idx} must land on SSD"
            );
        }
        for (idx, key) in p2_cold.iter().enumerate() {
            assert!(
                disk.manager.contains_in(key, ColdGroup::Kv),
                "p2 KV block {idx} must land on SSD"
            );
        }
        for (idx, key) in p2_seg_keys.iter().enumerate() {
            assert!(
                disk.manager.contains_in(key, ColdGroup::HybridDraft),
                "p2 draft segment {idx} must land on SSD"
            );
        }

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn step_closed_bounded_and_drain_seq_now_capture_while_read_waiters_active() {
        struct ReadWaiterBlocks {
            bytes_per_block: usize,
            batch_calls: Vec<Vec<usize>>,
        }

        impl ReadWaiterBlocks {
            fn make_block(&self, i: usize) -> Vec<ColdLayerBlock> {
                vec![ColdLayerBlock {
                    keys: vec![(i as u8).wrapping_add(11); self.bytes_per_block],
                    values: Vec::new(),
                }]
            }
        }

        impl Blocks for ReadWaiterBlocks {
            fn begin(&mut self, _: &[u32]) -> bool {
                true
            }

            fn block(&mut self, i: usize, _: u64) -> Option<Vec<ColdLayerBlock>> {
                Some(self.make_block(i))
            }

            fn blocks_batch(&mut self, items: &[(usize, u64)]) -> Vec<Vec<ColdLayerBlock>> {
                self.batch_calls
                    .push(items.iter().map(|&(i, _)| i).collect());
                items.iter().map(|&(i, _)| self.make_block(i)).collect()
            }

            fn block_bytes_hint(&self) -> Option<u64> {
                Some(self.bytes_per_block as u64)
            }

            fn layout(&self, layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
                let first = layers.first()?;
                Some(ColdCacheLayout {
                    block_size: DummyCodec::BLOCK_ROWS as u32,
                    num_layers: layers.len() as u32,
                    num_kv_heads: 1,
                    head_size: 4,
                    cache_dtype: "Float16".to_string(),
                    key_bytes_per_layer: first.keys.len(),
                    value_bytes_per_layer: first.values.len(),
                })
            }
        }

        let dir = temp_dir("step-closed-read-waiters");
        let mut disk = open_unit_disk(&dir, "abcdef0123456789abcdef0123456789");
        let mut store = HybridStateStore::new(DummyCodec::BLOCK_ROWS as u32);

        let blocks_a = 6usize;
        let blocks_b = 4usize;
        let blocks_open = 4usize;
        let toks_a: Vec<u32> = (0..(blocks_a * DummyCodec::BLOCK_ROWS) as u32).collect();
        let toks_b: Vec<u32> = (1000..1000 + (blocks_b * DummyCodec::BLOCK_ROWS) as u32).collect();
        let toks_open: Vec<u32> =
            (2000..2000 + (blocks_open * DummyCodec::BLOCK_ROWS) as u32).collect();
        let extra_a: Vec<Vec<u64>> = vec![Vec::new(); blocks_a];
        let extra_b: Vec<Vec<u64>> = vec![Vec::new(); blocks_b];
        let extra_open: Vec<Vec<u64>> = vec![Vec::new(); blocks_open];
        let hot_a: Vec<u64> = (1..=blocks_a as u64).collect();
        let hot_b: Vec<u64> = (101..=100 + blocks_b as u64).collect();
        let hot_open: Vec<u64> = (201..=200 + blocks_open as u64).collect();

        // Seq 1: closed cursor drained via step_closed_bounded.
        disk.start_inner(1, &toks_a, &extra_a, &hot_a, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 1, toks_a.len(), None, None, false);
        disk.close(1);
        let cold_a = disk.cursors.get(&1).unwrap().cold.clone();

        // Seq 2: closed cursor drained via drain_seq_now (simulating pre-eviction drain).
        disk.start_inner(2, &toks_b, &extra_b, &hot_b, 0, DummyCodec::BLOCK_ROWS);
        disk.published_with_head_inner(&store, 2, toks_b.len(), None, None, false);
        disk.close(2);
        let cold_b = disk.cursors.get(&2).unwrap().cold.clone();

        // Seq 3: open peer cursor (must remain untouched by step_closed_bounded).
        disk.start_inner(
            3,
            &toks_open,
            &extra_open,
            &hot_open,
            0,
            DummyCodec::BLOCK_ROWS,
        );
        disk.published_with_head_inner(&store, 3, toks_open.len(), None, None, false);

        // Hold an active SSD read guard (`has_read_waiters() == true`) without
        // setting `parker.hold`: the parker thread itself must stay paused on
        // `read_waiters > 0` while GPU -> host capture proceeds into host RAM.
        let read_guard = disk.acquire_read_wait();
        assert!(disk.has_read_waiters());
        assert!(
            disk.closed_step_due(),
            "closed_step_due must remain true while peer SSD reads are in flight"
        );

        let mut source = ReadWaiterBlocks {
            bytes_per_block: 32,
            batch_calls: Vec::new(),
        };

        // Bounded step captures seq 1's 6 blocks into host parker queue while read_waiters > 0.
        disk.step_closed_bounded(&mut store, &mut source, 6);
        assert!(
            !disk.cursors.contains_key(&1),
            "closed cursor 1 must drain to host RAM even while has_read_waiters() is true"
        );
        assert_eq!(
            disk.cursors.get(&3).unwrap().blocks,
            0,
            "open peer cursor 3 must remain untouched"
        );

        // Pre-eviction drain_seq_now captures seq 2's 4 blocks while read_waiters > 0.
        assert!(disk.owes_seq(2));
        let drained = disk.drain_seq_now(2, &mut source);
        assert_eq!(drained, blocks_b);
        assert!(!disk.owes_seq(2));
        assert!(!disk.cursors.contains_key(&2));

        // All 10 captured blocks sit in the host parker queue; none written to SSD while read_guard is held.
        assert_eq!(
            disk.parker.lock().item_bytes,
            ((blocks_a + blocks_b) * 32) as u64
        );
        for key in cold_a.iter().chain(&cold_b) {
            assert!(
                !disk.manager.contains_in(key, ColdGroup::Kv),
                "parker must not write to SSD while read_waiters > 0"
            );
        }

        // Release the read guard: parker wakes and flushes every captured block to SSD.
        drop(read_guard);
        assert!(!disk.has_read_waiters());
        assert!(disk.parker.flush(Instant::now() + Duration::from_secs(5)));
        assert!(disk.manager.drain(Duration::from_secs(5)));
        for (idx, key) in cold_a.iter().enumerate() {
            assert!(
                disk.manager.contains_in(key, ColdGroup::Kv),
                "seq 1 block {idx} must land on SSD once read_waiters drops to 0"
            );
        }
        for (idx, key) in cold_b.iter().enumerate() {
            assert!(
                disk.manager.contains_in(key, ColdGroup::Kv),
                "seq 2 block {idx} must land on SSD once read_waiters drops to 0"
            );
        }

        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn park_closed_cursor_enforces_count_and_segment_byte_bounds_fifo_and_releases_segments() {
        // Shared-pin source with 0 available pin slots so `'blocks` leaves all KV
        // blocks owed while `'segments` copies all draft segments.
        struct PinSaturatedBlocks;

        impl Blocks for PinSaturatedBlocks {
            fn begin(&mut self, _: &[u32]) -> bool {
                true
            }

            fn block(&mut self, _: usize, _: u64) -> Option<Vec<ColdLayerBlock>> {
                None
            }

            fn supports_shared_pin(&self) -> bool {
                true
            }

            fn max_pinned_blocks(&self) -> usize {
                0
            }
        }

        let stride = DraftRecordingCodec::BLOCK_ROWS;
        let make_prompt = |id: usize, blocks: usize| {
            let base = (id as u32 + 1) * 10_000;
            let tokens: Vec<u32> = (base..base + (blocks * stride) as u32).collect();
            let extra: Vec<Vec<u64>> = vec![Vec::new(); blocks];
            let hot: Vec<u64> =
                ((id as u64 + 1) * 1_000..((id as u64 + 1) * 1_000) + blocks as u64).collect();
            let segs: Vec<Vec<u8>> = (0..blocks.saturating_sub(1))
                .map(|k| vec![((id * 17 + k) & 0xFF) as u8; 16])
                .collect();
            (tokens, extra, hot, segs)
        };

        // --- Part A: count cap (MAX_PARKED_CLOSED_CURSORS) + FIFO eviction under backpressure ---
        {
            let dir = temp_dir("park-closed-count-cap");
            let seg_hint = 1u64 << 20; // 1 MiB/segment -> 3 MiB/prompt; 8 prompts = 24 MiB <= 32 MiB.
            let (mut disk, _single_calls, _batch_calls) =
                open_draft_unit_disk(&dir, "66778899001122334455aabbccddeeff", Some(seg_hint));
            disk.minimum = stride * 2;
            disk.hold(true);

            let mut store: HybridStateStore<DummyState> = HybridStateStore::new(stride as u32);
            let total_prompts = super::MAX_PARKED_CLOSED_CURSORS + 4;
            let blocks_per = 4usize; // 4 blocks -> 3 segments
            let segs_per = blocks_per - 1;
            let mut prompt_keys: Vec<(Vec<ColdCacheKey>, Vec<ColdCacheKey>)> = Vec::new();

            for id in 0..total_prompts {
                let (tokens, extra, hot, segs) = make_prompt(id, blocks_per);
                disk.start_inner(1, &tokens, &extra, &hot, 0, stride);
                disk.published_with_head_inner(&store, 1, tokens.len(), Some(&segs), None, false);
                let cold = disk.cursors.get(&1).unwrap().cold.clone();
                let seg_keys: Vec<ColdCacheKey> = (0..segs_per)
                    .map(|k| {
                        super::draft_segment_key(
                            disk.fingerprint,
                            &disk.cursors.get(&1).unwrap().draft_chain,
                            &tokens,
                            stride,
                            stride,
                            k,
                        )
                        .unwrap()
                    })
                    .collect();
                prompt_keys.push((cold, seg_keys));
                disk.close(1);

                assert!(
                    disk.parked_cursor_count() <= super::MAX_PARKED_CLOSED_CURSORS,
                    "parked count exceeded cap after prompt {id}"
                );
                assert!(
                    disk.parked_cursor_segment_bytes() <= super::MAX_PARKED_CURSOR_SEGMENT_BYTES,
                    "parked segment bytes exceeded cap after prompt {id}"
                );
            }

            // Submit a short prompt (< minimum) on seq 1 to park the final closed cursor too.
            let short_toks = vec![999_001u32; stride];
            disk.start_inner(1, &short_toks, &[Vec::new()], &[999_001], 0, stride);
            assert!(!disk.cursors.contains_key(&1));
            assert_eq!(disk.parked_cursor_count(), super::MAX_PARKED_CLOSED_CURSORS);
            assert_eq!(
                disk.parked_cursor_segment_bytes(),
                (super::MAX_PARKED_CLOSED_CURSORS as u64) * (segs_per as u64) * seg_hint
            );

            // Verify exact FIFO order: newest MAX_PARKED_CLOSED_CURSORS survived, oldest 4 evicted.
            let expected_start = total_prompts - super::MAX_PARKED_CLOSED_CURSORS;
            let parked_first_keys: Vec<ColdCacheKey> = disk
                .parked_order
                .iter()
                .map(|seq| disk.cursors.get(seq).unwrap().cold[0])
                .collect();
            let expected_first_keys: Vec<ColdCacheKey> = prompt_keys[expected_start..]
                .iter()
                .map(|(cold, _)| cold[0])
                .collect();
            assert_eq!(
                parked_first_keys, expected_first_keys,
                "oldest parked cursors must be evicted FIFO while newest remain intact"
            );

            // Release backpressure and drain all remaining parked cursors cleanly to SSD.
            disk.hold(false);
            let mut source = FixedBlocks {
                bytes_per_block: 32,
            };
            disk.step_now(&mut store, &mut source);
            assert_eq!(disk.parked_cursor_count(), 0);
            assert_eq!(disk.parked_cursor_segment_bytes(), 0);
            assert!(disk.parker.flush(Instant::now() + Duration::from_secs(5)));
            assert!(disk.manager.drain(Duration::from_secs(5)));

            for (id, (cold, seg_keys)) in prompt_keys.iter().enumerate() {
                let should_land = id >= expected_start;
                for (b, key) in cold.iter().enumerate() {
                    assert_eq!(
                        disk.manager.contains_in(key, ColdGroup::Kv),
                        should_land,
                        "prompt {id} KV block {b} landed={should_land} mismatch"
                    );
                }
                for (s, key) in seg_keys.iter().enumerate() {
                    assert_eq!(
                        disk.manager.contains_in(key, ColdGroup::HybridDraft),
                        should_land,
                        "prompt {id} draft segment {s} landed={should_land} mismatch"
                    );
                }
            }

            drop(disk);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // --- Part B: byte cap (MAX_PARKED_CURSOR_SEGMENT_BYTES) + oversized cursor stripping ---
        {
            let dir = temp_dir("park-closed-byte-cap");
            let seg_hint = 4u64 << 20; // 4 MiB/segment -> 3 segments = 12 MiB/prompt; max 2 fit in 32 MiB.
            let (mut disk, _single_calls, _batch_calls) =
                open_draft_unit_disk(&dir, "77889900112233445566aabbccddeeff", Some(seg_hint));
            disk.minimum = stride * 2;
            disk.hold(true);

            let mut store: HybridStateStore<DummyState> = HybridStateStore::new(stride as u32);
            let mut prompt_colds: Vec<ColdCacheKey> = Vec::new();

            for id in 0..5usize {
                let (tokens, extra, hot, segs) = make_prompt(100 + id, 4); // 3 segments = 12 MiB
                disk.start_inner(1, &tokens, &extra, &hot, 0, stride);
                disk.published_with_head_inner(&store, 1, tokens.len(), Some(&segs), None, false);
                prompt_colds.push(disk.cursors.get(&1).unwrap().cold[0]);
                disk.close(1);
                assert!(disk.parked_cursor_count() <= 2);
                assert!(
                    disk.parked_cursor_segment_bytes() <= super::MAX_PARKED_CURSOR_SEGMENT_BYTES
                );
            }

            // Park prompt #4 by starting an oversized prompt (10 blocks -> 9 segments = 36 MiB > 32 MiB).
            let (big_tokens, big_extra, big_hot, big_segs) = make_prompt(200, 10);
            disk.start_inner(1, &big_tokens, &big_extra, &big_hot, 0, stride);
            disk.published_with_head_inner(
                &store,
                1,
                big_tokens.len(),
                Some(&big_segs),
                None,
                false,
            );
            let big_cold = disk.cursors.get(&1).unwrap().cold.clone();
            assert_eq!(disk.parked_cursor_count(), 2);
            assert_eq!(disk.parked_cursor_segment_bytes(), 24 << 20);
            let survived_colds: Vec<ColdCacheKey> = disk
                .parked_order
                .iter()
                .map(|seq| disk.cursors.get(seq).unwrap().cold[0])
                .collect();
            assert_eq!(survived_colds, vec![prompt_colds[3], prompt_colds[4]]);

            // Closing and parking the 36 MiB cursor strips its pending segments while keeping its KV blocks.
            disk.close(1);
            let (big_seg_only_tokens, big_seg_only_extra, big_seg_only_hot, big_seg_only_segs) =
                make_prompt(201, 10);
            disk.start_inner(
                1,
                &big_seg_only_tokens,
                &big_seg_only_extra,
                &big_seg_only_hot,
                0,
                stride,
            );
            disk.published_with_head_inner(
                &store,
                1,
                big_seg_only_tokens.len(),
                Some(&big_seg_only_segs),
                None,
                false,
            );
            assert_eq!(disk.parked_cursor_count(), 3);
            assert_eq!(
                disk.parked_cursor_segment_bytes(),
                24 << 20,
                "oversized cursor must have its pending segments stripped before parking"
            );
            let big_parked_seq = *disk.parked_order.back().unwrap();
            let big_parked = disk.cursors.get(&big_parked_seq).unwrap();
            assert!(big_parked.pending.is_empty());
            assert_eq!(big_parked.cold, big_cold);

            // An oversized cursor that ONLY owes segments (0 remaining KV blocks) is dropped cleanly.
            disk.cursors.get_mut(&1).unwrap().blocks = 10;
            disk.close(1);
            let short_toks = vec![888_001u32; stride];
            disk.start_inner(1, &short_toks, &[Vec::new()], &[888_001], 0, stride);
            assert_eq!(
                disk.parked_cursor_count(),
                3,
                "oversized segment-only cursor must be dropped rather than parked"
            );
            assert_eq!(disk.parked_cursor_segment_bytes(), 24 << 20);

            // Release backpressure and verify remaining parked cursors drain cleanly.
            disk.hold(false);
            let mut source = FixedBlocks {
                bytes_per_block: 32,
            };
            disk.step_now(&mut store, &mut source);
            assert_eq!(disk.parked_cursor_count(), 0);
            assert_eq!(disk.parked_cursor_segment_bytes(), 0);
            assert!(disk.parker.flush(Instant::now() + Duration::from_secs(5)));
            assert!(disk.manager.drain(Duration::from_secs(5)));
            for key in &big_cold {
                assert!(
                    disk.manager.contains_in(key, ColdGroup::Kv),
                    "stripped oversized cursor must still drain its KV block chain"
                );
            }

            drop(disk);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // --- Part C: completed segments on a closed cursor immediately drop `pending` while KV blocks remain ---
        {
            let dir = temp_dir("park-closed-release-segments");
            let seg_hint = 4u64 << 20;
            let (mut disk, _single_calls, _batch_calls) =
                open_draft_unit_disk(&dir, "88990011223344556677aabbccddeeff", Some(seg_hint));
            disk.minimum = stride * 2;
            disk.hold(true);

            let mut store: HybridStateStore<DummyState> = HybridStateStore::new(stride as u32);
            let (tokens, extra, hot, segs) = make_prompt(300, 4); // 4 KV blocks + 3 draft segments
            disk.start_inner(1, &tokens, &extra, &hot, 0, stride);
            disk.published_with_head_inner(&store, 1, tokens.len(), Some(&segs), None, false);
            let cold = disk.cursors.get(&1).unwrap().cold.clone();
            let seg_keys: Vec<ColdCacheKey> = (0..3)
                .map(|k| {
                    super::draft_segment_key(
                        disk.fingerprint,
                        &disk.cursors.get(&1).unwrap().draft_chain,
                        &tokens,
                        stride,
                        stride,
                        k,
                    )
                    .unwrap()
                })
                .collect();
            disk.close(1);
            // Park via short prompt on seq 1.
            disk.start_inner(
                1,
                &vec![777_001u32; stride],
                &[Vec::new()],
                &[777_001],
                0,
                stride,
            );
            assert_eq!(disk.parked_cursor_count(), 1);
            assert_eq!(disk.parked_cursor_segment_bytes(), 3 * seg_hint);
            assert_eq!(disk.retained_cursor_segments().count(), 3);
            let parked_seq = *disk.parked_order.front().unwrap();

            // Copy all 3 segments while KV blocks cannot be pinned (0 KV blocks copied).
            let mut saturated = PinSaturatedBlocks;
            let copied = disk.top_up_inner(parked_seq, &mut saturated, false, true, None);
            assert_eq!(copied, 3);

            // Cursor stays parked for its 4 KV blocks, but `pending` is dropped and bytes == 0.
            assert_eq!(disk.parked_cursor_count(), 1);
            let parked = disk.cursors.get(&parked_seq).unwrap();
            assert_eq!(parked.blocks, 0);
            assert!(
                parked.pending.is_empty(),
                "completed segments on closed cursor must drop pending vec immediately"
            );
            assert_eq!(parked.segments, 0);
            assert_eq!(disk.parked_cursor_segment_bytes(), 0);
            assert_eq!(disk.retained_cursor_segments().count(), 0);

            // Now drain the remaining 4 KV blocks cleanly once backpressure lifts.
            disk.hold(false);
            let mut source = FixedBlocks {
                bytes_per_block: 32,
            };
            disk.step_now(&mut store, &mut source);
            assert_eq!(disk.parked_cursor_count(), 0);
            assert!(disk.parker.flush(Instant::now() + Duration::from_secs(5)));
            assert!(disk.manager.drain(Duration::from_secs(5)));
            for key in &cold {
                assert!(disk.manager.contains_in(key, ColdGroup::Kv));
            }
            for key in &seg_keys {
                assert!(disk.manager.contains_in(key, ColdGroup::HybridDraft));
            }

            drop(disk);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // --- Part D: fallback estimate when codec omits segment_bytes_hint ---
        {
            let dir = temp_dir("park-closed-fallback-estimate");
            let (mut disk, _single_calls, _batch_calls) =
                open_draft_unit_disk(&dir, "99001122334455667788aabbccddeeff", None);
            disk.minimum = stride * 2;
            disk.hold(true);

            let store: HybridStateStore<DummyState> = HybridStateStore::new(stride as u32);
            let (tokens, extra, hot, segs) = make_prompt(400, 4); // 3 segments
            disk.start_inner(1, &tokens, &extra, &hot, 0, stride);
            disk.published_with_head_inner(&store, 1, tokens.len(), Some(&segs), None, false);
            disk.close(1);
            disk.start_inner(
                1,
                &vec![666_001u32; stride],
                &[Vec::new()],
                &[666_001],
                0,
                stride,
            );
            assert_eq!(disk.parked_cursor_count(), 1);
            assert_eq!(
                disk.parked_cursor_segment_bytes(),
                3 * super::DEFAULT_SEGMENT_BYTES_ESTIMATE
            );

            disk.hold(false);
            drop(disk);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
