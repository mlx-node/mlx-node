//! Shared governor-driven SSD state-disk engine (`StateDiskEngine<C>`) and
//! model-neutral state-store disk primitives (`Tick`, `HeldTier`, `adopt_states`,
//! `WriteBehind`, `label_of`, `lineage_keys`, `ReadWait`, `ChainCursor`).
//!
//! Shared by Pattern A families (`qwen3_5/dflash2_state` and `inkling2/state_disk`)
//! and used by `engine/hybrid_scheduler.rs` without depending on any model family.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::any::Any;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_paged_attn::{
    BlockAllocator, ColdCacheFingerprint, ColdCacheKey, ColdGroup, ColdKeyHold, ColdStateLabel,
    ColdStateLayout, ColdStateObject, ColdStateRelabel, EnqueueRefused, FileIdentity, Landed,
    LayerKVPool, MakeRoom, RemoveIdentityOutcome, StateRelabelLanded, state_object_bytes,
};

use crate::disk_tier::DiskTier;
use crate::disk_tier::store::{
    DiskCopy, Entry, EntryId, HybridStateStore, Lineage, PART_PAGE_ROWS, StateBytes, StateClass,
};
use crate::transformer::paged_kv_cache_adapter::{
    ColdContextBacking, ColdTierContext, PagedKVCacheAdapter,
};

/// Cloned handles to a paged adapter's KV pool and block allocator so
/// [`StateDiskEngine`] can capture blocks without holding a borrow of the
/// enclosing model or adapter.
pub(crate) struct KvPoolHandle {
    pub(crate) pool: Arc<LayerKVPool>,
    pub(crate) allocator: Arc<Mutex<BlockAllocator>>,
}

impl KvPoolHandle {
    pub(crate) fn from_adapter(adapter: &PagedKVCacheAdapter) -> Self {
        Self {
            pool: Arc::clone(adapter.layer_kv_pool()),
            allocator: Arc::clone(adapter.allocator()),
        }
    }
}

/// What a tick of the state tier does (Splash `Engine::tick`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tick {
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
pub(crate) struct HeldTier(Box<dyn Any>);

impl HeldTier {
    pub(crate) fn new<T: 'static>(value: T) -> Self {
        Self(Box::new(value))
    }

    pub(crate) fn downcast<T: 'static>(self) -> Option<T> {
        self.0.downcast::<T>().ok().map(|boxed| *boxed)
    }
}

/// The state write in flight (Splash `StateCache::pending_`).
pub(crate) struct PendingWrite {
    pub(crate) id: EntryId,
    pub(crate) key: ColdCacheKey,
    /// Eviction hold pinning this entry's KV chain (plus optional part-page
    /// fragment) and state key across the in-flight state blob write.
    pub(crate) _hold: Option<ColdKeyHold>,
}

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
const MAX_RELABEL_RETRIES: u8 = 3;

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

/// A disk state's chain on its way to the tier (Splash
/// `Cache::PersistCursor`): taken once, walked from the first block whose
/// copy has not landed.
pub(crate) struct ChainCursor {
    pub(crate) id: EntryId,
    /// The chain's KV objects, in block order.
    pub(crate) keys: Vec<ColdCacheKey>,
    /// Every block below it is on the tier.
    pub(crate) landed: usize,
    pub(crate) in_flight: HashSet<ColdCacheKey>,
    pub(crate) room: MakeRoom,
    /// Eviction hold pinning the anchor's full KV chain (plus optional
    /// part-page fragment) and state blob until the chain finishes or is
    /// aborted/dropped.
    pub(crate) _hold: Option<ColdKeyHold>,
}

/// A parked restore whose state read waits for the staging buffer; while
/// one lives, new state writes yield to reads (reads before writes, Splash
/// `SlotFile`).
pub(crate) struct ReadWait(Arc<AtomicU32>);

impl Drop for ReadWait {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// What a reclaim of one state did (Splash `StateEviction`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reclaimed {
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

/// Result of [`StateDiskEngine::reclaim`], including whether state marks must
/// be resynced and whether a state offload was started or failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReclaimStep {
    pub(crate) outcome: Reclaimed,
    pub(crate) resync: bool,
    pub(crate) staged: bool,
    pub(crate) encode_or_enqueue_failed: bool,
}

/// What [`StateDiskEngine::stage`] did with a write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Staged {
    Started,
    /// The staging buffer or writer queue is busy: nothing changed.
    Busy,
    /// No write: the tier is closed or the state does not encode.
    Refused,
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

/// What one `chain_step` did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChainStep {
    pub(crate) enqueued: usize,
    /// The chain is on the tier whole: its mark went.
    pub(crate) landed_all: bool,
    /// The point failed: its state's disk copy went.
    pub(crate) failed: bool,
}

/// Extended counters returned by [`StateDiskEngine::chain_step`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EngineChainStep {
    pub(crate) step: ChainStep,
    pub(crate) invalidations: u64,
    pub(crate) offload_failures: u64,
    /// Transient stat/I/O verification error prevented settling the chain,
    /// while keeping the committed disk copy intact with `chain_owed = true`.
    pub(crate) deferred_unverified: bool,
    /// Entry ID whose chain failed (`lost || failed`) during this step, even when
    /// `self.chain` was `None` before the call.
    pub(crate) failed_id: Option<EntryId>,
}

/// Counters and flags returned by [`StateDiskEngine::poll_offload`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PollOutcome {
    pub(crate) landed: bool,
    pub(crate) state_landed_ok: u64,
    pub(crate) offload_failures: u64,
    pub(crate) resync: bool,
    /// Entry ID whose in-flight state blob write failed during this poll.
    pub(crate) state_failed_id: Option<EntryId>,
    /// Entry ID whose in-flight KV chain block failed during this poll.
    pub(crate) chain_failed_id: Option<EntryId>,
}

/// Combined outcome returned by [`StateDiskEngine::tick`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EngineTickOutcome {
    pub(crate) progressed: bool,
    pub(crate) resync: bool,
    pub(crate) chain_enqueued: usize,
    pub(crate) state_landed_ok: u64,
    pub(crate) invalidations: u64,
    pub(crate) offload_failures: u64,
    /// Entry ID whose in-flight state blob write failed during this tick.
    pub(crate) state_failed_id: Option<EntryId>,
    /// Entry IDs whose KV chain failed during this tick (up to one per poll/chain sub-step).
    pub(crate) chain_failed_ids: [Option<EntryId>; 3],
}

impl EngineTickOutcome {
    fn record_chain_failed(&mut self, id: Option<EntryId>) {
        let Some(id) = id else {
            return;
        };
        if self.chain_failed_ids.contains(&Some(id)) {
            return;
        }
        if let Some(slot) = self.chain_failed_ids.iter_mut().find(|s| s.is_none()) {
            *slot = Some(id);
        }
    }
}

/// What `persist` did with a point (Splash `PersistStatus`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PersistStatus {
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
pub(crate) struct PersistStep {
    pub(crate) status: PersistStatus,
    pub(crate) staged: bool,
    pub(crate) resync: bool,
    pub(crate) chain_enqueued: usize,
    pub(crate) invalidations: u64,
    pub(crate) offload_failures: u64,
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
pub(crate) fn lineage_keys(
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
pub(crate) fn part_page_keys(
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
pub(crate) fn chain_keys<S>(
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

pub(crate) fn label_of<S>(entry: &Entry<S>) -> ColdStateLabel {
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
pub(crate) fn adopt_states_on<S: StateBytes>(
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
pub(crate) fn instant_at(deadline_ms: f64) -> Instant {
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
pub(crate) fn state_context(tier: &DiskTier) -> ColdTierContext {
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
pub(crate) fn copy_demand_bytes(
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

/// Per-model state encoding, key derivation, and adoption metadata for
/// [`StateDiskEngine`].
pub(crate) trait StateDiskCodec {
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
pub(crate) struct StateDiskEngine<C: StateDiskCodec> {
    pub(crate) tier: Arc<DiskTier>,
    pub(crate) spans: Vec<u64>,
    pub(crate) geometry: String,
    pub(crate) block_bytes: u64,
    pub(crate) codec: C,
    /// `None` while the write in flight holds it.
    pub(crate) staging: Option<Vec<u8>>,
    pub(crate) landed_tx: Sender<Landed>,
    pub(crate) landed_rx: Receiver<Landed>,
    /// Dedicated channel for off-thread `ColdCacheManager::enqueue_state_relabel`
    /// completions (kept separate from `landed_tx` so relabels do not borrow
    /// `self.staging`).
    relabel_tx: Sender<StateRelabelLanded>,
    relabel_rx: Receiver<StateRelabelLanded>,
    /// The state write in flight (Splash `StateCache::pending_`).
    pub(crate) pending: Option<PendingWrite>,
    /// Replacement hold/flag for an in-flight in-place SSD overwrite of an
    /// already-committed durable SSD anchor (kept beside `pending` so external
    /// callers constructing [`PendingWrite`] remain untouched).
    pending_replacement: Option<PendingReplacement>,
    /// In-flight off-thread checkpoint->ordinary SSD label relabel.
    pending_relabel: Option<PendingRelabel>,
    /// Entries promoted from `Checkpoint` to `Ordinary` whose SSD file still
    /// needs an off-thread `checkpoint: false` relabel once its initial write
    /// lands and the 1-slot state lane is free.
    relabel_wanted: VecDeque<EntryId>,
    /// Bounded retry state `(failed_attempts, retry_after)` for entries whose
    /// relabel failed recoverably (e.g. transient source I/O or insufficient
    /// space/quota) while keeping the committed SSD fallback copy intact.
    relabel_retries: HashMap<EntryId, (u8, Instant)>,
    /// Backoff deadlines for entries whose SSD live-verification hit a
    /// transient filesystem/stat error (`!outcome.unverified.is_empty()`), so
    /// unrelated healthy anchors are not stalled and idle wakeups retry once
    /// the backoff expires.
    verify_backoff: HashMap<EntryId, Instant>,
    /// Deferred identity-checked cleanups `(failed_attempts, retry_after)` for
    /// discarded relabels whose committed file could not be unlinked
    /// immediately due to a transient OS error (e.g. `PermissionDenied`/`EBUSY`).
    pending_discard_cleanups: HashMap<(ColdCacheKey, FileIdentity), (u8, Instant)>,
    /// True if any deferred discarded-relabel cleanup exhausted
    /// [`MAX_RELABEL_RETRIES`] or queue capacity without confirming removal, so
    /// `close_cache` never falsely reports a clean close.
    discard_cleanup_exhausted: bool,
    /// Backoff applied between recoverable relabel and transient verification
    /// retries.
    relabel_retry_backoff: Duration,
    /// Optional entry ID whose store entry stays indexed on state-write failure even when its RAM
    /// copy was dropped (used for in-place SSD upgrades with a durable fallback copy to restore).
    pub(crate) preserve_entry_on_state_failure: Option<EntryId>,
    /// The chain the tier copies under a disk state (Splash
    /// `Cache::persisting_`).
    pub(crate) chain: Option<ChainCursor>,
    /// Parked restores whose state read waits for the staging buffer.
    pub(crate) read_waiters: Arc<AtomicU32>,
    /// The state writes that landed, in landing order.
    #[cfg(test)]
    pub(crate) landed_states: Vec<ColdCacheKey>,
}

impl<C: StateDiskCodec> StateDiskEngine<C> {
    pub(crate) fn new(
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
            read_waiters: Arc::new(AtomicU32::new(0)),
            #[cfg(test)]
            landed_states: Vec::new(),
        })
    }

    /// The writer wakes `model`'s thread after each tracked landing, so an
    /// idle model moves its owed chain with no request (Splash
    /// `Engine::tick` → `pollTransfers` → `signalResourceProgress`).
    pub(crate) fn wake_model_on_landing(&self, model: u64) {
        if model == 0 {
            return;
        }
        self.tier.manager.set_landing_wake(Some(Arc::new(move || {
            crate::engine::governor::monitor::wake(model);
        })));
    }

    /// The tier takes writes while open.
    pub(crate) fn writable(&self) -> bool {
        self.tier.is_open()
    }

    /// A state write or off-thread relabel is in flight on the 1-slot state
    /// lane (Splash `StateCache::writing`).
    pub(crate) fn writing(&self) -> bool {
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
    pub(crate) fn has_pending_relabel(&self, id: EntryId) -> bool {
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
    pub(crate) fn has_pending_relabels(&self) -> bool {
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
    pub(crate) fn next_relabel_retry_at(&self) -> Option<Instant> {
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
    pub(crate) fn has_verify_backoff(&self, id: EntryId) -> bool {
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
    pub(crate) fn next_verify_retry_at(
        &self,
        store: &HybridStateStore<C::State>,
    ) -> Option<Instant> {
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
    pub(crate) fn has_pending_discard_cleanups(&self) -> bool {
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
    pub(crate) fn next_discard_cleanup_retry_at(&self) -> Option<Instant> {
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
    pub(crate) fn next_retry_at(&self, store: &HybridStateStore<C::State>) -> Option<Instant> {
        let relabel = (!self.writing())
            .then(|| self.next_relabel_retry_at())
            .flatten();
        let verify = self.next_verify_retry_at(store);
        let discard = self.next_discard_cleanup_retry_at();
        [relabel, verify, discard].into_iter().flatten().min()
    }

    #[cfg(test)]
    pub(crate) fn set_relabel_retry_backoff_for_test(&mut self, backoff: Duration) {
        self.relabel_retry_backoff = backoff;
    }

    /// Schedules an off-thread SSD header relabel (`checkpoint: false`) for a
    /// `StateClass::Checkpoint` promoted to `StateClass::Ordinary` while it
    /// already has a landed or in-flight disk copy on a persistent tier.
    pub(crate) fn promote_disk_checkpoint(
        &mut self,
        store: &HybridStateStore<C::State>,
        id: EntryId,
    ) {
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
    pub(crate) fn step_relabel(&mut self, store: &HybridStateStore<C::State>) {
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

    pub(crate) fn staging_free(&self) -> bool {
        self.staging.is_some()
    }

    /// Registers a parked restore whose state read waits for the staging buffer.
    pub(crate) fn acquire_read_wait(&self) -> ReadWait {
        self.read_waiters.fetch_add(1, Ordering::AcqRel);
        ReadWait(Arc::clone(&self.read_waiters))
    }

    pub(crate) fn has_read_waiters(&self) -> bool {
        self.read_waiters.load(Ordering::Acquire) > 0
    }

    #[cfg(test)]
    pub(crate) fn read_waiters(&self) -> u32 {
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
    pub(crate) fn layout(&self, depth: usize) -> Option<ColdStateLayout> {
        Some(ColdStateLayout {
            boundary_tokens: u32::try_from(depth).ok()?,
            spans: self.spans.clone(),
            geometry: self.geometry.clone(),
        })
    }

    /// The key of `entry`'s state object.
    pub(crate) fn state_key(&self, entry: &Entry<C::State>) -> Option<ColdCacheKey> {
        self.codec.state_key(&self.tier, entry)
    }

    /// The KV block chain keys for `entry`.
    #[allow(dead_code)]
    pub(crate) fn kv_chain_keys(&self, entry: &Entry<C::State>) -> Vec<ColdCacheKey> {
        chain_keys(ColdGroup::Kv, self.tier.kv_fingerprint, entry)
    }

    /// Every block of `entry`'s chain is on the tier.
    pub(crate) fn chain_on_disk(&self, entry: &Entry<C::State>) -> bool {
        missing_blocks(&self.tier, entry) == 0
    }

    /// Every KV object backing `entry` (its whole-block chain plus its
    /// part-page fragment, if any) is on the tier.
    pub(crate) fn kv_objects_on_disk(&self, entry: &Entry<C::State>) -> bool {
        missing_keys(&self.tier, &kv_object_keys(&self.tier, entry)) == 0
    }

    fn new_chain_cursor(
        &self,
        id: EntryId,
        entry: &Entry<C::State>,
        state_key: ColdCacheKey,
        room: MakeRoom,
    ) -> ChainCursor {
        let keys = chain_keys(ColdGroup::Kv, self.tier.kv_fingerprint, entry);
        let hold = self
            .tier
            .manager
            .hold_keys(anchor_hold_keys(&self.tier, entry, state_key));
        ChainCursor {
            id,
            keys,
            landed: 0,
            in_flight: HashSet::new(),
            room,
            _hold: Some(hold),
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
    pub(crate) fn touch_entry(&self, store: &HybridStateStore<C::State>, id: EntryId) {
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
    pub(crate) fn point_fits(&self, entry: &Entry<C::State>, room: MakeRoom) -> bool {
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
    pub(crate) fn stage(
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

    #[cfg(test)]
    pub(crate) fn has_pending_replacement(&self) -> bool {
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
    pub(crate) fn poll_offload(&mut self, store: &mut HybridStateStore<C::State>) -> PollOutcome {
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
            out.resync = true;
        }
        while let Ok(landing) = self.landed_rx.try_recv() {
            out.landed = true;
            let (key, ok, payload) = match landing {
                Landed::State { key, ok, payload } => (key, ok, payload),
                Landed::Block { key, ok } => {
                    let Some(id) = self
                        .chain
                        .as_mut()
                        .and_then(|cursor| cursor.in_flight.remove(&key).then_some(cursor.id))
                    else {
                        continue;
                    };
                    if ok {
                        continue;
                    }
                    out.offload_failures += 1;
                    self.verify_backoff.remove(&id);
                    drop_disk_copy(store, &self.tier, id);
                    self.chain = None;
                    out.chain_failed_id = Some(id);
                    out.resync = true;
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
                #[cfg(test)]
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
    pub(crate) fn chain_step(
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
            // only on a persistent tier.
            let room = if entry.ram().is_none() || self.tier.persistent {
                MakeRoom::Evict
            } else {
                MakeRoom::Refuse
            };
            self.chain = Some(self.new_chain_cursor(id, entry, copy.key, room));
        } else if let Some(cursor) = self.chain.as_mut()
            && cursor._hold.is_none()
        {
            cursor._hold = Some(
                self.tier
                    .manager
                    .hold_keys(anchor_hold_keys(&self.tier, entry, copy.key)),
            );
        }
        let manager = &self.tier.manager;
        let gone = copy.landed && !manager.contains_in(&copy.key, ColdGroup::DFlash2State);
        let mut lost = gone;
        let mut failed = false;
        let mut missing = false;
        let mut in_flight = false;
        let mut touched_chain = false;
        let mut saw_present = false;
        if let Some(cursor) = self.chain.as_mut().filter(|_| !gone) {
            let block_size = entry.block_size() as usize;
            let mut from = cursor.landed;
            'walk: loop {
                for index in from..cursor.keys.len() {
                    let key = cursor.keys[index];
                    if cursor.in_flight.contains(&key) {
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
                    match manager.capture_and_enqueue_tracked(
                        pool,
                        &block,
                        key,
                        self.tier.kv_fingerprint,
                        tokens,
                        deadline,
                        cursor.room,
                        self.landed_tx.clone(),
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
    pub(crate) fn tick(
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
        out.record_chain_failed(first.chain_failed_id);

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
                out.record_chain_failed(second.chain_failed_id);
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
        let Some(entry) = self
            .chain
            .as_ref()
            .filter(|cursor| !cursor.in_flight.is_empty())
            .and_then(|cursor| store.get(cursor.id))
            .filter(|entry| entry.ram().is_none())
        else {
            return 0;
        };
        adapter
            .and_then(|adapter| adapter.freed_by_marks(&[entry.mark()]).first().copied())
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
    pub(crate) fn persist(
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
            self.chain = Some(self.new_chain_cursor(id, entry, copy.key, room));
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
    pub(crate) fn await_landing(&self, deadline: Instant) -> bool {
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        if self.pending_relabel.is_some() {
            if let Ok(landing) = self.relabel_rx.try_recv() {
                let _ = self.relabel_tx.send(landing);
                return true;
            }
            if self.pending.is_none() && self.chain.is_none() {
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
    pub(crate) fn read_into_staging<R>(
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
    pub(crate) fn adopt_all(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        part_pages: bool,
    ) -> u64 {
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
        if self.chain.as_ref().is_some_and(|cursor| cursor.id == id) {
            self.chain = None;
        }
        if let Some(copy) = store.get(id).and_then(|entry| entry.disk().copied())
            && copy.landed
        {
            self.tier.manager.remove(&copy.key);
        }
        store.remove(id)
    }

    /// Splash `StateCache::discardState`: a state with a RAM copy loses only
    /// its disk copy, any other goes. Returns `true` when the entry existed.
    pub(crate) fn discard_state(
        &mut self,
        store: &mut HybridStateStore<C::State>,
        id: EntryId,
    ) -> bool {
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
        if self.chain.as_ref().is_some_and(|cursor| cursor.id == id) {
            self.chain = None;
        }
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
}

// ---------------------------------------------------------------------------
// Governor-clocked write-behind scheduler (Splash `WriteBehind`).
// ---------------------------------------------------------------------------

/// Splash `WriteBehind::kDelayMilliseconds`.
pub(crate) const DELAY_SECONDS: f64 = 10.0;

/// Splash `WriteBehind::kMinimumTokens`: a shorter point recomputes faster
/// than its state writes.
#[cfg(not(test))]
pub(crate) const MINIMUM_TOKENS: u32 = 2048;
#[cfg(test)]
pub(crate) const MINIMUM_TOKENS: u32 = 32;

/// Splash `WriteBehindSnapshot`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WriteBehindSnapshot {
    pub(crate) waiting: u32,
    pub(crate) durable: u64,
    pub(crate) unneeded: u64,
    pub(crate) refused: u64,
}

/// Why the last step stopped before the points due (Splash
/// `WriteBehind::Stop`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Stop {
    #[default]
    None,
    ClaimWaiting,
    Covered,
    /// The first point due and not in use waits for a landing.
    Stalled,
}

#[derive(Clone, Copy, Debug)]
struct Point {
    id: EntryId,
    due: f64,
    head: bool,
}

#[derive(Default)]
pub(crate) struct WriteBehind {
    waiting: VecDeque<Point>,
    stopped: Stop,
    /// Copies are made, as last asked.
    copying: bool,
    /// The demand the last step was asked with.
    demand_bytes: u64,
    counters: WriteBehindSnapshot,
}

impl WriteBehind {
    pub(crate) fn new(persistent: bool) -> Self {
        Self {
            copying: persistent,
            ..Self::default()
        }
    }

    pub(crate) fn snapshot(&self) -> WriteBehindSnapshot {
        WriteBehindSnapshot {
            waiting: u32::try_from(self.waiting.len()).unwrap_or(u32::MAX),
            ..self.counters
        }
    }

    #[cfg(test)]
    pub(crate) fn stopped(&self) -> Stop {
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
    pub(crate) fn next_wakeup<S: StateBytes>(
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
    pub(crate) fn record_published<S: StateBytes>(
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
    pub(crate) fn step<Ctx>(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk_tier::{CacheDisk, DiskTierOptions, PersistentIdentity, open_disk_tier};
    use mlx_paged_attn::{ColdCacheFingerprint, PagedAttentionConfig};

    #[derive(Clone)]
    struct DummyState(u64);

    impl StateBytes for DummyState {
        fn state_bytes(&self) -> u64 {
            self.0
        }
    }

    struct DummyCodec;

    impl StateDiskCodec for DummyCodec {
        type State = DummyState;
        type EncodeCtx<'a> = ();

        fn encode_into(
            &self,
            _ctx: (),
            _spans: &[u64],
            _entry: &Entry<DummyState>,
            _state: &DummyState,
            into: &mut [u8],
        ) -> Option<u32> {
            into.fill(0x5A);
            Some(0)
        }

        fn adopt_copy(&self, spans: &[u64], _label: &ColdStateLabel) -> Option<(u64, u32)> {
            Some((spans.iter().sum(), 0))
        }
    }

    #[test]
    fn persist_head_survives_superseding_ordinary_turn() {
        let temp_root =
            std::env::temp_dir().join(format!("state-disk-head-persist-{}", uuid::Uuid::new_v4()));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let fp = ColdCacheFingerprint::from_components([b"dummy-head-persist".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let tier = open_disk_tier(&opts, id_fn, 64).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![64],
            "dummy:v1".to_string(),
            64,
            DummyCodec,
        )
        .expect("engine");
        let mut store = HybridStateStore::<DummyState>::new(16);

        // Insert a short persistent head (16 tokens < MINIMUM_TOKENS = 32), a regular superseded
        // turn (32 tokens), and a deeper turn (48 tokens) extending the same conversation.
        let tokens: Vec<u32> = (100u32..148u32).collect();
        let head_id = store
            .insert(
                Lineage::text(&tokens[..16], 0),
                DummyState(64),
                StateClass::Ordinary,
            )
            .expect("insert head")
            .id;
        let mid_id = store
            .insert(
                Lineage::text(&tokens[..32], 0),
                DummyState(64),
                StateClass::Ordinary,
            )
            .expect("insert mid")
            .id;
        let tip_id = store
            .insert(
                Lineage::text(&tokens[..48], 0),
                DummyState(64),
                StateClass::Ordinary,
            )
            .expect("insert tip")
            .id;
        assert!(
            store.superseded(head_id),
            "head_id is superseded by deeper turns"
        );
        assert!(store.superseded(mid_id), "mid_id is superseded by tip_id");
        assert!(!store.superseded(tip_id), "tip_id is newest");

        // 1. WriteBehind queues a persistent head even below MINIMUM_TOKENS, and upgrades an
        //    existing queued point's head flag when re-published with `head = true`.
        let mut wb = WriteBehind::new(true);
        wb.record_published(&store, true, true, head_id, 16, 0.0, false);
        assert_eq!(
            wb.snapshot().waiting,
            0,
            "non-head below MINIMUM_TOKENS is skipped"
        );
        wb.record_published(&store, true, true, head_id, 16, 0.0, true);
        assert_eq!(
            wb.snapshot().waiting,
            1,
            "persistent head below MINIMUM_TOKENS is queued"
        );
        wb.record_published(&store, true, true, mid_id, 32, 0.0, false);
        wb.record_published(&store, true, true, tip_id, 48, 0.0, false);
        assert_eq!(wb.snapshot().waiting, 3);

        // 2. Directly verify `StateDiskEngine::persist(..., head)`:
        //    - non-head superseded `mid_id` returns `Unneeded` without writing.
        //    - persistent head `head_id` returns `Started` (persists despite `superseded`).
        let mid_res = engine.persist(&mut store, None, mid_id, false, ());
        assert_eq!(mid_res.status, PersistStatus::Unneeded);
        assert!(store.get(mid_id).unwrap().disk().is_none());

        let head_res = engine.persist(&mut store, None, head_id, true, ());
        assert_eq!(
            head_res.status,
            PersistStatus::Started,
            "persistent head must persist even when superseded"
        );
        assert!(store.get(head_id).unwrap().disk().is_some());

        // 3. Verify `WriteBehind::step` forwards `(id, head)` accurately (oldest due first / FIFO).
        let mut seen = Vec::new();
        wb.step(
            &mut seen,
            DELAY_SECONDS + 1.0,
            0,
            false,
            true,
            |_, _| false,
            |_, _| true,
            |log, id, head| {
                log.push((id, head));
                if head || id == tip_id {
                    PersistStatus::Durable
                } else {
                    PersistStatus::Unneeded
                }
            },
        );
        assert_eq!(
            seen,
            vec![(head_id, true), (mid_id, false), (tip_id, false)]
        );
        assert_eq!(wb.snapshot().durable, 2);
        assert_eq!(wb.snapshot().unneeded, 1);
        assert_eq!(wb.snapshot().waiting, 0);

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    fn test_kv_pool(
        total_blocks: u32,
        block_size: u32,
    ) -> (Arc<LayerKVPool>, PagedAttentionConfig) {
        let config = PagedAttentionConfig {
            block_size,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 2,
            num_layers: 2,
            max_seq_len: Some(256),
            max_batch_size: Some(1),
        };
        let pool = Arc::new(
            LayerKVPool::new(
                config.clone(),
                total_blocks,
                total_blocks,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            )
            .expect("create test LayerKVPool"),
        );
        (pool, config)
    }

    fn seed_cached_blocks(
        pool: &LayerKVPool,
        allocator: &Mutex<BlockAllocator>,
        tokens: &[u32],
        block_size: u32,
    ) -> Vec<Arc<mlx_paged_attn::PhysicalBlock>> {
        let count = tokens.len() / block_size as usize;
        let mut blocks = Vec::with_capacity(count);
        {
            let mut alloc = allocator.lock().expect("lock allocator");
            for _ in 0..count {
                blocks.push(alloc.allocate().expect("allocate test KV block"));
            }
        }
        let (key_bytes, value_bytes) = pool.block_blob_bytes().expect("block_blob_bytes");
        let k_data = vec![0x11u8; key_bytes as usize];
        let v_data = vec![0x22u8; value_bytes as usize];
        let layers: Vec<(&[u8], &[u8])> = (0..pool.num_layers())
            .map(|_| (k_data.as_slice(), v_data.as_slice()))
            .collect();
        for block in &blocks {
            pool.write_block_all_layers(block.block_id, &layers)
                .expect("seed KV block");
        }
        let cached = allocator
            .lock()
            .expect("lock allocator")
            .cache_full_blocks(tokens, &blocks, block_size, &[], 0)
            .expect("cache full blocks");
        assert_eq!(cached, count, "all seeded blocks must enter prefix cache");
        blocks
    }

    fn probe_kv_block_disk_bytes(pool: &LayerKVPool, block_size: u32) -> u64 {
        let probe_root =
            std::env::temp_dir().join(format!("state-disk-probe-blk-{}", uuid::Uuid::new_v4()));
        let manager = mlx_paged_attn::ColdCacheManager::open_at(probe_root.clone(), 64 << 20, 0, 4)
            .expect("open probe manager");
        let alloc = Mutex::new(BlockAllocator::new(2, 2, block_size));
        let toks: Vec<u32> = (0..block_size).collect();
        let blocks = seed_cached_blocks(pool, &alloc, &toks, block_size);
        let fp = ColdCacheFingerprint::from_components([b"probe-blk".as_slice()]);
        let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
        assert_eq!(
            manager.capture_and_enqueue(pool, &blocks[0], key, fp, &toks),
            Ok(true)
        );
        assert!(manager.drain(Duration::from_secs(5)));
        let bytes = manager.total_bytes();
        drop(manager);
        let _ = std::fs::remove_dir_all(&probe_root);
        assert!(bytes > 0);
        bytes
    }

    fn drive_persist_durable(
        engine: &mut StateDiskEngine<DummyCodec>,
        store: &mut HybridStateStore<DummyState>,
        kv: &KvPoolHandle,
        id: EntryId,
        head: bool,
    ) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            engine.poll_offload(store);
            let step = engine.persist(store, Some(kv), id, head, ());
            match step.status {
                PersistStatus::Durable => return,
                PersistStatus::Started | PersistStatus::Busy => {
                    assert!(
                        engine.await_landing(deadline),
                        "timed out waiting for persist({id}) to become durable"
                    );
                }
                other => panic!("unexpected persist({id}) status: {other:?}"),
            }
        }
    }

    fn write_unrelated_kv_block(
        tier: &DiskTier,
        pool: &LayerKVPool,
        block_size: u32,
        token_base: u32,
    ) -> ColdCacheKey {
        let alloc = Mutex::new(BlockAllocator::new(2, 2, block_size));
        let toks: Vec<u32> = (token_base..token_base + block_size).collect();
        let blocks = seed_cached_blocks(pool, &alloc, &toks, block_size);
        let key = ColdCacheKey::chain(ColdGroup::Kv, tier.kv_fingerprint, None, &toks, &[], 0, 0);
        assert_eq!(
            tier.manager
                .capture_and_enqueue(pool, &blocks[0], key, tier.kv_fingerprint, &toks),
            Ok(true)
        );
        assert!(tier.manager.drain(Duration::from_secs(5)));
        assert!(tier.manager.contains_in(&key, ColdGroup::Kv));
        key
    }

    /// Persisting State A2 extending shared prefix `[0..N)` to `[0..N+K)` skips
    /// `[0..N)` via `contains_in` and refreshes their LRU timestamps BEFORE
    /// writing `[N..N+K)` under `MakeRoom::Evict`, so `[0..N)` survive quota
    /// eviction ahead of an unrelated older object B.
    #[test]
    fn persist_extending_shared_prefix_refreshes_shared_kv_lru_against_quota_eviction() {
        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root =
            std::env::temp_dir().join(format!("state-disk-lru-extend-{}", uuid::Uuid::new_v4()));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-lru-extend".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };

        let spans = vec![256u64];
        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let tokens: Vec<u32> = (100u32..164u32).collect(); // 4 blocks (N=2, K=2)
        let id_a = store
            .insert(
                Lineage::text(&tokens[..32], 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert state A")
            .id;
        let id_a2 = store
            .insert(
                Lineage::text(&tokens[..64], 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert state A2")
            .id;

        let s_a_bytes = state_object_bytes(
            &ColdStateLayout {
                boundary_tokens: 32,
                spans: spans.clone(),
                geometry: "dummy:v1".to_string(),
            },
            &label_of(store.get(id_a).unwrap()),
        );
        let s_a2_bytes = state_object_bytes(
            &ColdStateLayout {
                boundary_tokens: 64,
                spans: spans.clone(),
                geometry: "dummy:v1".to_string(),
            },
            &label_of(store.get(id_a2).unwrap()),
        );
        // Quota holds sA + sA2 + 4 KV blocks (k0..k3), but NOT a 5th KV block (kB).
        let quota = s_a_bytes + s_a2_bytes + 4 * blk_bytes + 512;
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(quota),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            spans,
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");

        // 1. Persist State A ([0..2) KV blocks k0, k1 + state blob sA).
        let alloc_a = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins_a = seed_cached_blocks(&pool, &alloc_a, &tokens[..32], block_size);
        let kv_a = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc_a),
        };
        drive_persist_durable(&mut engine, &mut store, &kv_a, id_a, true);

        let chain_a = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id_a).unwrap());
        assert_eq!(chain_a.len(), 2);
        let state_a_key = store.get(id_a).unwrap().disk().unwrap().key;
        let t_old = 1_000_000_000u128; // 1s
        let t_unrelated = 2_000_000_000u128; // 2s
        let t_state_a = 3_000_000_000u128; // 3s
        for key in &chain_a {
            assert!(tier.manager.set_modified(key, t_old));
        }
        assert!(tier.manager.set_modified(&state_a_key, t_state_a));

        // 2. Write unrelated cold KV block B newer than k0/k1 (t_old < t_unrelated).
        let key_b = write_unrelated_kv_block(&tier, &pool, block_size, 9000);
        assert!(tier.manager.set_modified(&key_b, t_unrelated));
        assert!(
            tier.manager.modified(&chain_a[0]).unwrap() < tier.manager.modified(&key_b).unwrap()
        );

        // 3. Persist State A2 ([0..4) KV blocks) using an allocator that ONLY
        //    holds the new suffix blocks [2..4) (blocks [0..2) are NOT resident
        //    in RAM, so `chain_step` MUST skip [0..2) via `contains_in` and can
        //    only succeed if [0..2) survive quota eviction ahead of B!).
        let alloc_suffix_only = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let suffix_hashes = store.get(id_a2).unwrap().chain().to_vec();
        assert_eq!(suffix_hashes.len(), 4);
        let mut suffix_pins = Vec::new();
        {
            let (key_bytes, value_bytes) = pool.block_blob_bytes().expect("block_blob_bytes");
            let k_data = vec![0x33u8; key_bytes as usize];
            let v_data = vec![0x44u8; value_bytes as usize];
            let layers: Vec<(&[u8], &[u8])> = (0..pool.num_layers())
                .map(|_| (k_data.as_slice(), v_data.as_slice()))
                .collect();
            for idx in 2..4 {
                let block = alloc_suffix_only
                    .lock()
                    .unwrap()
                    .allocate()
                    .expect("alloc suffix block");
                pool.write_block_all_layers(block.block_id, &layers)
                    .expect("write suffix block");
                let ok = alloc_suffix_only
                    .lock()
                    .unwrap()
                    .publish_restored_prefix(
                        Arc::clone(&block),
                        suffix_hashes[idx],
                        &tokens[idx * block_size as usize..(idx + 1) * block_size as usize],
                        suffix_hashes[idx - 1],
                        &[],
                        0,
                        idx,
                    )
                    .expect("publish suffix block");
                assert!(ok);
                suffix_pins.push(block);
            }
            let guard = alloc_suffix_only.lock().unwrap();
            assert!(
                guard.cached_block(suffix_hashes[0]).is_none()
                    && guard.cached_block(suffix_hashes[1]).is_none(),
                "shared prefix blocks [0..2) must only exist on SSD"
            );
            assert!(
                guard.cached_block(suffix_hashes[2]).is_some()
                    && guard.cached_block(suffix_hashes[3]).is_some()
            );
        }
        let kv_a2 = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc_suffix_only),
        };
        drive_persist_durable(&mut engine, &mut store, &kv_a2, id_a2, false);
        drop(suffix_pins);

        let chain_a2 = chain_keys(
            ColdGroup::Kv,
            tier.kv_fingerprint,
            store.get(id_a2).unwrap(),
        );
        let state_a2_key = store.get(id_a2).unwrap().disk().unwrap().key;
        assert_eq!(chain_a2.len(), 4);
        assert_eq!(&chain_a2[..2], &chain_a[..]);

        // Unrelated older object B must be evicted while shared prefix [0..2),
        // suffix [2..4), and State A2 all survive with refreshed LRU timestamps.
        assert!(
            !tier.manager.contains_in(&key_b, ColdGroup::Kv),
            "older unrelated object B must be evicted under quota pressure"
        );
        for (idx, key) in chain_a2.iter().enumerate() {
            assert!(
                tier.manager.contains_in(key, ColdGroup::Kv),
                "KV block {idx} of State A2 must survive quota eviction"
            );
            assert!(
                tier.manager.modified(key).unwrap() > t_unrelated,
                "KV block {idx} LRU timestamp must be refreshed past unrelated object B"
            );
        }
        assert!(
            tier.manager
                .contains_in(&state_a2_key, ColdGroup::DFlash2State)
        );

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Restoring a state from SSD (`read_into_staging`) — as well as touching a
    /// warm RAM+SSD hit (`touch_entry`) — refreshes LRU on BOTH the state object
    /// and its full KV chain so they survive subsequent quota pressure ahead of
    /// older unaccessed entries.
    #[test]
    fn restoring_state_refreshes_state_and_kv_chain_lru_against_quota_eviction() {
        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root =
            std::env::temp_dir().join(format!("state-disk-lru-restore-{}", uuid::Uuid::new_v4()));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-lru-restore".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };

        // Make the state blob comparable in size to a KV block so evicting it
        // would suffice if its LRU were not refreshed.
        let state_span = blk_bytes;
        let spans = vec![state_span];
        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let tokens: Vec<u32> = (200u32..232u32).collect(); // 2 KV blocks
        let id_a = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(state_span),
                StateClass::Ordinary,
            )
            .expect("insert state A")
            .id;
        let s_a_bytes = state_object_bytes(
            &ColdStateLayout {
                boundary_tokens: 32,
                spans: spans.clone(),
                geometry: "dummy:v1".to_string(),
            },
            &label_of(store.get(id_a).unwrap()),
        );
        // Quota holds sA + k0 + k1 + 1 unrelated block (kB), so writing one more
        // block (kC) forces eviction of at least one block-sized entry.
        let quota = s_a_bytes + 3 * blk_bytes + 512;
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(quota),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, state_span).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            spans,
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");

        let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        drive_persist_durable(&mut engine, &mut store, &kv, id_a, true);

        let chain_a = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id_a).unwrap());
        let state_a_key = store.get(id_a).unwrap().disk().unwrap().key;
        let t_old = 1_000_000_000u128; // 1s
        let t_unrelated = 2_000_000_000u128; // 2s

        // Age State A and its KV blocks, then write unrelated object B newer than them.
        assert!(tier.manager.set_modified(&state_a_key, t_old));
        for key in &chain_a {
            assert!(tier.manager.set_modified(key, t_old));
        }
        let key_b = write_unrelated_kv_block(&tier, &pool, block_size, 10_000);
        assert!(tier.manager.set_modified(&key_b, t_unrelated));

        // 1. Restore State A from SSD via `read_into_staging` (even without reading
        //    KV blocks from SSD — e.g., when KV blocks are already hot in GPU RAM).
        let read_byte = engine
            .read_into_staging(&store, id_a, |_codec, _spans, _entry, _copy, bytes| {
                Some(bytes[0])
            })
            .expect("restore State A from SSD");
        assert_eq!(read_byte, 0x5A);
        assert!(
            tier.manager.modified(&state_a_key).unwrap() > t_unrelated,
            "read_into_staging must refresh state object LRU"
        );
        for (idx, key) in chain_a.iter().enumerate() {
            assert!(
                tier.manager.modified(key).unwrap() > t_unrelated,
                "read_into_staging must refresh KV chain block {idx} LRU"
            );
        }

        // Apply quota pressure with a new object C: B must be evicted while State A
        // and its KV chain all survive.
        let key_c = write_unrelated_kv_block(&tier, &pool, block_size, 11_000);
        assert!(
            !tier.manager.contains_in(&key_b, ColdGroup::Kv),
            "older unaccessed object B must be evicted after State A restore"
        );
        assert!(
            tier.manager
                .contains_in(&state_a_key, ColdGroup::DFlash2State)
        );
        for (idx, key) in chain_a.iter().enumerate() {
            assert!(
                tier.manager.contains_in(key, ColdGroup::Kv),
                "restored KV block {idx} must survive subsequent quota pressure"
            );
        }
        assert!(tier.manager.contains_in(&key_c, ColdGroup::Kv));

        // 2. Also verify `touch_entry` (warm RAM+SSD anchor hit path) refreshes
        //    both the landed state object and its KV chain ahead of unaccessed C.
        assert!(tier.manager.set_modified(&state_a_key, t_old));
        for key in &chain_a {
            assert!(tier.manager.set_modified(key, t_old));
        }
        assert!(tier.manager.set_modified(&key_c, t_unrelated));
        engine.touch_entry(&store, id_a);
        let key_d = write_unrelated_kv_block(&tier, &pool, block_size, 12_000);
        assert!(
            !tier.manager.contains_in(&key_c, ColdGroup::Kv),
            "unaccessed object C must be evicted ahead of warm RAM+SSD hit State A"
        );
        assert!(
            tier.manager
                .contains_in(&state_a_key, ColdGroup::DFlash2State)
        );
        for (idx, key) in chain_a.iter().enumerate() {
            assert!(
                tier.manager.contains_in(key, ColdGroup::Kv),
                "warm-hit KV block {idx} must survive quota pressure"
            );
        }
        assert!(tier.manager.contains_in(&key_d, ColdGroup::Kv));

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Finding 3 regression: under tight SSD quota with interleaved writes
    /// landing AFTER `touch` (giving the interleaved object a strictly newer
    /// LRU timestamp than the shared prefix `[0..2)` and state blob),
    /// `ColdKeyHold` on `PendingWrite` and `ChainCursor` prevents both the
    /// interleaved write and the anchor's own suffix writes `[2..4)` from
    /// evicting `[0..2)` or `sA2`, and releases every hold once durable.
    #[test]
    fn interleaved_tight_quota_writes_cannot_evict_held_shared_prefix_or_state_blob() {
        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-interleaved-hold-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-interleaved-hold".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };

        let spans = vec![blk_bytes];
        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let tokens: Vec<u32> = (300u32..364u32).collect(); // 4 blocks: shared [0..2), suffix [2..4)
        let id_a = store
            .insert(
                Lineage::text(&tokens[..32], 0),
                DummyState(blk_bytes),
                StateClass::Ordinary,
            )
            .expect("insert state A")
            .id;
        let id_a2 = store
            .insert(
                Lineage::text(&tokens[..64], 0),
                DummyState(blk_bytes),
                StateClass::Ordinary,
            )
            .expect("insert state A2")
            .id;

        let s_a2_bytes = state_object_bytes(
            &ColdStateLayout {
                boundary_tokens: 64,
                spans: spans.clone(),
                geometry: "dummy:v1".to_string(),
            },
            &label_of(store.get(id_a2).unwrap()),
        );
        // Tight quota: holds `sA2` + 4 KV blocks (`k0..k3`), and NOT a 5th KV block (`kX`).
        let quota = s_a2_bytes + 4 * blk_bytes + 512;
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(quota),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, blk_bytes).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            spans,
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");

        // 1. Persist State A (`k0, k1, sA`) and drop its hot allocator so `[0..2)`
        //    exist ONLY on SSD. Add unrelated block `kB` to fill part of the quota.
        {
            let alloc_a = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins_a = seed_cached_blocks(&pool, &alloc_a, &tokens[..32], block_size);
            let kv_a = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc_a),
            };
            drive_persist_durable(&mut engine, &mut store, &kv_a, id_a, true);
        }
        let chain_a = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id_a).unwrap());
        let state_a_key = store.get(id_a).unwrap().disk().unwrap().key;
        let key_b = write_unrelated_kv_block(&tier, &pool, block_size, 15_000);
        assert!(tier.manager.contains_in(&key_b, ColdGroup::Kv));

        // 2. Build an allocator containing ONLY suffix blocks `[2..4)` (`k0, k1` absent from RAM).
        let alloc_suffix_only = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let suffix_hashes = store.get(id_a2).unwrap().chain().to_vec();
        let mut suffix_pins = Vec::new();
        {
            let (key_bytes, value_bytes) = pool.block_blob_bytes().expect("block_blob_bytes");
            let k_data = vec![0x55u8; key_bytes as usize];
            let v_data = vec![0x66u8; value_bytes as usize];
            let layers: Vec<(&[u8], &[u8])> = (0..pool.num_layers())
                .map(|_| (k_data.as_slice(), v_data.as_slice()))
                .collect();
            for idx in 2..4 {
                let block = alloc_suffix_only
                    .lock()
                    .unwrap()
                    .allocate()
                    .expect("alloc suffix block");
                pool.write_block_all_layers(block.block_id, &layers)
                    .expect("write suffix block");
                assert!(
                    alloc_suffix_only
                        .lock()
                        .unwrap()
                        .publish_restored_prefix(
                            Arc::clone(&block),
                            suffix_hashes[idx],
                            &tokens[idx * block_size as usize..(idx + 1) * block_size as usize],
                            suffix_hashes[idx - 1],
                            &[],
                            0,
                            idx,
                        )
                        .expect("publish suffix block")
                );
                suffix_pins.push(block);
            }
        }
        let kv_a2 = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc_suffix_only),
        };

        // 3. Pause the writer, stage `sA2` (`PendingWrite._hold` pins `k0..k3 + sA2`),
        //    and queue an interleaved unrelated `MakeRoom::Evict` write `kX` right
        //    behind `sA2` so `kX` executes AFTER `sA2` lands and BEFORE `chain_step`.
        let pause = tier.manager.pause_writer_for_test().expect("pause writer");
        assert_eq!(
            engine.stage(&mut store, id_a2, MakeRoom::Evict, true, ()),
            Staged::Started
        );
        let state_a2_key = store.get(id_a2).unwrap().disk().unwrap().key;
        let chain_a2 = chain_keys(
            ColdGroup::Kv,
            tier.kv_fingerprint,
            store.get(id_a2).unwrap(),
        );
        assert!(tier.manager.is_held_for_test(&state_a2_key));
        for k in &chain_a2 {
            assert!(tier.manager.is_held_for_test(k));
        }
        assert!(!tier.manager.is_held_for_test(&key_b));
        assert!(!tier.manager.is_held_for_test(&state_a_key));

        let (kx_tx, kx_rx) = std::sync::mpsc::channel();
        let alloc_x = Mutex::new(BlockAllocator::new(2, 2, block_size));
        let toks_x: Vec<u32> = (16_000..16_000 + block_size).collect();
        let blocks_x = seed_cached_blocks(&pool, &alloc_x, &toks_x, block_size);
        let key_x =
            ColdCacheKey::chain(ColdGroup::Kv, tier.kv_fingerprint, None, &toks_x, &[], 0, 0);
        assert_eq!(
            tier.manager.capture_and_enqueue_tracked(
                &pool,
                &blocks_x[0],
                key_x,
                tier.kv_fingerprint,
                &toks_x,
                Instant::now() + Duration::from_secs(5),
                MakeRoom::Evict,
                kx_tx,
            ),
            Ok(true)
        );
        drop(pause);

        // Wait for both `sA2` and interleaved `kX` to finish on the writer thread.
        match kx_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("interleaved kX settled")
        {
            Landed::Block { key, ok } => {
                assert_eq!(key, key_x);
                assert!(ok, "interleaved kX must fit by evicting unheld sA/kB");
            }
            other => panic!("expected Landed::Block for kX, got {other:?}"),
        }
        assert!(tier.manager.drain(Duration::from_secs(5)));
        engine.poll_offload(&mut store);

        // `k0, k1` and `sA2` MUST have survived `kX`, even though `kX` landed AFTER `sA2`!
        assert!(
            tier.manager
                .contains_in(&state_a2_key, ColdGroup::DFlash2State),
            "held state blob sA2 must survive interleaved write kX"
        );
        for (idx, k) in chain_a.iter().enumerate() {
            assert!(
                tier.manager.contains_in(k, ColdGroup::Kv),
                "held shared prefix block {idx} must survive interleaved write kX"
            );
        }
        assert!(tier.manager.contains_in(&key_x, ColdGroup::Kv));

        // 4. Now simulate an interleaved write / stale timestamp making `kX` STRICTLY
        //    NEWER than `k0, k1, sA2` right as `ChainCursor` persists `[2..4)`.
        //    Without `ColdKeyHold` on `ChainCursor`, writing `k2` + `k3` under tight
        //    quota would evict older `k0` or `sA2` instead of newer `kX`!
        let pause2 = tier
            .manager
            .pause_writer_for_test()
            .expect("pause writer 2");
        let step1 = engine.persist(&mut store, Some(&kv_a2), id_a2, false, ());
        assert_eq!(step1.status, PersistStatus::Started);
        assert!(tier.manager.is_held_for_test(&state_a2_key));
        for k in &chain_a2 {
            assert!(tier.manager.is_held_for_test(k));
        }
        // Make `kX` strictly newer than `k0, k1, sA2` AFTER `chain_step`'s `touch`!
        let t_old = 1_000_000_000u128;
        let t_newest = 9_000_000_000u128;
        assert!(tier.manager.set_modified(&chain_a2[0], t_old));
        assert!(tier.manager.set_modified(&chain_a2[1], t_old));
        assert!(tier.manager.set_modified(&state_a2_key, t_old));
        assert!(tier.manager.set_modified(&key_x, t_newest));
        drop(pause2);

        drive_persist_durable(&mut engine, &mut store, &kv_a2, id_a2, false);
        drop(suffix_pins);

        // `kX` must have been evicted despite being strictly newer in LRU, while
        // held `k0, k1, k2, k3` and `sA2` all survived and are no longer held!
        assert!(
            !tier.manager.contains_in(&key_x, ColdGroup::Kv),
            "unheld newer object kX must be evicted instead of held prefix/state"
        );
        assert!(
            tier.manager
                .contains_in(&state_a2_key, ColdGroup::DFlash2State)
        );
        assert!(!tier.manager.is_held_for_test(&state_a2_key));
        for (idx, k) in chain_a2.iter().enumerate() {
            assert!(
                tier.manager.contains_in(k, ColdGroup::Kv),
                "State A2 KV block {idx} must be present on SSD"
            );
            assert!(
                !tier.manager.is_held_for_test(k),
                "ColdKeyHold on KV block {idx} must be released once durable"
            );
        }

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Finding 3 regression: if a KV block or state blob disappears before
    /// completion (e.g. evicted prior to hold or removed externally),
    /// `chain_step`, `persist`, and `poll_offload` MUST refuse to report
    /// `landed_all = true` / `PersistStatus::Durable` and drop the broken disk copy.
    #[test]
    fn missing_kv_block_or_state_blob_refuses_landed_all_and_durable() {
        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-reverify-missing-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-reverify-missing".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let tokens: Vec<u32> = (400u32..432u32).collect(); // 2 blocks
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert")
            .id;

        // Persist cleanly first.
        {
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            drive_persist_durable(&mut engine, &mut store, &kv, id, true);
        }
        let chain = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id).unwrap());
        let state_key = store.get(id).unwrap().disk().unwrap().key;
        let empty_kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::new(Mutex::new(BlockAllocator::new(4, 4, block_size))),
        };

        // 1. Externally remove KV block 0 while `copy.chain_owed == false` and block 0
        //    is not resident in RAM -> `persist` must NOT report `Durable`!
        assert!(tier.manager.remove(&chain[0]));
        let res = engine.persist(&mut store, Some(&empty_kv), id, true, ());
        assert_eq!(
            res.status,
            PersistStatus::Refused,
            "persist must refuse Durable when a KV block is missing from SSD and RAM"
        );
        assert!(res.invalidations >= 1);
        assert!(store.get(id).unwrap().disk().is_none());
        assert!(!tier.manager.is_held_for_test(&state_key));
        for k in &chain {
            assert!(!tier.manager.is_held_for_test(k));
        }

        // 2. Re-persist cleanly, then mark `chain_owed = true` with a cursor whose
        //    `landed` already passed block 0 while block 0 is removed externally ->
        //    `chain_step` must NOT report `landed_all = true`!
        {
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            drive_persist_durable(&mut engine, &mut store, &kv, id, true);
        }
        let state_key = store.get(id).unwrap().disk().unwrap().key;
        store.disk_mut(id).unwrap().chain_owed = true;
        engine.chain = Some(ChainCursor {
            id,
            keys: chain.clone(),
            landed: chain.len(),
            in_flight: HashSet::new(),
            room: MakeRoom::Evict,
            _hold: None,
        });
        assert!(tier.manager.remove(&chain[0]));
        let step = engine.chain_step(&mut store, &empty_kv, Instant::now());
        assert!(
            !step.step.landed_all,
            "chain_step must refuse landed_all when a KV block is missing"
        );
        assert!(step.step.failed);
        assert!(step.invalidations >= 1);
        assert!(store.get(id).unwrap().disk().is_none());
        assert!(!tier.manager.is_held_for_test(&state_key));

        // 3. Re-stage state blob, let it land on disk, externally remove the state
        //    blob BEFORE `poll_offload` observes `Landed::State` -> `poll_offload`
        //    must NOT mark `copy.landed = true`!
        assert_eq!(
            engine.stage(&mut store, id, MakeRoom::Evict, true, ()),
            Staged::Started
        );
        assert!(tier.manager.drain(Duration::from_secs(5)));
        let staged_key = store.get(id).unwrap().disk().unwrap().key;
        assert!(tier.manager.remove(&staged_key));
        let poll = engine.poll_offload(&mut store);
        assert_eq!(poll.state_landed_ok, 0);
        assert_eq!(poll.offload_failures, 1);
        assert_eq!(poll.state_failed_id, Some(id));
        assert!(store.get(id).unwrap().disk().is_none());
        assert!(!tier.manager.is_held_for_test(&staged_key));

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Finding 1 (Round 2): An interleaved quota-evicting write racing the
    /// already-landed durability check in `persist` cannot evict any member of
    /// the anchor while `verify_live_and_touch` holds and atomically touches
    /// the set; and if quota eviction took a member BEFORE the hold was
    /// acquired, `persist` refuses `Durable` and drops the broken disk copy.
    #[test]
    fn interleaved_quota_evicting_write_racing_already_landed_durability_check() {
        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root =
            std::env::temp_dir().join(format!("state-disk-race-durable-{}", uuid::Uuid::new_v4()));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-race-durable".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };

        let spans = vec![blk_bytes];
        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let tokens: Vec<u32> = (500u32..532u32).collect(); // 2 KV blocks
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(blk_bytes),
                StateClass::Ordinary,
            )
            .expect("insert")
            .id;
        let s_bytes = state_object_bytes(
            &ColdStateLayout {
                boundary_tokens: 32,
                spans: spans.clone(),
                geometry: "dummy:v1".to_string(),
            },
            &label_of(store.get(id).unwrap()),
        );
        // Quota holds `sA + k0 + k1 + 1 unrelated block (kB)`, so adding `kC`
        // forces eviction of the single oldest unheld entry.
        let quota = s_bytes + 3 * blk_bytes + 512;
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(quota),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, blk_bytes).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            spans,
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");

        {
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            drive_persist_durable(&mut engine, &mut store, &kv, id, true);
        }
        let chain = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id).unwrap());
        let state_key = store.get(id).unwrap().disk().unwrap().key;
        let empty_kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::new(Mutex::new(BlockAllocator::new(4, 4, block_size))),
        };

        // 1. Age State A + its KV chain below unrelated `kB`, queue a quota-evicting
        //    write `kC` behind a paused writer, and run `persist` (which holds,
        //    verifies, and atomically touches all anchor keys before releasing).
        let t_old = 1_000_000_000u128;
        let t_newer = 2_000_000_000u128;
        let key_b = write_unrelated_kv_block(&tier, &pool, block_size, 20_000);
        assert!(tier.manager.set_modified(&state_key, t_old));
        for k in &chain {
            assert!(tier.manager.set_modified(k, t_old));
        }
        assert!(tier.manager.set_modified(&key_b, t_newer));

        let pause = tier.manager.pause_writer_for_test().expect("pause writer");
        let (kc_tx, kc_rx) = std::sync::mpsc::channel();
        let alloc_c = Mutex::new(BlockAllocator::new(2, 2, block_size));
        let toks_c: Vec<u32> = (21_000..21_000 + block_size).collect();
        let blocks_c = seed_cached_blocks(&pool, &alloc_c, &toks_c, block_size);
        let key_c =
            ColdCacheKey::chain(ColdGroup::Kv, tier.kv_fingerprint, None, &toks_c, &[], 0, 0);
        assert_eq!(
            tier.manager.capture_and_enqueue_tracked(
                &pool,
                &blocks_c[0],
                key_c,
                tier.kv_fingerprint,
                &toks_c,
                Instant::now() + Duration::from_secs(5),
                MakeRoom::Evict,
                kc_tx,
            ),
            Ok(true)
        );
        let durable = engine.persist(&mut store, Some(&empty_kv), id, true, ());
        assert_eq!(
            durable.status,
            PersistStatus::Durable,
            "intact anchor must verify live and touch atomically"
        );
        drop(pause);
        match kc_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("kC settled")
        {
            Landed::Block { key, ok } => {
                assert_eq!(key, key_c);
                assert!(ok);
            }
            other => panic!("unexpected landing for kC: {other:?}"),
        }
        assert!(
            !tier.manager.contains_in(&key_b, ColdGroup::Kv),
            "older unheld kB must be evicted instead of atomically touched anchor"
        );
        assert!(
            tier.manager
                .contains_in(&state_key, ColdGroup::DFlash2State)
        );
        for k in &chain {
            assert!(tier.manager.contains_in(k, ColdGroup::Kv));
        }

        // 2. If quota eviction took a member BEFORE `persist` acquired its hold,
        //    `persist` MUST refuse `Durable` and drop the broken disk copy.
        assert!(tier.manager.set_modified(&chain[0], t_old));
        assert!(tier.manager.set_modified(&chain[1], t_newer));
        assert!(tier.manager.set_modified(&state_key, t_newer));
        assert!(tier.manager.set_modified(&key_c, t_newer));
        let _key_d = write_unrelated_kv_block(&tier, &pool, block_size, 22_000);
        assert!(
            !tier.manager.contains_in(&chain[0], ColdGroup::Kv),
            "pre-hold quota write must evict oldest unheld block chain[0]"
        );

        let refused = engine.persist(&mut store, Some(&empty_kv), id, true, ());
        assert_eq!(
            refused.status,
            PersistStatus::Refused,
            "persist must refuse Durable when quota evicted a block before the hold"
        );
        assert!(refused.invalidations >= 1);
        assert!(store.get(id).unwrap().disk().is_none());

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Finding 1 (Round 2): External `std::fs::remove_file` of a KV block or
    /// state blob WITHOUT calling `manager.remove()` leaves `index.entries`
    /// stale; `persist`, `chain_step`, and `poll_offload` MUST detect the
    /// unlinked file via `verify_live_and_touch`, prune the stale index entry,
    /// and NEVER report `PersistStatus::Durable` or `landed_all = true`.
    #[test]
    fn external_unlink_of_kv_block_or_state_blob_prunes_stale_index_and_refuses_durable() {
        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-external-unlink-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-external-unlink".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let tokens: Vec<u32> = (600u32..632u32).collect(); // 2 blocks
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert")
            .id;

        let kv_path = |key: ColdCacheKey| {
            tier.manager
                .root()
                .join(format!("{}.safetensors", key.to_hex()))
        };
        let state_path = |key: ColdCacheKey| {
            tier.manager.root().join(format!(
                "{}.{}.safetensors",
                key.to_hex(),
                ColdGroup::DFlash2State.label()
            ))
        };
        let empty_kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::new(Mutex::new(BlockAllocator::new(4, 4, block_size))),
        };
        let persist_fresh = |engine: &mut StateDiskEngine<DummyCodec>,
                             store: &mut HybridStateStore<DummyState>| {
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            drive_persist_durable(engine, store, &kv, id, true);
        };

        // 1. Externally unlink KV block 0 (non-resident) -> `persist` must prune
        //    the stale index entry and refuse `Durable`.
        persist_fresh(&mut engine, &mut store);
        let chain = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id).unwrap());
        let bytes_before = tier.manager.total_bytes();
        std::fs::remove_file(kv_path(chain[0])).expect("unlink KV block 0");
        assert!(
            tier.manager.contains_in(&chain[0], ColdGroup::Kv),
            "raw unlink must leave ColdCacheManager index stale before verify"
        );
        let res = engine.persist(&mut store, Some(&empty_kv), id, true, ());
        assert_eq!(res.status, PersistStatus::Refused);
        assert!(res.invalidations >= 1);
        assert!(
            !tier.manager.contains_in(&chain[0], ColdGroup::Kv),
            "stale unlinked KV block must be pruned from index"
        );
        assert!(tier.manager.total_bytes() < bytes_before);
        assert!(store.get(id).unwrap().disk().is_none());

        // 2. Externally unlink state blob -> `persist` must prune stale index
        //    entry and refuse `Durable`.
        persist_fresh(&mut engine, &mut store);
        let state_key = store.get(id).unwrap().disk().unwrap().key;
        let bytes_before = tier.manager.total_bytes();
        std::fs::remove_file(state_path(state_key)).expect("unlink state blob");
        assert!(
            tier.manager
                .contains_in(&state_key, ColdGroup::DFlash2State),
            "raw unlink must leave state index stale before verify"
        );
        let res = engine.persist(&mut store, Some(&empty_kv), id, true, ());
        assert_eq!(res.status, PersistStatus::Refused);
        assert!(res.invalidations >= 1);
        assert!(
            !tier
                .manager
                .contains_in(&state_key, ColdGroup::DFlash2State),
            "stale unlinked state blob must be pruned from index"
        );
        assert!(tier.manager.total_bytes() < bytes_before);
        assert!(store.get(id).unwrap().disk().is_none());

        // 3. Externally unlink KV block 1 before `chain_step` settles -> `chain_step`
        //    must prune the stale index entry and refuse `landed_all = true`.
        persist_fresh(&mut engine, &mut store);
        store.disk_mut(id).unwrap().chain_owed = true;
        engine.chain = Some(ChainCursor {
            id,
            keys: chain.clone(),
            landed: chain.len(),
            in_flight: HashSet::new(),
            room: MakeRoom::Evict,
            _hold: None,
        });
        let bytes_before = tier.manager.total_bytes();
        std::fs::remove_file(kv_path(chain[1])).expect("unlink KV block 1");
        assert!(tier.manager.contains_in(&chain[1], ColdGroup::Kv));
        let step = engine.chain_step(&mut store, &empty_kv, Instant::now());
        assert!(!step.step.landed_all);
        assert!(step.step.failed);
        assert!(step.invalidations >= 1);
        assert!(
            !tier.manager.contains_in(&chain[1], ColdGroup::Kv),
            "chain_step must prune stale unlinked KV block from index"
        );
        assert!(tier.manager.total_bytes() < bytes_before);
        assert!(store.get(id).unwrap().disk().is_none());

        // 4. Externally unlink KV block 0 while resident in RAM -> `persist`
        //    must NOT report `Durable`, must prune the stale index entry and
        //    re-upload the resident block cleanly.
        {
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            drive_persist_durable(&mut engine, &mut store, &kv, id, true);
            std::fs::remove_file(kv_path(chain[0])).expect("unlink resident KV block 0");
            assert!(tier.manager.contains_in(&chain[0], ColdGroup::Kv));

            let step = engine.persist(&mut store, Some(&kv), id, true, ());
            assert_eq!(
                step.status,
                PersistStatus::Started,
                "persist must prune stale unlinked KV block and re-upload from RAM instead of reporting Durable"
            );
            drive_persist_durable(&mut engine, &mut store, &kv, id, true);
            assert!(
                kv_path(chain[0]).is_file(),
                "re-uploaded KV block 0 must exist on disk again"
            );
        }

        // 5. Externally unlink state blob after landing on disk and BEFORE
        //    `poll_offload` observes `Landed::State` -> `poll_offload` must
        //    prune the stale index entry and report failure.
        store.set_disk(id, None);
        assert!(tier.manager.remove(&state_key));
        assert_eq!(
            engine.stage(&mut store, id, MakeRoom::Evict, true, ()),
            Staged::Started
        );
        assert!(tier.manager.drain(Duration::from_secs(5)));
        let staged_key = store.get(id).unwrap().disk().unwrap().key;
        std::fs::remove_file(state_path(staged_key)).expect("unlink staged state blob");
        assert!(
            tier.manager
                .contains_in(&staged_key, ColdGroup::DFlash2State)
        );
        let poll = engine.poll_offload(&mut store);
        assert_eq!(poll.state_landed_ok, 0);
        assert_eq!(poll.offload_failures, 1);
        assert_eq!(poll.state_failed_id, Some(id));
        assert!(store.get(id).unwrap().disk().is_none());
        assert!(
            !tier
                .manager
                .contains_in(&staged_key, ColdGroup::DFlash2State)
        );

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Finding 1 (Round 3): Recoverable relabel failures (e.g. insufficient
    /// space/quota for the replacement temp file) must NOT call `drop_disk_copy`
    /// or delete disk-only entries; they keep the committed SSD fallback intact
    /// and readable, retry with bounded backoff (and never hang `close_cache`/
    /// `flush` while backed off or after retries are exhausted), whereas a
    /// confirmed corruption/missing failure (`!preserved`) DOES drop the dead
    /// disk copy.
    #[test]
    fn recoverable_relabel_failure_preserves_disk_only_fallback_and_confirmed_corruption_drops() {
        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-relabel-recoverable-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp =
            ColdCacheFingerprint::from_components([b"state-disk-relabel-recoverable".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let empty_kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::new(Mutex::new(BlockAllocator::new(4, 4, block_size))),
        };

        let spill_disk_only_checkpoint = |engine: &mut StateDiskEngine<DummyCodec>,
                                          store: &mut HybridStateStore<DummyState>,
                                          tok_start: u32|
         -> (EntryId, ColdCacheKey) {
            let tokens: Vec<u32> = (tok_start..tok_start + 32).collect();
            let id = store
                .insert(
                    Lineage::text(&tokens, 0),
                    DummyState(256),
                    StateClass::Checkpoint,
                )
                .expect("insert checkpoint")
                .id;
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            assert_eq!(
                engine.stage(store, id, MakeRoom::Evict, false, ()),
                Staged::Started
            );
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                engine.poll_offload(store);
                let _ = engine.chain_step(store, &kv, Instant::now());
                let entry = store.get(id).expect("checkpoint entry alive");
                if entry.ram().is_none()
                    && entry
                        .disk()
                        .is_some_and(|copy| copy.landed && !copy.chain_owed)
                {
                    return (id, entry.disk().unwrap().key);
                }
                assert!(engine.await_landing(deadline), "initial spill timed out");
            }
        };

        // 1. Disk-only checkpoint promoted under recoverable space refusal:
        //    must keep entry + committed SSD file readable, report no immediate
        //    pending relabels during backoff (so close_cache/flush don't hang),
        //    and exhaust bounded retries without deleting the fallback.
        let (id1, key1) = spill_disk_only_checkpoint(&mut engine, &mut store, 1000);
        assert!(store.get(id1).unwrap().ram().is_none());
        assert!(store.reuse(id1, false));
        assert!(!store.get(id1).unwrap().checkpoint());

        tier.manager
            .set_space_override_for_test(Some(Box::new(|| Ok((1 << 30, 0)))));
        engine.promote_disk_checkpoint(&store, id1);
        assert!(engine.writing(), "initial relabel must be in flight");
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.writing() {
            assert!(engine.await_landing(deadline), "relabel landing timed out");
            engine.poll_offload(&mut store);
        }

        // Committed fallback MUST still exist in `store` and on SSD and be readable!
        assert!(
            store
                .get(id1)
                .is_some_and(|e| e.disk().is_some_and(|c| c.key == key1 && c.landed)),
            "recoverable relabel failure must NOT drop disk-only entry"
        );
        assert!(
            tier.manager.contains_in(&key1, ColdGroup::DFlash2State),
            "recoverable relabel failure must NOT unlink committed SSD fallback"
        );
        let read_back =
            engine.read_into_staging(&store, id1, |_, _, _, _, bytes| Some(bytes.to_vec()));
        assert!(
            read_back.is_some(),
            "committed SSD fallback must remain readable after recoverable relabel failure"
        );
        assert!(
            !engine.has_pending_relabels(),
            "backed-off retry must NOT keep close_cache/flush waiting"
        );
        let persist_during_backoff = engine.persist(&mut store, Some(&empty_kv), id1, true, ());
        assert_eq!(
            persist_during_backoff.status,
            PersistStatus::Refused,
            "persist must settle immediately during backoff without dropping disk copy"
        );
        assert!(store.get(id1).unwrap().disk().is_some());

        // Shorten retry backoff and exhaust the remaining bounded retries.
        engine.set_relabel_retry_backoff_for_test(Duration::from_millis(5));
        for attempt in 0..MAX_RELABEL_RETRIES {
            std::thread::sleep(Duration::from_millis(10));
            engine.relabel_retries.entry(id1).and_modify(|(_, after)| {
                *after = Instant::now();
            });
            engine.step_relabel(&store);
            assert!(
                engine.writing(),
                "retry #{attempt} must dispatch once backoff elapses"
            );
            let deadline = Instant::now() + Duration::from_secs(5);
            while engine.writing() {
                assert!(engine.await_landing(deadline));
                engine.poll_offload(&mut store);
            }
        }
        // Retries are now exhausted: no further dispatch even after backoff,
        // `has_pending_relabels()` stays false, and fallback stays intact!
        std::thread::sleep(Duration::from_millis(10));
        engine.step_relabel(&store);
        assert!(
            !engine.writing(),
            "exhausted relabel retries must stop dispatching"
        );
        assert!(!engine.has_pending_relabels());
        assert!(store.get(id1).unwrap().disk().is_some());
        assert!(tier.manager.contains_in(&key1, ColdGroup::DFlash2State));

        // 2. Recoverable failure followed by space recovery: retry succeeds and
        //    commits `checkpoint: false` header on SSD!
        tier.manager.set_space_override_for_test(None);
        let (id2, key2) = spill_disk_only_checkpoint(&mut engine, &mut store, 2000);
        assert!(store.reuse(id2, false));
        tier.manager
            .set_space_override_for_test(Some(Box::new(|| Ok((1 << 30, 0)))));
        engine.promote_disk_checkpoint(&store, id2);
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.writing() {
            assert!(engine.await_landing(deadline));
            engine.poll_offload(&mut store);
        }
        assert!(store.get(id2).unwrap().disk().is_some());
        tier.manager.set_space_override_for_test(None);
        std::thread::sleep(Duration::from_millis(10));
        engine.step_relabel(&store);
        assert!(engine.writing(), "recovered retry must dispatch");
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut landed_ok = 0u64;
        while engine.writing() {
            assert!(engine.await_landing(deadline));
            landed_ok += engine.poll_offload(&mut store).state_landed_ok;
        }
        assert_eq!(landed_ok, 1, "recovered relabel retry must succeed");
        let (_, header2) = tier
            .manager
            .state_label(key2, tier.state_fingerprint)
            .expect("relabeled header on SSD");
        assert!(
            !header2.checkpoint,
            "recovered relabel retry must commit checkpoint=false"
        );

        // 3. Confirmed corruption (`!preserved`) DOES drop the dead disk copy
        //    (removing a disk-only entry from `store` and de-indexing on SSD).
        let (id3, key3) = spill_disk_only_checkpoint(&mut engine, &mut store, 3000);
        assert!(store.reuse(id3, false));
        let path3 = tier.manager.root().join(format!(
            "{}.{}.safetensors",
            key3.to_hex(),
            ColdGroup::DFlash2State.label()
        ));
        let mut raw = std::fs::read(&path3).expect("read state blob");
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        std::fs::write(&path3, &raw).expect("corrupt state blob");

        engine.promote_disk_checkpoint(&store, id3);
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.writing() {
            assert!(engine.await_landing(deadline));
            engine.poll_offload(&mut store);
        }
        assert!(
            store.get(id3).is_none(),
            "confirmed corrupt source (!preserved) must drop disk-only entry"
        );
        assert!(
            !tier.manager.contains_in(&key3, ColdGroup::DFlash2State),
            "confirmed corrupt source must be pruned from ColdCacheManager"
        );

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Finding 2 (Round 3): `discard_state` (and `erase`) while a relabel is
    /// in flight must NOT allow the relabel to recreate the file on disk — both
    /// when `discard_state` runs before commit rename AND when commit rename
    /// raced just before `discard_state` (cleaned up on `poll_offload`).
    #[test]
    fn discard_state_during_inflight_relabel_prevents_resurrection_and_cleans_raced_commit() {
        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-relabel-discard-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-relabel-discard".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let mut store = HybridStateStore::<DummyState>::new(block_size);

        let spill_checkpoint = |engine: &mut StateDiskEngine<DummyCodec>,
                                store: &mut HybridStateStore<DummyState>,
                                tok_start: u32|
         -> (EntryId, ColdCacheKey) {
            let tokens: Vec<u32> = (tok_start..tok_start + 32).collect();
            let id = store
                .insert(
                    Lineage::text(&tokens, 0),
                    DummyState(256),
                    StateClass::Checkpoint,
                )
                .expect("insert checkpoint")
                .id;
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            assert_eq!(
                engine.stage(store, id, MakeRoom::Evict, false, ()),
                Staged::Started
            );
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                engine.poll_offload(store);
                let _ = engine.chain_step(store, &kv, Instant::now());
                let entry = store.get(id).expect("checkpoint entry alive");
                if entry.ram().is_none()
                    && entry
                        .disk()
                        .is_some_and(|copy| copy.landed && !copy.chain_owed)
                {
                    return (id, entry.disk().unwrap().key);
                }
                assert!(engine.await_landing(deadline), "initial spill timed out");
            }
        };

        let state_path = |key: ColdCacheKey| {
            tier.manager.root().join(format!(
                "{}.{}.safetensors",
                key.to_hex(),
                ColdGroup::DFlash2State.label()
            ))
        };

        // 1. `discard_state` runs AFTER the writer opened the source and synced
        //    its temp file, right BEFORE commit rename: commit aborts and NEVER
        //    recreates the file or re-indexes the key.
        let (id1, key1) = spill_checkpoint(&mut engine, &mut store, 4000);
        assert!(store.reuse(id1, false));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Mutex::new(release_rx);
        tier.manager
            .set_relabel_before_commit_hook_for_test(Some(Box::new(move || {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            })));
        engine.promote_disk_checkpoint(&store, id1);
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer entered pre-commit hook");
        assert!(engine.discard_state(&mut store, id1));
        assert!(store.get(id1).is_none());
        assert!(
            !tier.manager.is_held_for_test(&key1),
            "discard_state must release pending_relabel hold immediately"
        );
        let _ = release_tx.send(());

        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.writing() {
            assert!(engine.await_landing(deadline));
            let poll = engine.poll_offload(&mut store);
            assert_eq!(poll.state_landed_ok, 0);
            assert_eq!(poll.offload_failures, 0);
        }
        tier.manager.set_relabel_before_commit_hook_for_test(None);
        assert!(
            !state_path(key1).exists(),
            "in-flight relabel must NOT recreate discarded state on disk"
        );
        assert!(
            !tier.manager.contains_in(&key1, ColdGroup::DFlash2State),
            "discarded state must NOT reappear in ColdCacheManager index"
        );
        // Reset the writer barrier window after Subtest 1's intentionally aborted relabel.
        let _ = tier.manager.drain(Duration::from_secs(5));

        // 2. Writer already committed `ok: true` right before `discard_state`
        //    ran (landing waiting in `relabel_rx`): `discard_state` marks
        //    `relabel.discarded = true`, and `poll_offload` ensures the file is
        //    cleaned up and does NOT report `state_landed_ok`.
        let (id2, key2) = spill_checkpoint(&mut engine, &mut store, 5000);
        assert!(store.reuse(id2, false));
        engine.promote_disk_checkpoint(&store, id2);
        assert!(tier.manager.drain(Duration::from_secs(5)));
        // Relabel has ALREADY renamed on disk and sent `ok: true` into `relabel_rx`.
        assert!(engine.discard_state(&mut store, id2));
        assert!(store.get(id2).is_none());
        let poll2 = engine.poll_offload(&mut store);
        assert!(poll2.landed);
        assert_eq!(poll2.state_landed_ok, 0);
        assert_eq!(poll2.offload_failures, 0);
        assert!(!engine.writing());
        assert!(
            !state_path(key2).exists(),
            "raced relabel commit before discard_state must leave no file on disk"
        );
        assert!(!tier.manager.contains_in(&key2, ColdGroup::DFlash2State));

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Finding 1 (Round 4): Transient stat `PermissionDenied` during
    /// `StateDiskEngine::persist`, `chain_step`, and `poll_offload` on a
    /// disk-only anchor must NEVER call `drop_disk_copy`, must NOT unlink or
    /// remove the disk-only entry from `store`, must preserve `index` /
    /// `total_bytes`, and must recover to `PersistStatus::Durable` once
    /// permissions are restored.
    #[cfg(unix)]
    #[test]
    fn transient_permission_denied_preserves_disk_only_anchor_and_recovers_to_durable() {
        use std::os::unix::fs::PermissionsExt;

        struct RestoreDirMode(std::path::PathBuf);
        impl Drop for RestoreDirMode {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
            }
        }

        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-transient-eacces-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-transient-eacces".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let empty_kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::new(Mutex::new(BlockAllocator::new(4, 4, block_size))),
        };

        let state_path = |key: ColdCacheKey| {
            tier.manager.root().join(format!(
                "{}.{}.safetensors",
                key.to_hex(),
                ColdGroup::DFlash2State.label()
            ))
        };

        // 1. Spill a disk-only Ordinary anchor (`keep_ram = false`) and wait for
        //    the state blob + whole KV chain to become durable on SSD.
        let tokens: Vec<u32> = (6000u32..6032u32).collect();
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert")
            .id;
        {
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            assert_eq!(
                engine.stage(&mut store, id, MakeRoom::Evict, false, ()),
                Staged::Started
            );
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                engine.poll_offload(&mut store);
                let _ = engine.chain_step(&mut store, &kv, Instant::now());
                let entry = store.get(id).expect("disk-only entry alive");
                if entry.ram().is_none()
                    && entry
                        .disk()
                        .is_some_and(|copy| copy.landed && !copy.chain_owed)
                {
                    break;
                }
                assert!(engine.await_landing(deadline), "initial spill timed out");
            }
        }
        assert!(store.get(id).unwrap().ram().is_none());
        let state_key = store.get(id).unwrap().disk().unwrap().key;
        let chain = chain_keys(ColdGroup::Kv, tier.kv_fingerprint, store.get(id).unwrap());
        let total_before = tier.manager.total_bytes();
        let root_dir = tier.manager.root().to_path_buf();

        // 2. Trigger transient `PermissionDenied` on cache root during `persist`
        //    and `chain_step` on the disk-only anchor.
        {
            let _restore = RestoreDirMode(root_dir.clone());
            std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
                .expect("chmod 0o000");

            // Skip if running as root (`CAP_DAC_OVERRIDE` bypasses chmod 0o000).
            if std::fs::metadata(state_path(state_key)).is_ok() {
                drop(_restore);
                let _ = tier.close(Instant::now() + Duration::from_secs(5));
                let _ = std::fs::remove_dir_all(&temp_root);
                return;
            }

            let step = engine.persist(&mut store, Some(&empty_kv), id, true, ());
            assert_eq!(
                step.status,
                PersistStatus::Refused,
                "transient PermissionDenied must NOT report Durable"
            );
            assert!(
                step.resync,
                "pure transient PermissionDenied in persist must flag resync"
            );
            assert_eq!(
                step.invalidations, 0,
                "transient PermissionDenied must NOT count as an invalidation"
            );
            assert!(step.offload_failures >= 1);
            assert!(
                store.get(id).is_some_and(|entry| {
                    entry.ram().is_none()
                        && entry.disk().is_some_and(|copy| {
                            copy.key == state_key && copy.landed && copy.chain_owed
                        })
                }),
                "transient PermissionDenied in persist must preserve disk-only entry and mark chain_owed=true"
            );
            assert!(
                engine.next_verify_retry_at(&store).is_some(),
                "pure transient PermissionDenied in persist must schedule verify_backoff"
            );
            assert!(
                tier.manager
                    .contains_in(&state_key, ColdGroup::DFlash2State),
                "transient PermissionDenied must preserve state key in index"
            );
            for &kv_key in &chain {
                assert!(tier.manager.contains_in(&kv_key, ColdGroup::Kv));
            }
            assert_eq!(
                tier.manager.total_bytes(),
                total_before,
                "transient PermissionDenied must preserve total_bytes"
            );

            // During backoff `chain_step` skips `id` (no busy spin); once
            // backoff elapses `chain_step` + `persist` still preserve the
            // disk-only entry instead of dropping it.
            assert_eq!(
                engine.chain_step(&mut store, &empty_kv, Instant::now()),
                EngineChainStep::default(),
                "chain_step must skip backed-off entry until verify_backoff elapses"
            );
            engine.verify_backoff.remove(&id);
            let chain_res = engine.chain_step(&mut store, &empty_kv, Instant::now());
            assert!(!chain_res.step.landed_all);
            assert!(!chain_res.step.failed);
            assert!(chain_res.deferred_unverified);
            assert_eq!(chain_res.invalidations, 0);
            assert!(chain_res.offload_failures >= 1);
            assert!(chain_res.failed_id.is_none());
            assert!(
                store.get(id).is_some_and(|entry| {
                    entry
                        .disk()
                        .is_some_and(|copy| copy.key == state_key && copy.landed && copy.chain_owed)
                }),
                "transient PermissionDenied in chain_step must keep disk-only entry with chain_owed=true"
            );
            let owed_persist = engine.persist(&mut store, Some(&empty_kv), id, true, ());
            assert_eq!(
                owed_persist.status,
                PersistStatus::Refused,
                "persist must settle as Refused (not Started/Durable) while chain verification is unverified"
            );
            assert!(store.get(id).is_some());
            assert_eq!(tier.manager.total_bytes(), total_before);
        }

        // 3. Restore permissions: file was never unlinked, and `persist` recovers
        //    cleanly to `PersistStatus::Durable` (both from `chain_owed = true`
        //    and directly from `chain_owed = false`).
        assert!(
            state_path(state_key).is_file(),
            "transient PermissionDenied must never unlink the committed state blob"
        );
        assert_eq!(tier.manager.total_bytes(), total_before);

        let recovered_from_owed = engine.persist(&mut store, Some(&empty_kv), id, true, ());
        assert_eq!(
            recovered_from_owed.status,
            PersistStatus::Durable,
            "persist must recover to Durable once permissions are restored"
        );
        assert!(!store.get(id).unwrap().disk().unwrap().chain_owed);

        let recovered_direct = engine.persist(&mut store, Some(&empty_kv), id, true, ());
        assert_eq!(recovered_direct.status, PersistStatus::Durable);
        let read_back =
            engine.read_into_staging(&store, id, |_, _, _, _, bytes| Some(bytes.to_vec()));
        assert!(
            read_back.is_some(),
            "recovered disk-only anchor must remain readable from SSD"
        );

        // 4. Also verify `poll_offload` on `Landed::State` under transient
        //    `PermissionDenied`: keeps `copy.landed = true`, sets
        //    `copy.chain_owed = true`, never drops the disk-only entry, and
        //    recovers to `Durable` once permissions return.
        let tokens2: Vec<u32> = (6100u32..6132u32).collect();
        let id2 = store
            .insert(
                Lineage::text(&tokens2, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert id2")
            .id;
        let alloc2 = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
        let _pins2 = seed_cached_blocks(&pool, &alloc2, &tokens2, block_size);
        let kv2 = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc2),
        };
        assert_eq!(
            engine.stage(&mut store, id2, MakeRoom::Evict, false, ()),
            Staged::Started
        );
        assert!(tier.manager.drain(Duration::from_secs(5)));
        let key2 = store.get(id2).unwrap().disk().unwrap().key;
        {
            let _restore = RestoreDirMode(root_dir.clone());
            std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
                .expect("chmod 0o000 for poll_offload");
            let poll = engine.poll_offload(&mut store);
            assert!(poll.landed);
            assert_eq!(poll.state_landed_ok, 0);
            assert!(poll.offload_failures >= 1);
            assert!(poll.state_failed_id.is_none());
            assert!(
                store.get(id2).is_some_and(|entry| {
                    entry.ram().is_none()
                        && entry
                            .disk()
                            .is_some_and(|copy| copy.key == key2 && copy.landed && copy.chain_owed)
                }),
                "transient PermissionDenied in poll_offload must preserve disk-only entry with chain_owed=true"
            );
        }
        drive_persist_durable(&mut engine, &mut store, &kv2, id2, true);
        assert!(state_path(key2).is_file());

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Finding 2 (Round 4): When `PersistCommitGuard::RequireLiveSource` aborts
    /// a stale relabel because the canonical path now holds a replacement file
    /// with a different `FileIdentity`, `StateDiskEngine::poll_offload` MUST
    /// invalidate the stale in-memory disk reference WITHOUT calling
    /// `ColdCacheManager::remove(&key)` — both for an active relabel and for a
    /// discarded relabel — so the replacement file on disk is never unlinked.
    #[cfg(any(unix, windows))]
    #[test]
    fn stale_relabel_aborted_by_identity_change_never_unlinks_replacement_file() {
        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-relabel-replaced-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-relabel-replaced".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let mut store = HybridStateStore::<DummyState>::new(block_size);

        let spill_disk_only_checkpoint = |engine: &mut StateDiskEngine<DummyCodec>,
                                          store: &mut HybridStateStore<DummyState>,
                                          tok_start: u32|
         -> (EntryId, ColdCacheKey) {
            let tokens: Vec<u32> = (tok_start..tok_start + 32).collect();
            let id = store
                .insert(
                    Lineage::text(&tokens, 0),
                    DummyState(256),
                    StateClass::Checkpoint,
                )
                .expect("insert checkpoint")
                .id;
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            assert_eq!(
                engine.stage(store, id, MakeRoom::Evict, false, ()),
                Staged::Started
            );
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                engine.poll_offload(store);
                let _ = engine.chain_step(store, &kv, Instant::now());
                let entry = store.get(id).expect("checkpoint entry alive");
                if entry.ram().is_none()
                    && entry
                        .disk()
                        .is_some_and(|copy| copy.landed && !copy.chain_owed)
                {
                    return (id, entry.disk().unwrap().key);
                }
                assert!(engine.await_landing(deadline), "initial spill timed out");
            }
        };

        let state_path = |key: ColdCacheKey| {
            tier.manager.root().join(format!(
                "{}.{}.safetensors",
                key.to_hex(),
                ColdGroup::DFlash2State.label()
            ))
        };

        // 1. Active relabel aborted because canonical path gained a new
        //    `FileIdentity`: `poll_offload` invalidates the stale in-memory
        //    disk reference without unlinking the replacement file!
        let (id1, key1) = spill_disk_only_checkpoint(&mut engine, &mut store, 7000);
        assert!(store.reuse(id1, false));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Mutex::new(release_rx);
        tier.manager
            .set_relabel_before_commit_hook_for_test(Some(Box::new(move || {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            })));
        engine.promote_disk_checkpoint(&store, id1);
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer entered pre-commit hook");

        let replacement_bytes_1 = b"replacement-state-file-new-identity-1";
        let swap1 = tier.manager.root().join("swap-replacement-1");
        std::fs::write(&swap1, replacement_bytes_1).expect("write replacement 1");
        std::fs::rename(&swap1, state_path(key1)).expect("rename replacement 1 into place");
        let _ = release_tx.send(());

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut failures = 0u64;
        let mut failed_id = None;
        while engine.writing() {
            assert!(engine.await_landing(deadline));
            let poll = engine.poll_offload(&mut store);
            assert_eq!(poll.state_landed_ok, 0);
            failures += poll.offload_failures;
            failed_id = failed_id.or(poll.state_failed_id);
        }
        tier.manager.set_relabel_before_commit_hook_for_test(None);
        assert_eq!(failures, 1);
        assert_eq!(failed_id, Some(id1));
        assert!(
            store.get(id1).is_none(),
            "stale disk-only entry must be invalidated in store after identity replacement"
        );
        assert_eq!(
            std::fs::read(state_path(key1)).expect("replacement file 1 must remain on disk"),
            replacement_bytes_1,
            "poll_offload must NEVER unlink the replacement file at key1"
        );
        assert!(
            tier.manager.contains_in(&key1, ColdGroup::DFlash2State),
            "poll_offload must NOT call manager.remove(&key1) when replaced == true"
        );

        // Reset writer barrier window.
        let _ = tier.manager.drain(Duration::from_secs(5));

        // 2. Discarded relabel whose path was concurrently replaced by a new
        //    live file with a different `FileIdentity`: `poll_offload` MUST
        //    still avoid unlinking the replacement file.
        let (id2, key2) = spill_disk_only_checkpoint(&mut engine, &mut store, 7100);
        assert!(store.reuse(id2, false));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Mutex::new(release_rx);
        tier.manager
            .set_relabel_before_commit_hook_for_test(Some(Box::new(move || {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            })));
        engine.promote_disk_checkpoint(&store, id2);
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer entered pre-commit hook for discarded replacement test");

        assert!(engine.discard_state(&mut store, id2));
        let replacement_bytes_2 = b"replacement-state-file-new-identity-2";
        let swap2 = tier.manager.root().join("swap-replacement-2");
        std::fs::write(&swap2, replacement_bytes_2).expect("write replacement 2");
        std::fs::rename(&swap2, state_path(key2)).expect("rename replacement 2 into place");
        let _ = release_tx.send(());

        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.writing() {
            assert!(engine.await_landing(deadline));
            let poll = engine.poll_offload(&mut store);
            assert_eq!(poll.state_landed_ok, 0);
            assert_eq!(poll.offload_failures, 0);
        }
        tier.manager.set_relabel_before_commit_hook_for_test(None);
        assert_eq!(
            std::fs::read(state_path(key2)).expect("replacement file 2 must remain on disk"),
            replacement_bytes_2,
            "discarded relabel must NEVER unlink a replacement file with a new FileIdentity"
        );

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Finding 2 (final review): When relabeling opens a corrupt state file and
    /// a valid replacement swaps onto the canonical key path BEFORE header or
    /// checksum validation finishes, `StateDiskEngine::poll_offload` MUST
    /// preserve the replacement file on disk AND its index entry (for both
    /// active and discarded relabels, and even if a non-`replaced` failure
    /// landing arrives).
    #[cfg(any(unix, windows))]
    #[test]
    fn corrupt_relabel_swapped_with_replacement_never_unlinks_replacement_by_key() {
        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(8, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-relabel-corrupt-swap-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-corrupt-swap".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let mut store = HybridStateStore::<DummyState>::new(block_size);

        let spill_disk_only_checkpoint = |engine: &mut StateDiskEngine<DummyCodec>,
                                          store: &mut HybridStateStore<DummyState>,
                                          tok_start: u32|
         -> (EntryId, ColdCacheKey) {
            let tokens: Vec<u32> = (tok_start..tok_start + 32).collect();
            let id = store
                .insert(
                    Lineage::text(&tokens, 0),
                    DummyState(256),
                    StateClass::Checkpoint,
                )
                .expect("insert checkpoint")
                .id;
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(8, 8, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            assert_eq!(
                engine.stage(store, id, MakeRoom::Evict, false, ()),
                Staged::Started
            );
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                engine.poll_offload(store);
                let _ = engine.chain_step(store, &kv, Instant::now());
                let entry = store.get(id).expect("checkpoint entry alive");
                if entry.ram().is_none()
                    && entry
                        .disk()
                        .is_some_and(|copy| copy.landed && !copy.chain_owed)
                {
                    return (id, entry.disk().unwrap().key);
                }
                assert!(engine.await_landing(deadline), "initial spill timed out");
            }
        };

        let state_path = |key: ColdCacheKey| {
            tier.manager.root().join(format!(
                "{}.{}.safetensors",
                key.to_hex(),
                ColdGroup::DFlash2State.label()
            ))
        };

        // 1. Corrupt header + corrupt checksum: valid replacement swaps in after
        //    `open_existing` and before header/checksum validation finishes.
        for (idx, corrupt_header) in [(0u32, true), (1u32, false)] {
            let (id, key) = spill_disk_only_checkpoint(&mut engine, &mut store, 8000 + idx * 64);
            assert!(store.reuse(id, false));
            let canonical = state_path(key);
            let valid_bytes = std::fs::read(&canonical).expect("read valid state file");
            if corrupt_header {
                std::fs::write(&canonical, b"corrupt-header").expect("corrupt header");
            } else {
                let mut corrupted = valid_bytes.clone();
                let last = corrupted.len() - 1;
                corrupted[last] ^= 0xFF;
                std::fs::write(&canonical, &corrupted).expect("corrupt payload checksum");
            }

            let swap_file = tier.manager.root().join(format!("valid-swap-{idx}"));
            std::fs::write(&swap_file, &valid_bytes).expect("write valid replacement");
            let swap_src = swap_file.clone();
            let swap_dst = canonical.clone();
            tier.manager
                .set_relabel_after_open_hook_for_test(Some(Box::new(move || {
                    std::fs::rename(&swap_src, &swap_dst).expect("swap valid replacement");
                })));

            engine.promote_disk_checkpoint(&store, id);
            let deadline = Instant::now() + Duration::from_secs(5);
            while engine.writing() {
                assert!(engine.await_landing(deadline));
                let _ = engine.poll_offload(&mut store);
            }
            tier.manager.set_relabel_after_open_hook_for_test(None);

            assert!(
                store.get(id).is_none(),
                "stale disk-only entry must be invalidated in store"
            );
            assert_eq!(
                std::fs::read(&canonical).expect("valid replacement file must stay on disk"),
                valid_bytes,
                "poll_offload must preserve replacement file on disk (corrupt_header={corrupt_header})"
            );
            assert!(
                tier.manager.contains_in(&key, ColdGroup::DFlash2State),
                "replacement index entry must stay intact (corrupt_header={corrupt_header})"
            );
            let _ = tier.manager.drain(Duration::from_secs(5));
        }

        // 2. Defensive check: even if a failed relabel landing arrives with
        //    `preserved: false, replaced: false` (e.g. SourceUnavailable),
        //    `poll_offload` MUST NOT call `manager.remove(&key)` by key!
        let (id3, key3) = spill_disk_only_checkpoint(&mut engine, &mut store, 8200);
        let canonical3 = state_path(key3);
        let valid_bytes3 = std::fs::read(&canonical3).expect("read valid file 3");
        engine.pending_relabel = Some(PendingRelabel {
            id: id3,
            key: key3,
            _hold: None,
            discarded: false,
        });
        engine
            .relabel_tx
            .send(StateRelabelLanded {
                key: key3,
                ok: false,
                bytes: 0,
                preserved: false,
                replaced: false,
                committed_identity: None,
            })
            .expect("send failed relabel landing");
        let poll3 = engine.poll_offload(&mut store);
        assert!(poll3.landed);
        assert_eq!(poll3.state_failed_id, Some(id3));
        assert!(
            store.get(id3).is_none(),
            "stale disk-only entry must be removed from in-memory store"
        );
        assert_eq!(
            std::fs::read(&canonical3).expect("file 3 must NEVER be unlinked by key"),
            valid_bytes3
        );
        assert!(
            tier.manager.contains_in(&key3, ColdGroup::DFlash2State),
            "index entry for key3 must NEVER be removed by key on failed relabel"
        );

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Finding 3 (final review): When disk-only Anchor A hits a transient
    /// `PermissionDenied` during `chain_step`, it enters `verify_backoff` so
    /// healthy Anchor B can immediately persist to `Durable` during A's backoff
    /// (without returning `PersistStatus::Busy`), `next_verify_retry_at` /
    /// `next_retry_at` expose A's retry deadline, and once backoff expires and
    /// permissions are restored, `chain_step` settles A to `chain_owed == false`.
    #[cfg(unix)]
    #[test]
    fn transient_verify_backoff_does_not_stall_healthy_anchor_and_recovers_after_backoff() {
        use std::os::unix::fs::PermissionsExt;

        struct RestoreDirMode(std::path::PathBuf);
        impl Drop for RestoreDirMode {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
            }
        }

        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(16, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-verify-backoff-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-verify-backoff".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let backoff = Duration::from_millis(350);
        engine.set_relabel_retry_backoff_for_test(backoff);
        let mut store = HybridStateStore::<DummyState>::new(block_size);

        // 1. Spill disk-only Anchor A and settle it on SSD.
        let tokens_a: Vec<u32> = (9000u32..9032u32).collect();
        let id_a = store
            .insert(
                Lineage::text(&tokens_a, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert A")
            .id;
        let alloc_a = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
        let _pins_a = seed_cached_blocks(&pool, &alloc_a, &tokens_a, block_size);
        let kv_a = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc_a),
        };
        assert_eq!(
            engine.stage(&mut store, id_a, MakeRoom::Evict, false, ()),
            Staged::Started
        );
        drive_persist_durable(&mut engine, &mut store, &kv_a, id_a, true);
        assert!(store.get(id_a).unwrap().ram().is_none());
        let key_a = store.get(id_a).unwrap().disk().unwrap().key;
        let state_path_a = tier.manager.root().join(format!(
            "{}.{}.safetensors",
            key_a.to_hex(),
            ColdGroup::DFlash2State.label()
        ));
        let root_dir = tier.manager.root().to_path_buf();

        // 2. Mark A `chain_owed = true` and trigger real Unix `PermissionDenied`
        //    during `chain_step` -> A enters `verify_backoff`.
        store.disk_mut(id_a).unwrap().chain_owed = true;
        {
            let _restore = RestoreDirMode(root_dir.clone());
            std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
                .expect("chmod 0o000");
            if std::fs::metadata(&state_path_a).is_ok() {
                drop(_restore);
                let _ = tier.close(Instant::now() + Duration::from_secs(5));
                let _ = std::fs::remove_dir_all(&temp_root);
                return;
            }
            let step1 = engine.chain_step(&mut store, &kv_a, Instant::now());
            assert!(step1.deferred_unverified);
            assert_eq!(step1.offload_failures, 1);
            assert!(store.get(id_a).unwrap().disk().unwrap().chain_owed);

            // Second `chain_step` during backoff must skip A (no busy spin!).
            let step2 = engine.chain_step(&mut store, &kv_a, Instant::now());
            assert_eq!(step2, EngineChainStep::default());
        }

        let retry_at = engine
            .next_verify_retry_at(&store)
            .expect("verify_backoff must publish retry deadline");
        assert_eq!(engine.next_retry_at(&store), Some(retry_at));

        // 3. While A is STILL `chain_owed == true` and waiting out its backoff,
        //    healthy Anchor B MUST persist immediately to `Durable` (NOT Busy!).
        let tokens_b: Vec<u32> = (9100u32..9132u32).collect();
        let id_b = store
            .insert(
                Lineage::text(&tokens_b, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert B")
            .id;
        let alloc_b = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
        let _pins_b = seed_cached_blocks(&pool, &alloc_b, &tokens_b, block_size);
        let kv_b = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc_b),
        };
        let first_b = engine.persist(&mut store, Some(&kv_b), id_b, true, ());
        assert_ne!(
            first_b.status,
            PersistStatus::Busy,
            "backed-off Anchor A must NOT stall healthy Anchor B with PersistStatus::Busy"
        );
        drive_persist_durable(&mut engine, &mut store, &kv_b, id_b, true);
        assert!(
            store
                .get(id_b)
                .unwrap()
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "Anchor B must reach Durable during Anchor A's backoff"
        );
        assert!(
            store.get(id_a).unwrap().disk().unwrap().chain_owed,
            "Anchor A must still be waiting on its backoff when Anchor B finishes"
        );

        // 4. Once A's backoff expires, `chain_step` settles A to `chain_owed == false`
        //    and clears `next_verify_retry_at` / `next_retry_at`!
        let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
        std::thread::sleep(wait);
        let recovered = engine.chain_step(&mut store, &kv_a, Instant::now());
        assert!(recovered.step.landed_all);
        assert!(!recovered.deferred_unverified);
        assert!(!store.get(id_a).unwrap().disk().unwrap().chain_owed);
        assert_eq!(engine.next_verify_retry_at(&store), None);
        assert_eq!(engine.next_retry_at(&store), None);

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Round 2 Finding 2: A discarded relabel whose atomic `rename` succeeded
    /// before `sync_dir` failed (`ok: false, committed_identity: Some(id)`)
    /// MUST clean up the discarded file by `FileIdentity` (preventing restart
    /// adoption), retry with backoff on transient `PermissionDenied` (even if
    /// `sync_dir` tripped `tracked_failed`), and leave any concurrent
    /// replacement with a different `FileIdentity` 100% untouched.
    #[cfg(unix)]
    #[test]
    fn discarded_relabel_post_rename_sync_dir_failure_cleans_up_by_identity_and_retries_eacces() {
        use std::os::unix::fs::PermissionsExt;

        struct RestoreDirMode(std::path::PathBuf);
        impl Drop for RestoreDirMode {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
            }
        }

        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(16, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-discarded-sync-dir-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp =
            ColdCacheFingerprint::from_components([b"state-disk-discarded-sync-dir".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let backoff = Duration::from_millis(80);
        engine.set_relabel_retry_backoff_for_test(backoff);
        let mut store = HybridStateStore::<DummyState>::new(block_size);

        let state_path = |key: ColdCacheKey| {
            tier.manager.root().join(format!(
                "{}.{}.safetensors",
                key.to_hex(),
                ColdGroup::DFlash2State.label()
            ))
        };
        let spill_checkpoint = |engine: &mut StateDiskEngine<DummyCodec>,
                                store: &mut HybridStateStore<DummyState>,
                                tok_start: u32| {
            let tokens: Vec<u32> = (tok_start..tok_start + 32).collect();
            let id = store
                .insert(
                    Lineage::text(&tokens, 0),
                    DummyState(256),
                    StateClass::Checkpoint,
                )
                .expect("insert checkpoint")
                .id;
            let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
            let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
            let kv = KvPoolHandle {
                pool: Arc::clone(&pool),
                allocator: Arc::clone(&alloc),
            };
            assert_eq!(
                engine.stage(store, id, MakeRoom::Evict, false, ()),
                Staged::Started
            );
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                engine.poll_offload(store);
                let _ = engine.chain_step(store, &kv, Instant::now());
                if store
                    .get(id)
                    .and_then(|e| e.disk())
                    .is_some_and(|c| c.landed && !c.chain_owed)
                {
                    break;
                }
                assert!(engine.await_landing(deadline), "checkpoint spill timed out");
            }
            let key = store.get(id).unwrap().disk().unwrap().key;
            (id, key)
        };

        let root_dir = tier.manager.root().to_path_buf();

        // Case 1: Real post-rename `sync_dir` failure (ENOSPC) on an in-flight
        // discarded relabel -> `poll_offload` immediately cleans up the
        // renamed file by `FileIdentity`.
        {
            let (id, key) = spill_checkpoint(&mut engine, &mut store, 9200);
            let old_id = tier
                .manager
                .file_identity_for_test(&key, ColdGroup::DFlash2State)
                .expect("old id");
            let (sync_entered_tx, sync_entered_rx) = std::sync::mpsc::channel();
            let (sync_release_tx, sync_release_rx) = std::sync::mpsc::channel();
            let sync_release_rx = Mutex::new(sync_release_rx);
            tier.manager
                .set_dir_sync_override_for_test(Some(Box::new(move || {
                    let _ = sync_entered_tx.send(());
                    let _ = sync_release_rx.lock().unwrap().recv();
                    Err(std::io::Error::from_raw_os_error(libc::ENOSPC))
                })));

            assert!(store.reuse(id, false));
            engine.promote_disk_checkpoint(&store, id);
            sync_entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("writer reached post-rename sync_dir");
            let renamed_id = tier
                .manager
                .file_identity_for_test(&key, ColdGroup::DFlash2State)
                .expect("renamed id");
            assert_ne!(
                renamed_id, old_id,
                "rename must have published a new inode before sync_dir ran"
            );

            // Simulate the discard arriving while `sync_dir` is failing and the
            // renamed file is still live on disk (e.g. discard could not unlink
            // before rename or before sync_dir finished).
            engine.pending_relabel.as_mut().unwrap().discarded = true;
            store.remove(id);
            let _ = sync_release_tx.send(());

            let deadline = Instant::now() + Duration::from_secs(5);
            while engine.writing() {
                assert!(engine.await_landing(deadline));
                let _ = engine.poll_offload(&mut store);
            }
            tier.manager.set_dir_sync_override_for_test(None);

            assert!(
                !state_path(key).exists(),
                "discarded post-rename sync_dir-failed file must be unlinked immediately"
            );
            assert!(
                !tier.manager.contains_in(&key, ColdGroup::DFlash2State),
                "discarded post-rename sync_dir-failed key must be de-indexed"
            );
            assert_eq!(engine.next_discard_cleanup_retry_at(), None);
        }

        // Case 2: Immediate removal hits transient `PermissionDenied` on a
        // discarded post-rename `sync_dir` failure -> queued in
        // `pending_discard_cleanups`, published via `next_retry_at`, and
        // cleaned up cleanly after backoff once permissions return.
        {
            let (id, key) = spill_checkpoint(&mut engine, &mut store, 9300);
            let (sync_entered_tx, sync_entered_rx) = std::sync::mpsc::channel();
            let (sync_release_tx, sync_release_rx) = std::sync::mpsc::channel();
            let sync_release_rx = Mutex::new(sync_release_rx);
            tier.manager
                .set_dir_sync_override_for_test(Some(Box::new(move || {
                    let _ = sync_entered_tx.send(());
                    let _ = sync_release_rx.lock().unwrap().recv();
                    Err(std::io::Error::from_raw_os_error(libc::ENOSPC))
                })));

            assert!(store.reuse(id, false));
            engine.promote_disk_checkpoint(&store, id);
            sync_entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("writer reached post-rename sync_dir for EACCES test");
            engine.pending_relabel.as_mut().unwrap().discarded = true;
            store.remove(id);
            let _ = sync_release_tx.send(());

            // Wait for landing to arrive on `relabel_rx` without polling yet.
            let deadline = Instant::now() + Duration::from_secs(5);
            assert!(engine.await_landing(deadline));
            tier.manager.set_dir_sync_override_for_test(None);

            {
                let _restore = RestoreDirMode(root_dir.clone());
                std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
                    .expect("chmod 0o000");
                if std::fs::metadata(state_path(key)).is_ok() {
                    drop(_restore);
                    let _ = tier.close(Instant::now() + Duration::from_secs(5));
                    let _ = std::fs::remove_dir_all(&temp_root);
                    return;
                }
                let _ = engine.poll_offload(&mut store);
                assert!(
                    engine.next_discard_cleanup_retry_at().is_some(),
                    "failed discard cleanup must schedule backoff retry"
                );
                assert_eq!(
                    engine.next_retry_at(&store),
                    engine.next_discard_cleanup_retry_at(),
                    "next_retry_at must expose pending_discard_cleanups deadline"
                );
            }
            // Permissions restored: file still exists before backoff elapses.
            assert!(state_path(key).exists());
            let retry_at = engine
                .next_discard_cleanup_retry_at()
                .expect("cleanup retry deadline");
            let wait =
                retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
            std::thread::sleep(wait);
            let _ = engine.poll_offload(&mut store);
            assert!(
                !state_path(key).exists(),
                "discarded file must be unlinked on backoff retry once EACCES clears"
            );
            assert!(!tier.manager.contains_in(&key, ColdGroup::DFlash2State));
            assert_eq!(engine.next_discard_cleanup_retry_at(), None);
            assert_eq!(engine.next_retry_at(&store), None);
        }

        // Case 3: Concurrent replacement with a DIFFERENT `FileIdentity` arrives
        // while a discarded post-rename `sync_dir`-failed cleanup (even one
        // whose `sync_dir` returned non-space `EIO`, tripping `tracked_failed`!)
        // is waiting on backoff -> retry sees `AlreadyGoneOrReplaced`, leaves
        // the replacement 100% untouched, and clears `pending_discard_cleanups`!
        {
            let (id, key) = spill_checkpoint(&mut engine, &mut store, 9400);
            let (sync_entered_tx, sync_entered_rx) = std::sync::mpsc::channel();
            let (sync_release_tx, sync_release_rx) = std::sync::mpsc::channel();
            let sync_release_rx = Mutex::new(sync_release_rx);
            tier.manager
                .set_dir_sync_override_for_test(Some(Box::new(move || {
                    let _ = sync_entered_tx.send(());
                    let _ = sync_release_rx.lock().unwrap().recv();
                    Err(std::io::Error::other("injected non-space sync_dir EIO"))
                })));

            assert!(store.reuse(id, false));
            engine.promote_disk_checkpoint(&store, id);
            sync_entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("writer reached post-rename sync_dir for replacement test");
            let discarded_id = tier
                .manager
                .file_identity_for_test(&key, ColdGroup::DFlash2State)
                .expect("discarded renamed id");
            engine.pending_relabel.as_mut().unwrap().discarded = true;
            store.remove(id);
            let _ = sync_release_tx.send(());

            let deadline = Instant::now() + Duration::from_secs(5);
            assert!(engine.await_landing(deadline));
            tier.manager.set_dir_sync_override_for_test(None);

            // Force initial cleanup into `pending_discard_cleanups` under chmod 0o000.
            {
                let _restore = RestoreDirMode(root_dir.clone());
                std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
                    .expect("chmod 0o000");
                let _ = engine.poll_offload(&mut store);
                assert!(
                    !engine.writable(),
                    "non-space sync_dir EIO must trip tracked_failed"
                );
                assert!(
                    engine.next_discard_cleanup_retry_at().is_some(),
                    "pending discard cleanup must still schedule retry even after tracked_failed"
                );
            }

            // Swap a fresh replacement file (new inode / different FileIdentity)
            // onto the canonical path BEFORE the deferred cleanup retry fires.
            let replacement_bytes = b"concurrent-replacement-after-discard".to_vec();
            let swap = root_dir.join("swap-replacement-discard-test");
            std::fs::write(&swap, &replacement_bytes).expect("write swap");
            std::fs::rename(&swap, state_path(key)).expect("swap replacement");
            let replacement_id = tier
                .manager
                .file_identity_for_test(&key, ColdGroup::DFlash2State)
                .expect("replacement id");
            assert_ne!(replacement_id, discarded_id);

            let retry_at = engine
                .next_discard_cleanup_retry_at()
                .expect("cleanup retry deadline");
            let wait =
                retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
            std::thread::sleep(wait);
            let _ = engine.poll_offload(&mut store);

            assert_eq!(
                std::fs::read(state_path(key)).expect("replacement must remain intact"),
                replacement_bytes,
                "deferred discard cleanup must NEVER delete a replacement with a different FileIdentity"
            );
            assert!(
                tier.manager.contains_in(&key, ColdGroup::DFlash2State),
                "replacement index entry must remain intact"
            );
            assert_eq!(engine.next_discard_cleanup_retry_at(), None);
            assert_eq!(engine.next_retry_at(&store), None);
        }

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Round 2 Finding 3: When a landed anchor (`chain_owed == false`) hits a
    /// pure transient `PermissionDenied` during `persist` (`outcome.missing` is
    /// empty), `persist` MUST mark `chain_owed = true`, insert into
    /// `verify_backoff`, and publish `next_retry_at` so an idle retry after
    /// backoff re-verifies the anchor cleanly (`chain_owed == false`,
    /// `next_retry_at == None`) once permissions recover.
    #[cfg(unix)]
    #[test]
    fn pure_transient_stat_error_in_persist_schedules_idle_verify_retry_and_recovers() {
        use std::os::unix::fs::PermissionsExt;

        struct RestoreDirMode(std::path::PathBuf);
        impl Drop for RestoreDirMode {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
            }
        }

        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(16, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-persist-pure-eacces-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp =
            ColdCacheFingerprint::from_components([b"state-disk-persist-pure-eacces".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let backoff = Duration::from_millis(120);
        engine.set_relabel_retry_backoff_for_test(backoff);
        let mut store = HybridStateStore::<DummyState>::new(block_size);

        let tokens: Vec<u32> = (9600u32..9632u32).collect();
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert")
            .id;
        let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };
        drive_persist_durable(&mut engine, &mut store, &kv, id, true);
        let copy = store.get(id).unwrap().disk().copied().unwrap();
        assert!(copy.landed && !copy.chain_owed);
        let state_path = tier.manager.root().join(format!(
            "{}.{}.safetensors",
            copy.key.to_hex(),
            ColdGroup::DFlash2State.label()
        ));
        let root_dir = tier.manager.root().to_path_buf();

        // Hit pure `PermissionDenied` during `persist` on the landed,
        // non-`chain_owed` copy (no missing blocks, only unverified).
        {
            let _restore = RestoreDirMode(root_dir.clone());
            std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
                .expect("chmod 0o000");
            if std::fs::metadata(&state_path).is_ok() {
                drop(_restore);
                let _ = tier.close(Instant::now() + Duration::from_secs(5));
                let _ = std::fs::remove_dir_all(&temp_root);
                return;
            }
            let step = engine.persist(&mut store, Some(&kv), id, true, ());
            assert_eq!(step.status, PersistStatus::Refused);
            assert!(step.resync);
            assert_eq!(step.invalidations, 0);
            assert_eq!(step.offload_failures, 1);
            assert!(
                store.get(id).unwrap().disk().unwrap().chain_owed,
                "pure transient stat error in persist must set chain_owed = true"
            );
        }

        let retry_at = engine
            .next_verify_retry_at(&store)
            .expect("pure transient stat error in persist must publish verify_backoff");
        assert_eq!(engine.next_retry_at(&store), Some(retry_at));

        // During backoff, `chain_step` skips without spinning.
        assert_eq!(
            engine.chain_step(&mut store, &kv, Instant::now()),
            EngineChainStep::default()
        );

        // Once backoff elapses, idle `chain_step` re-verifies cleanly to
        // `chain_owed == false` and clears `next_retry_at`.
        let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
        std::thread::sleep(wait);
        let recovered = engine.chain_step(&mut store, &kv, Instant::now());
        assert!(recovered.step.landed_all);
        assert!(!recovered.deferred_unverified);
        assert!(!store.get(id).unwrap().disk().unwrap().chain_owed);
        assert_eq!(engine.next_verify_retry_at(&store), None);
        assert_eq!(engine.next_retry_at(&store), None);
        assert_eq!(
            engine.persist(&mut store, Some(&kv), id, true, ()).status,
            PersistStatus::Durable
        );

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Round 3 Finding 3: When an already-landed anchor with all KV blocks on
    /// disk enters `verify_backoff` due to transient `PermissionDenied`, and
    /// an unrelated non-space write failure trips `tracked_failed`
    /// (`!engine.writable()` while `!tier.is_closed()`), `next_verify_retry_at`
    /// and `next_retry_at` MUST still publish the read-only verification retry
    /// deadline, and once `PermissionDenied` + backoff clear, `chain_step`
    /// completes read-only `verify_live_and_touch` (`chain_owed == false`) —
    /// while any anchor with a genuinely missing KV block fails cleanly when
    /// `!engine.writable()`, and `tier.close` clears `next_verify_retry_at`.
    #[cfg(unix)]
    #[test]
    fn verify_backoff_remains_scheduled_and_completes_read_only_after_tracked_failed() {
        use std::os::unix::fs::PermissionsExt;

        struct RestoreDirMode(std::path::PathBuf);
        impl Drop for RestoreDirMode {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
            }
        }

        let block_size = 16u32;
        let (pool, _cfg) = test_kv_pool(16, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root = std::env::temp_dir().join(format!(
            "state-disk-verify-after-tracked-failed-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([
            b"state-disk-verify-after-tracked-failed".as_slice()
        ]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            DummyCodec,
        )
        .expect("engine");
        let backoff = Duration::from_millis(200);
        engine.set_relabel_retry_backoff_for_test(backoff);
        let mut store = HybridStateStore::<DummyState>::new(block_size);

        // 1. Land Anchor A (ordinary, intact state + KV chain on SSD) and an
        //    unrelated Checkpoint B we will use to trip `tracked_failed`.
        let tokens_a: Vec<u32> = (9700u32..9732u32).collect();
        let id_a = store
            .insert(
                Lineage::text(&tokens_a, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert A")
            .id;
        let alloc_a = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
        let _pins_a = seed_cached_blocks(&pool, &alloc_a, &tokens_a, block_size);
        let kv_a = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc_a),
        };
        assert_eq!(
            engine.stage(&mut store, id_a, MakeRoom::Evict, false, ()),
            Staged::Started
        );
        drive_persist_durable(&mut engine, &mut store, &kv_a, id_a, true);
        let key_a = store.get(id_a).unwrap().disk().unwrap().key;
        let state_path_a = tier.manager.root().join(format!(
            "{}.{}.safetensors",
            key_a.to_hex(),
            ColdGroup::DFlash2State.label()
        ));

        let tokens_b: Vec<u32> = (9800u32..9832u32).collect();
        let id_b = store
            .insert(
                Lineage::text(&tokens_b, 0),
                DummyState(256),
                StateClass::Checkpoint,
            )
            .expect("insert B")
            .id;
        let alloc_b = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
        let _pins_b = seed_cached_blocks(&pool, &alloc_b, &tokens_b, block_size);
        let kv_b = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc_b),
        };
        assert_eq!(
            engine.stage(&mut store, id_b, MakeRoom::Evict, false, ()),
            Staged::Started
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            engine.poll_offload(&mut store);
            let _ = engine.chain_step(&mut store, &kv_b, Instant::now());
            if store
                .get(id_b)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && !c.chain_owed)
            {
                break;
            }
            assert!(
                engine.await_landing(deadline),
                "checkpoint B spill timed out"
            );
        }

        // 2. Put Anchor A into `verify_backoff` via transient `PermissionDenied`.
        let root_dir = tier.manager.root().to_path_buf();
        store.disk_mut(id_a).unwrap().chain_owed = true;
        {
            let _restore = RestoreDirMode(root_dir.clone());
            std::fs::set_permissions(&root_dir, std::fs::Permissions::from_mode(0o000))
                .expect("chmod 0o000");
            if std::fs::metadata(&state_path_a).is_ok() {
                drop(_restore);
                let _ = tier.close(Instant::now() + Duration::from_secs(5));
                let _ = std::fs::remove_dir_all(&temp_root);
                return;
            }
            let step = engine.chain_step(&mut store, &kv_a, Instant::now());
            assert!(step.deferred_unverified);
            assert!(store.get(id_a).unwrap().disk().unwrap().chain_owed);
        }
        let retry_at = engine
            .next_verify_retry_at(&store)
            .expect("Anchor A must enter verify_backoff");

        // 3. Trip `tracked_failed` via an unrelated non-space `sync_dir` EIO on
        //    Checkpoint B's relabel (`!engine.writable()`, `!tier.is_closed()`).
        tier.manager
            .set_dir_sync_override_for_test(Some(Box::new(|| {
                Err(std::io::Error::other("injected unrelated sync_dir EIO"))
            })));
        assert!(store.reuse(id_b, false));
        engine.promote_disk_checkpoint(&store, id_b);
        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.writing() {
            assert!(engine.await_landing(deadline));
            let _ = engine.poll_offload(&mut store);
        }
        tier.manager.set_dir_sync_override_for_test(None);

        assert!(!engine.writable(), "unrelated EIO must trip tracked_failed");
        assert!(!tier.is_closed(), "tier must remain unclosed");
        assert_eq!(
            engine.next_verify_retry_at(&store),
            Some(retry_at),
            "read-only verify retry deadline must remain scheduled after tracked_failed"
        );
        assert_eq!(
            engine.next_retry_at(&store),
            Some(retry_at),
            "next_retry_at must keep publishing verify_backoff after tracked_failed"
        );

        // 4. An entry with a genuinely missing KV block fails cleanly in
        //    `chain_step` when `!engine.writable()` without blocking Anchor A.
        let tokens_c: Vec<u32> = (9900u32..9932u32).collect();
        let id_c = store
            .insert(
                Lineage::text(&tokens_c, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert C")
            .id;
        let alloc_c = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
        let _pins_c = seed_cached_blocks(&pool, &alloc_c, &tokens_c, block_size);
        let kv_c = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc_c),
        };
        let key_c = engine.state_key(store.get(id_c).unwrap()).unwrap();
        store.set_disk(
            id_c,
            Some(DiskCopy {
                key: key_c,
                bytes: 256,
                landed: false,
                chain_owed: true,
                window_begin: 0,
            }),
        );
        let missing_step = engine.chain_step(&mut store, &kv_c, Instant::now());
        assert!(
            missing_step.step.failed,
            "missing KV block requiring upload must fail cleanly when !writable()"
        );
        assert!(store.get(id_c).unwrap().disk().is_none());

        // 5. Once Anchor A's backoff expires, idle `Tick::Full` runs read-only
        //    `verify_live_and_touch` and settles `chain_owed == false`!
        let wait = retry_at.saturating_duration_since(Instant::now()) + Duration::from_millis(20);
        std::thread::sleep(wait);
        let tick_out = engine.tick(&mut store, Some(&kv_a), Tick::Full { command_pages: 0 });
        assert!(
            tick_out.progressed,
            "idle Tick::Full must complete read-only verification after tracked_failed"
        );
        let copy_a = store
            .get(id_a)
            .and_then(Entry::disk)
            .copied()
            .expect("Anchor A remains intact on disk");
        assert!(copy_a.landed && !copy_a.chain_owed);
        assert_eq!(engine.next_verify_retry_at(&store), None);
        assert_eq!(engine.next_retry_at(&store), None);

        // 6. Once `tier.close` runs (`tier.is_closed()`), `next_verify_retry_at`
        //    returns `None` even if an entry was backed off.
        store.disk_mut(id_a).unwrap().chain_owed = true;
        engine
            .verify_backoff
            .insert(id_a, Instant::now() + Duration::from_secs(60));
        assert!(engine.next_verify_retry_at(&store).is_some());
        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        assert!(tier.is_closed());
        assert_eq!(engine.next_verify_retry_at(&store), None);

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    struct CappedCodec;

    impl StateDiskCodec for CappedCodec {
        type State = DummyState;
        type EncodeCtx<'a> = ();

        const STOP_CHAIN_AT_DEADLINE: bool = false;
        const MAX_CHAIN_CAPTURES_PER_TICK: Option<usize> = Some(3);

        fn encode_into(
            &self,
            _ctx: (),
            _spans: &[u64],
            _entry: &Entry<DummyState>,
            _state: &DummyState,
            into: &mut [u8],
        ) -> Option<u32> {
            into.fill(0x5A);
            Some(0)
        }

        fn adopt_copy(&self, spans: &[u64], _label: &ColdStateLabel) -> Option<(u64, u32)> {
            Some((spans.iter().sum(), 0))
        }
    }

    #[test]
    fn chain_step_respects_max_captures_per_tick_at_deadline_and_drains_past_cap_on_future_deadline()
     {
        let block_size = 16u32;
        let total_blocks = 8u32;
        let (pool, _cfg) = test_kv_pool(16, block_size);
        let blk_bytes = probe_kv_block_disk_bytes(&pool, block_size);

        let temp_root =
            std::env::temp_dir().join(format!("state-disk-chain-cap-{}", uuid::Uuid::new_v4()));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache dir");

        let fp = ColdCacheFingerprint::from_components([b"state-disk-chain-cap".as_slice()]);
        let id_fn = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let tier = open_disk_tier(&opts, id_fn, 256).expect("open persistent tier");
        let mut engine = StateDiskEngine::new(
            Arc::clone(&tier),
            vec![256],
            "dummy:v1".to_string(),
            blk_bytes,
            CappedCodec,
        )
        .expect("engine");

        let mut store = HybridStateStore::<DummyState>::new(block_size);
        let tokens: Vec<u32> = (500u32..500u32 + total_blocks * block_size).collect();
        let id = store
            .insert(
                Lineage::text(&tokens, 0),
                DummyState(256),
                StateClass::Ordinary,
            )
            .expect("insert entry")
            .id;

        let alloc = Arc::new(Mutex::new(BlockAllocator::new(16, 16, block_size)));
        let _pins = seed_cached_blocks(&pool, &alloc, &tokens, block_size);
        let kv = KvPoolHandle {
            pool: Arc::clone(&pool),
            allocator: Arc::clone(&alloc),
        };

        // 1. Stage ONLY the state blob (pass `kv: None`) and wait for it to land so all 8 KV
        //    blocks remain owed while the writer queue is completely free.
        let started = engine.persist(&mut store, None, id, true, ());
        assert_eq!(started.status, PersistStatus::Started);
        let wait_dl = Instant::now() + Duration::from_secs(5);
        while engine.writing() {
            assert!(engine.await_landing(wait_dl));
            let _ = engine.poll_offload(&mut store);
        }
        assert!(
            store
                .get(id)
                .and_then(Entry::disk)
                .is_some_and(|c| c.landed && c.chain_owed),
            "state blob must have landed with full KV chain still owed"
        );
        assert!(tier.manager.has_block_room());

        // 2. With `deadline = Instant::now()`, `chain_step` must enqueue at most
        //    `MAX_CHAIN_CAPTURES_PER_TICK` (3) blocks even though writer slots stay free.
        let capped = engine.chain_step(&mut store, &kv, Instant::now());
        assert_eq!(
            capped.step.enqueued, 3,
            "elapsed deadline must stop chain_step at MAX_CHAIN_CAPTURES_PER_TICK"
        );
        assert!(!capped.step.landed_all && !capped.step.failed);

        // Drain those 3 blocks so 5 blocks (> cap 3) remain owed and writer slots are free again.
        assert!(tier.manager.drain(Duration::from_secs(5)));
        let _ = engine.poll_offload(&mut store);
        assert!(tier.manager.has_block_room());

        // 3. With a future deadline (e.g. `flush()`), `chain_step` must drain all 5 remaining
        //    blocks in a single tick without throttling at the cap.
        let unthrottled =
            engine.chain_step(&mut store, &kv, Instant::now() + Duration::from_secs(5));
        assert_eq!(
            unthrottled.step.enqueued, 5,
            "future deadline must enqueue all remaining blocks past MAX_CHAIN_CAPTURES_PER_TICK"
        );
        assert!(!unthrottled.step.failed);

        assert!(tier.manager.drain(Duration::from_secs(5)));
        let _ = engine.poll_offload(&mut store);
        let done = engine.chain_step(&mut store, &kv, Instant::now());
        assert!(done.step.landed_all && !done.step.failed);
        assert!(
            store
                .get(id)
                .and_then(Entry::disk)
                .is_some_and(|c| c.landed && !c.chain_owed)
        );

        let _ = tier.close(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn write_behind_step_drains_due_points_oldest_first_skipping_in_use_and_stopping_at_future() {
        let mut store = HybridStateStore::<DummyState>::new(16);
        let insert = |store: &mut HybridStateStore<DummyState>, base: u32| -> EntryId {
            let tokens: Vec<u32> = (base..base + 32).collect();
            store
                .insert(
                    Lineage::text(&tokens, 0),
                    DummyState(64),
                    StateClass::Ordinary,
                )
                .expect("insert")
                .id
        };
        let p_in_use = insert(&mut store, 100);
        let p_old = insert(&mut store, 200);
        let p_mid = insert(&mut store, 300);
        let p_future = insert(&mut store, 400);

        let mut wb = WriteBehind::new(true);
        wb.record_published(&store, true, true, p_in_use, 32, 0.0, false); // due at 10.0
        wb.record_published(&store, true, true, p_old, 32, 1.0, false); // due at 11.0
        wb.record_published(&store, true, true, p_mid, 32, 2.0, false); // due at 12.0
        wb.record_published(&store, true, true, p_future, 32, 15.0, false); // due at 25.0
        assert_eq!(wb.snapshot().waiting, 4);

        // 1. At t = 20.0: `p_in_use` is skipped, so the oldest eligible due point is `p_old`.
        //    If `p_old` stalls (`Started`), `p_mid` must wait behind it.
        let mut seen = Vec::new();
        let settled = wb.step(
            &mut seen,
            20.0,
            0,
            false,
            true,
            |_, id| id == p_in_use,
            |_, _| true,
            |log, id, _| {
                log.push(id);
                PersistStatus::Started
            },
        );
        assert!(!settled);
        assert_eq!(
            seen,
            vec![p_old],
            "oldest due non-in-use point must run first"
        );
        assert_eq!(wb.stopped(), Stop::Stalled);
        assert_eq!(wb.snapshot().waiting, 4);

        // 2. Once `persist` settles points immediately, due points drain oldest-first (`p_old`
        //    before `p_mid`), while `p_in_use` and `p_future` remain queued.
        seen.clear();
        let settled = wb.step(
            &mut seen,
            20.0,
            0,
            false,
            true,
            |_, id| id == p_in_use,
            |_, _| true,
            |log, id, _| {
                log.push(id);
                PersistStatus::Durable
            },
        );
        assert!(settled);
        assert_eq!(seen, vec![p_old, p_mid]);
        assert_eq!(wb.stopped(), Stop::None);
        assert_eq!(wb.snapshot().durable, 2);
        assert_eq!(wb.snapshot().waiting, 2);
    }

    #[test]
    fn write_behind_step_does_not_starve_older_persistent_head_under_continuous_arrivals() {
        let mut store = HybridStateStore::<DummyState>::new(16);
        let insert = |store: &mut HybridStateStore<DummyState>, base: u32| -> EntryId {
            let tokens: Vec<u32> = (base..base + 32).collect();
            store
                .insert(
                    Lineage::text(&tokens, 0),
                    DummyState(64),
                    StateClass::Ordinary,
                )
                .expect("insert")
                .id
        };
        let older_head = insert(&mut store, 100);
        let initial_newer = insert(&mut store, 200);

        let mut wb = WriteBehind::new(true);
        // Queue an older persistent prompt head followed by a newer point.
        wb.record_published(&store, true, true, older_head, 32, 0.0, true); // due at 10.0
        wb.record_published(&store, true, true, initial_newer, 32, 1.0, false); // due at 11.0

        // Simulate a 1-slot writer that settles at most one point per tick (returning `Busy`
        // for any second attempt in the same tick) while a brand-new point keeps arriving
        // every tick and becoming due. Under newest-first order, `older_head` would starve
        // indefinitely; under FIFO publication order, it lands immediately.
        let mut landed: Vec<(EntryId, bool)> = Vec::new();
        for tick in 0..8u32 {
            let publish_t = 2.0 + tick as f64;
            let arrival = insert(&mut store, 300 + tick * 64);
            wb.record_published(&store, true, true, arrival, 32, publish_t, false);

            let now = publish_t + DELAY_SECONDS;
            let mut slot_used = false;
            wb.step(
                &mut landed,
                now,
                0,
                false,
                true,
                |_, _| false,
                |_, _| true,
                |log, id, head| {
                    if slot_used {
                        PersistStatus::Busy
                    } else {
                        slot_used = true;
                        log.push((id, head));
                        PersistStatus::Durable
                    }
                },
            );
        }

        assert_eq!(
            landed.first().copied(),
            Some((older_head, true)),
            "older due persistent prompt head must land first instead of starving behind newer arrivals"
        );
        assert_eq!(
            landed.get(1).copied(),
            Some((initial_newer, false)),
            "subsequent due points must continue draining in FIFO publication order"
        );
    }
}
