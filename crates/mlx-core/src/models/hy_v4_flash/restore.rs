//! Asynchronous `WaitingForSsd` SSD restore for Hy4-flash (`hy_v4_flash`).
//!
//! Two parallel background tracks — ZERO MLX calls off-thread, ZERO model-thread
//! blocking SSD I/O:
//!
//! ```text
//! prepare_scheduled_prefix
//!   ├─ Track A (KV blocks):  adapter.begin_chain_prefetch(...) -> ChainPrefetch
//!   └─ Track B (HY4S + HY4G): std::thread reading raw bytes via ColdCacheManager -> mpsc
//!
//! poll_scheduled_restore (non-blocking per pass)
//!   ├─ Track A: adapter.poll_chain_prefetch(prefetch, uploads) (bounded by RestoreUploadBudget)
//!   └─ Track B: rx.try_recv()
//!
//! land_scheduled_restore (model thread only)
//!   ├─ Decode HY4S + HY4G -> PrefixState (strictly on model thread)
//!   ├─ arm_state_restore + arm_landed_chain -> prepare_turn -> disarm_landed_chain
//!   ├─ OwnerCell::from_state + confirm_aux_prefix_primed + promote_within
//!   └─ Transient ObjectRead::Io preserves SSD file & store anchor (PR #413)
//! ```
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use mlx_paged_attn::{
    ColdCacheFingerprint, ColdCacheKey, ColdCacheManager, ColdGroup, ColdKeyHold, ColdStateLayout,
    PrefixKeys,
};
use napi::{Error, Result};

use super::chat::Inner;
use super::owner::OwnerCell;
use super::persist::Disk;
use super::prefix_state::{Key, PrefixState, Turn, prompt_keys};
use super::sched::{
    Paged, Prefix, RestoreBudget, TurnPlan, disk_start, grow_for_restore, lookup_bounds,
    restore_ram_cap,
};
use crate::disk_tier::binary_codec::segment_sidecar_fits;
use crate::disk_tier::prefix_disk::{DecodeOutcome, PrefixCodec, ReadWait, Wake};
use crate::disk_tier::store::EntryId;
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledPrefixAdmission, ScheduledRestoreResult,
};
use crate::transformer::paged_kv_cache_adapter::{
    ChainPrefetch, ChainPrefetchPoll, ChainPrefetchStart, RestoreUploadBudget, SeqId,
};

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use self::test_gate::TestHoldStateReadGuard;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 restore: {msg}"))
}

/// Default wall-clock deadline for a parked `WaitingForSsd` restore ticket
/// (matches `engine::governor::wait::RESOURCE_WAIT_SECONDS`).
const RESTORE_DEADLINE: Duration = Duration::from_secs(30);

/// Maximum number of detached `hy4-ssd-state-read` worker threads allowed in
/// flight concurrently per [`Disk`], preventing unbounded thread accumulation
/// if OS filesystem reads stall past [`RESTORE_DEADLINE`].
pub const MAX_INFLIGHT_STATE_READS: usize = 4;

/// RAII slot reservation against [`Disk::inflight_state_reads`]. Always moved
/// into the spawned worker thread (or dropped immediately on spawn failure /
/// early exit) so slots return to zero even on unwind.
struct InflightStateReadGuard(Arc<AtomicUsize>);

impl InflightStateReadGuard {
    fn try_acquire(counter: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        let mut cur = counter.load(Ordering::Acquire);
        while cur < limit {
            match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(Self(Arc::clone(counter))),
                Err(actual) => cur = actual,
            }
        }
        None
    }
}

impl Drop for InflightStateReadGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII raw-byte reservation against [`Disk::inflight_state_bytes`].
///
/// Acquired before spawning Track B, moved into the worker job, transferred
/// through `RawStateOutcome::Ready` -> `StatePhase::Ready`, and dropped as soon
/// as raw host buffers are decoded, abandoned, cancelled, or rejected.
struct InflightStateBytesGuard {
    counter: Arc<AtomicU64>,
    bytes: u64,
}

impl InflightStateBytesGuard {
    fn try_acquire(counter: &Arc<AtomicU64>, bytes: u64, limit: u64) -> Option<Self> {
        let mut cur = counter.load(Ordering::Acquire);
        while let Some(next) = cur.checked_add(bytes).filter(|&n| n <= limit) {
            match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    return Some(Self {
                        counter: Arc::clone(counter),
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
        None
    }

    fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for InflightStateBytesGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Remaining RAM state byte cap for `seq_id` restoring at `row`, enforcing BOTH
/// peak windows under `restore_budget.total`:
/// 1. During decode (before `OwnerCell::from_state` allocates):
///    `live_owners + live_turns + states + other_inflight + this_raw + decoded <= total`
/// 2. Post-decode (raw buffers dropped, `OwnerCell::from_state` allocated):
///    `live_owners + live_turns + states + other_inflight + restored_owner_extra + decoded <= total`
fn async_restore_state_cap(
    p: &Paged,
    restore_budget: RestoreBudget,
    seq_id: SeqId,
    row: usize,
    other_inflight: u64,
    this_raw: u64,
    trunk_only_owner: bool,
) -> u64 {
    let base = p.state_ram_budget_base(restore_budget.total);
    let (owner_base, mtp_row) = restore_budget.owner_terms(trunk_only_owner);
    let cap_after_owner = restore_ram_cap(
        base.saturating_sub(other_inflight),
        p.owners.held_bytes(seq_id),
        row,
        owner_base,
        mtp_row,
    );
    let cap_during_decode = base.saturating_sub(other_inflight.saturating_add(this_raw));
    cap_after_owner.min(cap_during_decode)
}

/// Track A: asynchronous KV block chain restore.
enum KvPhase {
    Reading(Box<ChainPrefetch>),
    Landed(Box<ChainPrefetch>),
    Hot,
    /// Track A (`ChainPrefetch`) itself reported failure.
    Lost,
    /// Track A was abandoned early due to Track B failure or restore deadline.
    Abandoned,
}

/// Result sent from the Track B background OS I/O thread (strictly raw host bytes;
/// zero MLX array creation off-thread).
enum RawStateOutcome {
    Ready {
        state_bytes: Vec<u8>,
        segment_payloads: Vec<(ColdCacheKey, Vec<u8>)>,
        bytes_guard: InflightStateBytesGuard,
    },
    /// Transient `ObjectRead::Io`: file stayed indexed in `ColdCacheManager::contains_in`.
    Io,
    /// Confirmed missing/corrupt state or segment file/layout.
    Failed,
    /// Segment passed outer checksum (`load_object` succeeded) so it stayed indexed in
    /// `ColdGroup::HybridDraft`, but failed sidecar framing, tensor count, or exact size.
    CorruptSegment(ColdCacheKey),
    /// Ticket was dropped/cancelled while Track B was in flight.
    Cancelled,
}

/// Track B: asynchronous `HY4S` state (+ optional `HY4G` MTP segments) read.
enum StatePhase {
    Reading(Receiver<RawStateOutcome>),
    Ready {
        state_bytes: Vec<u8>,
        segment_payloads: Vec<(ColdCacheKey, Vec<u8>)>,
        bytes_guard: InflightStateBytesGuard,
    },
    Io,
    Failed,
    CorruptSegment(ColdCacheKey),
    Cancelled,
}

/// Parked `WaitingForSsd` restore ticket for a Hy4-flash scheduled turn.
pub struct Hy4RestoreTicket {
    entry_id: EntryId,
    depth: usize,
    state_key: ColdCacheKey,
    /// Raw `entry.extra_keys()` for `chain_whole` verification on KV loss.
    raw_extra_keys: Vec<Vec<u64>>,
    /// Padded per-block extra keys (`states.keys_of(entry_id)`, length `depth / BLOCK_ROWS`).
    extra_keys: Vec<Vec<u64>>,
    cache_salt: u64,
    ram_hit_protect: Option<EntryId>,
    kv: KvPhase,
    state: StatePhase,
    parked_at: Instant,
    deadline: Duration,
    cancel: Arc<AtomicBool>,
    _extra_holds: Option<Arc<ColdKeyHold>>,
    _read_wait: Option<ReadWait>,
}

impl Hy4RestoreTicket {
    /// True once both Track A and Track B succeeded and are ready to land.
    fn both_ready(&self) -> bool {
        matches!(self.kv, KvPhase::Landed(_) | KvPhase::Hot)
            && matches!(self.state, StatePhase::Ready { .. })
    }

    /// True if either track has made the restore unusable or the restore
    /// deadline expired while still waiting.
    pub(crate) fn is_unusable(&self) -> bool {
        matches!(self.kv, KvPhase::Lost | KvPhase::Abandoned)
            || matches!(
                self.state,
                StatePhase::Io
                    | StatePhase::Failed
                    | StatePhase::CorruptSegment(_)
                    | StatePhase::Cancelled
            )
            || (!self.both_ready() && self.parked_at.elapsed() >= self.deadline)
    }

    /// Immediately cancels Track B and releases all KV block reservations,
    /// raw buffered state/segment payloads (and their inflight-byte guard),
    /// cold holds, and write-behind `ReadWait` guards. Idempotent.
    pub fn abandon(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if !matches!(self.kv, KvPhase::Lost) {
            self.kv = KvPhase::Abandoned;
        }
        if matches!(
            self.state,
            StatePhase::Reading(_) | StatePhase::Ready { .. }
        ) {
            self.state = StatePhase::Cancelled;
        }
        self._extra_holds = None;
        self._read_wait = None;
    }

    /// True once both tracks succeeded OR the ticket is unusable/timed out and
    /// ready to fall back immediately.
    pub(crate) fn lands(&self) -> bool {
        self.both_ready() || self.is_unusable()
    }

    /// Physical blocks currently pinned/reserved by Track A.
    pub fn reserved_blocks(&self) -> u32 {
        match &self.kv {
            KvPhase::Reading(prefetch) | KvPhase::Landed(prefetch) => prefetch.held_blocks(),
            KvPhase::Hot | KvPhase::Lost | KvPhase::Abandoned => 0,
        }
    }

    #[cfg(feature = "test-hooks")]
    pub fn depth(&self) -> usize {
        self.depth
    }

    #[cfg(feature = "test-hooks")]
    pub fn is_kv_landed_or_hot(&self) -> bool {
        matches!(self.kv, KvPhase::Landed(_) | KvPhase::Hot)
    }

    #[cfg(feature = "test-hooks")]
    pub fn is_state_io(&self) -> bool {
        matches!(self.state, StatePhase::Io)
    }

    #[cfg(feature = "test-hooks")]
    pub fn is_state_failed(&self) -> bool {
        matches!(self.state, StatePhase::Failed)
    }

    #[cfg(feature = "test-hooks")]
    pub fn is_state_corrupt_segment(&self) -> bool {
        matches!(self.state, StatePhase::CorruptSegment(_))
    }

    #[cfg(feature = "test-hooks")]
    pub fn is_state_cancelled(&self) -> bool {
        matches!(self.state, StatePhase::Cancelled)
    }

    #[cfg(feature = "test-hooks")]
    pub fn set_deadline_for_test(&mut self, deadline: Duration) {
        self.deadline = deadline;
    }
}

impl Drop for Hy4RestoreTicket {
    fn drop(&mut self) {
        self.abandon();
    }
}

/// Parameters for spawning the pure-I/O Track B background state reader.
///
/// NOTE: `ReadWait` is intentionally NEVER moved into this job — it stays
/// exclusively on [`Hy4RestoreTicket`] so abandoning or timing out a ticket
/// immediately unpauses SSD write-behind even if the worker thread remains
/// blocked inside an OS filesystem read.
struct RawStateJob {
    manager: Arc<ColdCacheManager>,
    fingerprint: ColdCacheFingerprint,
    state_key: ColdCacheKey,
    layout: ColdStateLayout,
    raw_extra_keys: Vec<Vec<u64>>,
    segment_keys: Vec<ColdCacheKey>,
    segment_stride: usize,
    segment_format: u32,
    segment_encoded_bytes: Option<u64>,
    segment_read_bound: u64,
    holds: Arc<ColdKeyHold>,
    inflight: InflightStateReadGuard,
    bytes_guard: InflightStateBytesGuard,
    wake: Arc<Wake>,
    cancel: Arc<AtomicBool>,
}

fn spawn_raw_state_job(job: RawStateJob) -> Result<Receiver<RawStateOutcome>> {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("hy4-ssd-state-read".to_string())
        .spawn(move || {
            let RawStateJob {
                manager,
                fingerprint,
                state_key,
                layout,
                raw_extra_keys,
                segment_keys,
                segment_stride,
                segment_format,
                segment_encoded_bytes,
                segment_read_bound,
                holds,
                inflight,
                bytes_guard,
                wake,
                cancel,
            } = job;
            let _inflight = inflight;
            let outcome = (move || -> RawStateOutcome {
                #[cfg(feature = "test-hooks")]
                test_gate::maybe_wait(fingerprint, &cancel);
                if cancel.load(Ordering::Relaxed) {
                    return RawStateOutcome::Cancelled;
                }
                let Some(payload_bytes) =
                    layout.payload_bytes().and_then(|n| usize::try_from(n).ok())
                else {
                    return RawStateOutcome::Failed;
                };
                let mut state_bytes = vec![0u8; payload_bytes];
                if manager
                    .load_state(
                        state_key,
                        fingerprint,
                        &layout,
                        &raw_extra_keys,
                        &mut state_bytes,
                    )
                    .is_none()
                {
                    return if manager.contains_in(&state_key, ColdGroup::DFlash2State) {
                        RawStateOutcome::Io
                    } else {
                        RawStateOutcome::Failed
                    };
                }
                let mut segment_payloads = Vec::with_capacity(segment_keys.len());
                for (k, &seg_key) in segment_keys.iter().enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        return RawStateOutcome::Cancelled;
                    }
                    let Some(object) = manager.load_object(
                        seg_key,
                        fingerprint,
                        ColdGroup::HybridDraft,
                        segment_read_bound,
                    ) else {
                        return if manager.contains_in(&seg_key, ColdGroup::HybridDraft) {
                            RawStateOutcome::Io
                        } else {
                            RawStateOutcome::Failed
                        };
                    };
                    if !segment_sidecar_fits(
                        &object.layout,
                        ColdGroup::HybridDraft,
                        (k + 1) * segment_stride,
                        segment_format,
                        k + 1,
                        segment_stride,
                    ) {
                        return RawStateOutcome::CorruptSegment(seg_key);
                    }
                    let Some(raw) = object.tensors.into_iter().next() else {
                        return RawStateOutcome::CorruptSegment(seg_key);
                    };
                    if segment_encoded_bytes.is_some_and(|want| raw.len() as u64 != want) {
                        return RawStateOutcome::CorruptSegment(seg_key);
                    }
                    segment_payloads.push((seg_key, raw));
                }
                if cancel.load(Ordering::Relaxed) {
                    return RawStateOutcome::Cancelled;
                }
                RawStateOutcome::Ready {
                    state_bytes,
                    segment_payloads,
                    bytes_guard,
                }
            })();
            let _ = tx.send(outcome);
            // Release holds and the inflight reader slot before waking the
            // model thread so subsequent restores see clean refcounts immediately.
            drop(holds);
            drop(_inflight);
            wake.fire();
        })
        .map_err(|e| bad(format!("spawn state reader: {e}")))?;
    Ok(rx)
}

impl Inner {
    /// Asynchronous scheduled prefix admission:
    /// - Non-reuse, warm continuations, no disk tier, or skip-armed tiers delegate
    ///   directly to synchronous [`Self::prime`].
    /// - When a durable disk-only state exists deeper than any hot RAM hit, starts
    ///   Track A (`ChainPrefetch`) + Track B (`RawStateJob`) in parallel and parks
    ///   in `ScheduledPrefixAdmission::Waiting` without blocking the model thread.
    pub fn prepare_hy4_scheduled_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> Result<ScheduledPrefixAdmission<Prefix, Hy4RestoreTicket>> {
        self.activate_paged_seq(seq_id)?;
        let (warm, skip_async) = {
            let p = self.paged()?;
            let live = p.live_tokens(seq_id);
            let cell_len = p.owners.get(seq_id).map_or(0, OwnerCell::len);
            let warm = reuse_cache
                && cell_len > 0
                && live.len() == cell_len
                && tokens.len() > cell_len
                && tokens.starts_with(live)
                && self.warm_media_matches(p, seq_id, tokens, cache_salt);
            let skip_async = p.disk.as_ref().is_none_or(Disk::skips);
            (warm, skip_async)
        };
        if !warm && self.media_prefill.is_none() && tokens.contains(&super::engram::IMAGE_TOKEN) {
            return Err(bad(
                "cannot cold-prefill image placeholder tokens without image payloads",
            ));
        }
        if !reuse_cache || warm || skip_async {
            return self
                .prime(tokens, reuse_cache, cache_salt)
                .map(ScheduledPrefixAdmission::Ready);
        }

        let ends = self.grid.ends(0, tokens);
        let pass = self.prompt_pass_keys(tokens, &ends)?;
        let restore_budget = self.restore_budget();
        let prompt = Key {
            tokens,
            keys: &pass,
            salt: cache_salt,
        };
        let (ram_hit, candidates) = {
            let p = self.paged_mut()?;
            let adapter = &p.adapter;
            p.states.prune(&|h| adapter.prefix_cached(h));
            let ram_hit = p.states.lookup(prompt, &|h| adapter.prefix_cached(h));
            let floor = ram_hit.map_or(0, |h| h.1);
            let candidates = p.states.disk_only_above(prompt, floor);
            (ram_hit, candidates)
        };
        if candidates.is_empty() {
            return self
                .prime_with_disk(tokens, reuse_cache, cache_salt, false)
                .map(ScheduledPrefixAdmission::Ready);
        }

        // Reset any stale non-continuing request on `seq_id` + bump `block_table_gen`
        // via `fresh_row` BEFORE `begin_chain_prefetch` so stale blocks held by `seq_id`
        // cannot cause a false `ChainPrefetchStart::Refused`.
        {
            let p = self.paged_mut()?;
            p.turns.remove(&seq_id);
            p.spec.dfly2_lanes.remove(&seq_id);
            p.saved.clear();
            p.lines.remove(&seq_id);
            if p.adapter.block_table_for(seq_id).is_some() {
                let _ = p.adapter.release_request_for(seq_id);
            }
        }
        self.fresh_row(seq_id)?;

        let protect = ram_hit.map(|h| h.0);
        let mut tried = 0usize;
        for (id, row) in candidates {
            if tried >= 2 {
                break;
            }
            let (state_key, raw_extra_keys, padded_keys) = {
                let p = self.paged()?;
                let Some(entry) = p.states.store().get(id) else {
                    continue;
                };
                let Some(disk_copy) = entry.disk() else {
                    continue;
                };
                let Some(padded) = p.states.keys_of(id) else {
                    continue;
                };
                (disk_copy.key, entry.extra_keys().to_vec(), padded)
            };

            let segment_keys = {
                let p = self.paged_mut()?;
                let super::sched::Paged {
                    disk,
                    states,
                    adapter,
                    ..
                } = p;
                let Some(disk) = disk.as_mut() else {
                    break;
                };
                let whole = disk.chain_whole(tokens, &raw_extra_keys, cache_salt, row, &|h| {
                    adapter.prefix_cached(h)
                });
                let Some(segment_keys) = whole else {
                    disk.discard(states.store_mut(), id);
                    continue;
                };
                segment_keys
            };

            let is_media_turn = self.media_prefill.is_some();
            let is_media_state = super::prefix_state::any_image(&raw_extra_keys);
            let Some((layout, need, raw_bytes, segment_encoded_bytes, segment_read_bound)) =
                self.paged()?.disk.as_ref().and_then(|d| {
                    let layout = d.lane_layout(row)?;
                    let payload_bytes = layout.payload_bytes()?;
                    let raw_bytes = d.raw_restore_bytes(payload_bytes, segment_keys.len())?;
                    Some((
                        layout,
                        d.state_bytes_for(row, is_media_state),
                        raw_bytes,
                        d.segment_encoded_bytes(),
                        d.segment_read_bound(),
                    ))
                })
            else {
                continue;
            };

            // Verify RAM budget headroom (bounding BOTH live raw host payloads
            // during decode AND `OwnerCell::from_state` post-decode) without
            // evicting `ram_hit`, then atomically reserve raw bytes in flight.
            let bytes_guard = {
                let p = self.paged_mut()?;
                let Some((other_inflight, inflight_counter)) = p.disk.as_ref().map(|d| {
                    (
                        d.inflight_state_bytes_count(),
                        Arc::clone(d.inflight_state_bytes()),
                    )
                }) else {
                    break;
                };
                let effective_cap = async_restore_state_cap(
                    p,
                    restore_budget,
                    seq_id,
                    row,
                    other_inflight,
                    raw_bytes,
                    is_media_turn || is_media_state,
                );
                if !p
                    .states
                    .reserve_for_promote(id, need, effective_cap, protect)
                {
                    continue;
                }
                let raw_limit = p
                    .state_ram_budget_base(restore_budget.total)
                    .saturating_sub(p.states.held_bytes().saturating_add(need));
                let Some(guard) =
                    InflightStateBytesGuard::try_acquire(&inflight_counter, raw_bytes, raw_limit)
                else {
                    continue;
                };
                guard
            };

            tried += 1;

            // Acquire `ColdKeyHold` on `[state_key] + segment_keys` and reserve a
            // bounded off-thread state reader slot BEFORE starting
            // `begin_chain_prefetch`, then re-verify `contains_in` to close any
            // eviction race between `chain_whole` and hold acquisition.
            let (
                extra_holds,
                manager,
                fingerprint,
                segment_stride,
                segment_format,
                wake,
                ticket_read_wait,
                inflight,
            ) = {
                let p = self.paged_mut()?;
                let super::sched::Paged { disk, states, .. } = p;
                let Some(disk) = disk.as_mut() else {
                    drop(bytes_guard);
                    break;
                };
                let Some(inflight) = InflightStateReadGuard::try_acquire(
                    disk.inflight_state_reads(),
                    MAX_INFLIGHT_STATE_READS,
                ) else {
                    drop(bytes_guard);
                    tracing::warn!(
                        "hy_v4_flash async state read saturated ({MAX_INFLIGHT_STATE_READS} in-flight); falling back without spawning"
                    );
                    break;
                };
                let manager = Arc::clone(disk.manager());
                let mut held_keys = Vec::with_capacity(1 + segment_keys.len());
                held_keys.push(state_key);
                held_keys.extend_from_slice(&segment_keys);
                let extra_holds = Arc::new(manager.hold_keys(held_keys));
                let still_present = manager.contains_in(&state_key, ColdGroup::DFlash2State)
                    && segment_keys
                        .iter()
                        .all(|k| manager.contains_in(k, ColdGroup::HybridDraft));
                if !still_present {
                    drop(extra_holds);
                    drop(inflight);
                    drop(bytes_guard);
                    disk.discard(states.store_mut(), id);
                    continue;
                }
                (
                    extra_holds,
                    manager,
                    disk.fingerprint(),
                    disk.codec().segment_stride(),
                    disk.codec().segment_format(),
                    Arc::clone(disk.wake()),
                    disk.acquire_read_wait(),
                    inflight,
                )
            };

            // Grow extent-backed pool up to max_blocks if needed before reserving KV blocks.
            {
                let p = self.paged_mut()?;
                grow_for_restore(&mut p.adapter, tokens, &padded_keys, cache_salt, row);
            }

            let row_u32 = u32::try_from(row).map_err(|_| bad("restore depth exceeds u32"))?;
            let start = self.paged_mut()?.adapter.begin_chain_prefetch(
                tokens,
                row_u32,
                row,
                PrefixKeys::PerBlock(&padded_keys),
                cache_salt,
                Some(state_key),
            );
            let kv = match start {
                ChainPrefetchStart::Started(prefetch) => KvPhase::Reading(prefetch),
                ChainPrefetchStart::Hot => KvPhase::Hot,
                ChainPrefetchStart::Refused { blocks } => {
                    drop(inflight);
                    drop(bytes_guard);
                    drop(ticket_read_wait);
                    drop(extra_holds);
                    self.paged()?.adapter.refuse_restore(seq_id, blocks);
                    return Err(Error::from_reason(format!(
                        "paged cache could not reserve {blocks} blocks for a disk restore"
                    )));
                }
                ChainPrefetchStart::Unavailable => {
                    drop(inflight);
                    drop(bytes_guard);
                    drop(ticket_read_wait);
                    drop(extra_holds);
                    continue;
                }
            };

            let cancel = Arc::new(AtomicBool::new(false));
            let rx = match spawn_raw_state_job(RawStateJob {
                manager,
                fingerprint,
                state_key,
                layout,
                raw_extra_keys: raw_extra_keys.clone(),
                segment_keys,
                segment_stride,
                segment_format,
                segment_encoded_bytes,
                segment_read_bound,
                holds: Arc::clone(&extra_holds),
                inflight,
                bytes_guard,
                wake,
                cancel: Arc::clone(&cancel),
            }) {
                Ok(rx) => rx,
                Err(e) => {
                    tracing::warn!("hy_v4_flash async state read spawn failed: {}", e.reason);
                    drop(kv);
                    drop(ticket_read_wait);
                    drop(extra_holds);
                    continue;
                }
            };

            return Ok(ScheduledPrefixAdmission::Waiting {
                provisional: Prefix {
                    cached: 0,
                    suffix: tokens.len(),
                },
                restore: Hy4RestoreTicket {
                    entry_id: id,
                    depth: row,
                    state_key,
                    raw_extra_keys,
                    extra_keys: padded_keys,
                    cache_salt,
                    ram_hit_protect: protect,
                    kv,
                    state: StatePhase::Reading(rx),
                    parked_at: Instant::now(),
                    deadline: RESTORE_DEADLINE,
                    cancel,
                    _extra_holds: Some(extra_holds),
                    _read_wait: Some(ticket_read_wait),
                },
            });
        }

        // No disk candidate started asynchronously: fall back to hot RAM hit or cold
        // WITHOUT running a synchronous SSD walk.
        self.prime_with_disk(tokens, reuse_cache, cache_salt, false)
            .map(ScheduledPrefixAdmission::Ready)
    }

    /// Non-blocking poll advancing Track A (bounded by `uploads`) and Track B (`try_recv`).
    pub fn poll_hy4_scheduled_restore(
        &mut self,
        restore: &mut Hy4RestoreTicket,
        uploads: &mut RestoreUploadBudget,
    ) -> Result<Option<ScheduledRestoreResult<Prefix>>> {
        // Short-circuit immediately if already unusable or past the restore deadline.
        if restore.is_unusable() {
            restore.abandon();
            return Ok(None);
        }

        // Track A: KV block upload & commit.
        if let KvPhase::Reading(prefetch) = &mut restore.kv {
            let adapter = &self.paged()?.adapter;
            match adapter.poll_chain_prefetch(prefetch, uploads) {
                ChainPrefetchPoll::Pending => {}
                ChainPrefetchPoll::Landed { .. } => {
                    if let KvPhase::Reading(prefetch) =
                        std::mem::replace(&mut restore.kv, KvPhase::Abandoned)
                    {
                        restore.kv = KvPhase::Landed(prefetch);
                    }
                }
                ChainPrefetchPoll::Failed => {
                    restore.kv = KvPhase::Lost;
                }
            }
        }

        // Track B: non-blocking check for raw state (+ segment) bytes.
        if let StatePhase::Reading(rx) = &restore.state {
            match rx.try_recv() {
                Ok(RawStateOutcome::Ready {
                    state_bytes,
                    segment_payloads,
                    bytes_guard,
                }) => {
                    restore.state = StatePhase::Ready {
                        state_bytes,
                        segment_payloads,
                        bytes_guard,
                    };
                }
                Ok(RawStateOutcome::Io) => {
                    restore.state = StatePhase::Io;
                }
                Ok(RawStateOutcome::Failed) | Err(TryRecvError::Disconnected) => {
                    restore.state = StatePhase::Failed;
                }
                Ok(RawStateOutcome::CorruptSegment(bad_seg_key)) => {
                    restore.state = StatePhase::CorruptSegment(bad_seg_key);
                }
                Ok(RawStateOutcome::Cancelled) => {
                    restore.state = StatePhase::Cancelled;
                }
                Err(TryRecvError::Empty) => {}
            }
        }

        // As soon as either track makes the restore unusable (or deadline expires),
        // cancel Track B and drop KV reservations, cold holds, and ReadWait immediately.
        // When both tracks have finished all SSD I/O, release ReadWait immediately too.
        if restore.is_unusable() {
            restore.abandon();
        } else if restore.both_ready() {
            restore._read_wait = None;
        }

        Ok(None)
    }

    /// Lands a completed `Hy4RestoreTicket` on the model thread.
    ///
    /// `tokens` is the turn's active prefill/replay sequence (`preemption_replay.tokens`
    /// during preemption replay, or the original prompt otherwise).
    ///
    /// Decodes `PrefixState` (and any MTP `Segment`s) strictly on the model thread,
    /// installs the KV block table via `arm_state_restore` + `arm_landed_chain`,
    /// builds `OwnerCell::from_state`, confirms `aux_prefix_primed`, promotes the
    /// state into `p.states` when RAM budget permits, and installs `TurnPlan`.
    /// Any fallback uses `prime_with_disk(..., false)` — NEVER a synchronous SSD walk!
    pub fn land_hy4_scheduled_restore(
        &mut self,
        seq_id: SeqId,
        restore: &mut Hy4RestoreTicket,
        tokens: &[u32],
    ) -> Result<Option<ScheduledRestoreResult<Prefix>>> {
        if !restore.lands() {
            return Ok(None);
        }

        let wait = restore.parked_at.elapsed();

        // 1. Handle unusable / abandoned / timed-out tickets immediately without
        //    waiting on a stalled sibling track.
        if restore.is_unusable() {
            restore.abandon();
            if let StatePhase::CorruptSegment(bad_seg_key) = restore.state {
                // Confirmed corrupt `HybridDraft` segment (passed outer checksum but
                // failed sidecar framing/size): prune BOTH segment and parent state so
                // write-behind rewrites the segment on recomputation.
                if let Some(p) = self.paged.as_mut() {
                    if let Some(disk) = p.disk.as_ref() {
                        disk.remove_object(&bad_seg_key);
                        disk.remove_object(&restore.state_key);
                        disk.record_dropped_chain();
                    }
                    p.states.store_mut().remove(restore.entry_id);
                }
                return self
                    .finish_fallback_landing(seq_id, tokens, restore.cache_salt, wait)
                    .map(Some);
            }
            if matches!(restore.state, StatePhase::Failed) {
                // Confirmed missing/corrupt state or segment: prune object & store entry.
                if let Some(p) = self.paged.as_mut() {
                    if let Some(disk) = p.disk.as_ref() {
                        disk.remove_object(&restore.state_key);
                        disk.record_dropped_chain();
                    }
                    p.states.store_mut().remove(restore.entry_id);
                }
                return self
                    .finish_fallback_landing(seq_id, tokens, restore.cache_salt, wait)
                    .map(Some);
            }
            if matches!(restore.kv, KvPhase::Lost)
                && let Some(p) = self.paged.as_mut()
            {
                // Track A itself failed: discard the store entry ONLY when the KV chain
                // is confirmed broken, preserving it on transient `ObjectRead::Io`.
                let super::sched::Paged {
                    disk,
                    states,
                    adapter,
                    ..
                } = p;
                if let Some(disk) = disk.as_mut()
                    && tokens.len() >= restore.depth
                    && disk
                        .chain_whole(
                            tokens,
                            &restore.raw_extra_keys,
                            restore.cache_salt,
                            restore.depth,
                            &|h| adapter.prefix_cached(h),
                        )
                        .is_none()
                {
                    disk.discard(states.store_mut(), restore.entry_id);
                }
            }
            // Transient `ObjectRead::Io`, cancellation, or deadline expiry: preserve
            // SSD object & store anchor untouched and fall back cleanly.
            return self
                .finish_fallback_landing(seq_id, tokens, restore.cache_salt, wait)
                .map(Some);
        }

        // 2. Recheck depth & current RAM headroom BEFORE decoding/allocating MLX arrays.
        let depth = restore.depth;
        if depth >= tokens.len() {
            restore.abandon();
            return self
                .finish_fallback_landing(seq_id, tokens, restore.cache_salt, wait)
                .map(Some);
        }
        let StatePhase::Ready { bytes_guard, .. } = &restore.state else {
            return Ok(None);
        };
        let this_raw = bytes_guard.bytes();
        let restore_budget = self.restore_budget();
        let is_media_turn = self.media_prefill.is_some();
        let is_media_state = super::prefix_state::any_image(&restore.raw_extra_keys);
        let trunk_only_owner = is_media_turn || is_media_state;
        let fits_ram = {
            let p = self.paged_mut()?;
            let Some((need, total_inflight)) = p.disk.as_ref().map(|d| {
                (
                    d.state_bytes_for(depth, is_media_state),
                    d.inflight_state_bytes_count(),
                )
            }) else {
                restore.abandon();
                return self
                    .finish_fallback_landing(seq_id, tokens, restore.cache_salt, wait)
                    .map(Some);
            };
            let other_inflight = total_inflight.saturating_sub(this_raw);
            let effective_cap = async_restore_state_cap(
                p,
                restore_budget,
                seq_id,
                depth,
                other_inflight,
                this_raw,
                trunk_only_owner,
            );
            p.states.reserve_for_promote(
                restore.entry_id,
                need,
                effective_cap,
                restore.ram_hit_protect,
            )
        };
        if !fits_ram {
            // Headroom was consumed while parked (or the entry is no longer disk-only):
            // release raw buffers and fall back cleanly BEFORE allocating MLX arrays,
            // preserving the SSD object and store entry untouched.
            restore.abandon();
            return self
                .finish_fallback_landing(seq_id, tokens, restore.cache_salt, wait)
                .map(Some);
        }

        // 3. Decode `PrefixState` (+ MTP segments) strictly on the model thread.
        //    Take ownership of raw host buffers + `InflightStateBytesGuard` so they
        //    drop immediately when decode finishes and BEFORE `OwnerCell::from_state`
        //    allocates. Distinguish confirmed payload corruption (prune bad segment
        //    + parent state object + store entry + bump `dropped_chain`) from
        //    transient MLX allocation/eval failures (preserve SSD object + store
        //    entry untouched and fall back cleanly).
        enum DecodeStepOutcome {
            Ok(PrefixState),
            Corrupt { bad_segment: Option<ColdCacheKey> },
            Materialize(Error),
        }

        let (decoded, state_io_bytes) = {
            let StatePhase::Ready {
                state_bytes,
                segment_payloads,
                bytes_guard,
            } = std::mem::replace(&mut restore.state, StatePhase::Cancelled)
            else {
                return Ok(None);
            };
            let _bytes_guard = bytes_guard;
            let io_bytes = (state_bytes.len() as u64).saturating_add(
                segment_payloads
                    .iter()
                    .map(|(_, s)| s.len() as u64)
                    .sum::<u64>(),
            );
            let p = self.paged()?;
            let Some(disk) = p.disk.as_ref() else {
                drop(_bytes_guard);
                drop(segment_payloads);
                drop(state_bytes);
                restore.abandon();
                return self
                    .finish_fallback_landing(seq_id, tokens, restore.cache_salt, wait)
                    .map(Some);
            };
            let codec = disk.codec();
            let mut segments = Vec::with_capacity(segment_payloads.len());
            let mut seg_err = None;
            for (seg_key, raw) in &segment_payloads {
                match codec.try_decode_segment(raw) {
                    DecodeOutcome::Ok(seg) => segments.push(seg),
                    DecodeOutcome::Corrupt => {
                        seg_err = Some(DecodeStepOutcome::Corrupt {
                            bad_segment: Some(*seg_key),
                        });
                        break;
                    }
                    DecodeOutcome::Materialize(err) => {
                        seg_err = Some(DecodeStepOutcome::Materialize(err));
                        break;
                    }
                }
            }
            let outcome = match seg_err {
                Some(err_outcome) => err_outcome,
                None => match codec.try_decode_state(&state_bytes, depth, segments) {
                    DecodeOutcome::Ok(state) => DecodeStepOutcome::Ok(state),
                    DecodeOutcome::Corrupt => DecodeStepOutcome::Corrupt { bad_segment: None },
                    DecodeOutcome::Materialize(err) => DecodeStepOutcome::Materialize(err),
                },
            };
            // Raw `state_bytes`, `segment_payloads`, and `_bytes_guard` drop right
            // here before `prepare_turn` and `OwnerCell::from_state` allocate.
            (outcome, io_bytes)
        };

        let state = match decoded {
            DecodeStepOutcome::Ok(state) => state,
            DecodeStepOutcome::Corrupt { bad_segment } => {
                // Confirmed corrupt `HY4S` or `HY4G` payload: release holds first,
                // then prune corrupt segment (if any), parent state object, and store entry.
                restore.state = match bad_segment {
                    Some(seg_key) => StatePhase::CorruptSegment(seg_key),
                    None => StatePhase::Failed,
                };
                restore.abandon();
                if let Some(p) = self.paged.as_mut() {
                    if let Some(disk) = p.disk.as_ref() {
                        if let Some(seg_key) = bad_segment {
                            disk.remove_object(&seg_key);
                        }
                        disk.remove_object(&restore.state_key);
                        disk.record_dropped_chain();
                    }
                    p.states.store_mut().remove(restore.entry_id);
                }
                return self
                    .finish_fallback_landing(seq_id, tokens, restore.cache_salt, wait)
                    .map(Some);
            }
            DecodeStepOutcome::Materialize(err) => {
                // Transient MLX allocation / eval failure on a verified SSD payload:
                // preserve SSD object & store anchor untouched and fall back cleanly.
                tracing::warn!(
                    seq = seq_id,
                    depth,
                    "hy_v4_flash: transient MLX error materializing restored state (preserving SSD entry): {}",
                    err.reason
                );
                restore.abandon();
                return self
                    .finish_fallback_landing(seq_id, tokens, restore.cache_salt, wait)
                    .map(Some);
            }
        };

        // 4. Attach the landed (or hot) KV chain to `seq_id` and allocate suffix blocks.
        let ends = self.grid.ends(0, tokens);
        let pass = self.prompt_pass_keys(tokens, &ends)?;
        let nonce = rand::random::<u64>();
        let keys = prompt_keys(
            tokens,
            depth,
            &restore.extra_keys,
            &pass,
            ends.contains(&depth),
            nonce,
        );
        let (skip_lookup, max_hit) = lookup_bounds(Some(depth), tokens.len());
        let kv_bytes = match &restore.kv {
            KvPhase::Landed(prefetch) => prefetch.bytes_restored,
            KvPhase::Hot | KvPhase::Reading(_) | KvPhase::Lost | KvPhase::Abandoned => 0,
        };
        let depth_u32 = u32::try_from(depth).map_err(|_| bad("restore depth exceeds u32"))?;
        let tokens_len_u32 =
            u32::try_from(tokens.len()).map_err(|_| bad("prompt length exceeds u32"))?;

        let plan = {
            let p = self.paged_mut()?;
            p.turns.remove(&seq_id);
            p.spec.dfly2_lanes.remove(&seq_id);
            if let KvPhase::Landed(prefetch) = &restore.kv {
                p.adapter.arm_state_restore(depth_u32);
                p.adapter.arm_landed_chain(prefetch);
            }
            let res = p.adapter.prepare_turn_per_block_with_max_cache_hit_tokens(
                seq_id,
                tokens,
                tokens_len_u32,
                false,
                &keys,
                restore.cache_salt,
                skip_lookup,
                max_hit,
            );
            p.adapter.disarm_landed_chain();
            res.map_err(bad)?
        };

        if plan.cached_prefix_len as usize != depth {
            // Hot chain was evicted while parked or unexpected prefix mismatch: fall back
            // cleanly without a synchronous SSD walk.
            restore.abandon();
            return self
                .finish_fallback_landing(seq_id, tokens, restore.cache_salt, wait)
                .map(Some);
        }

        // 5. Build `OwnerCell::from_state`, confirm `aux_prefix_primed`, promote into
        //    `p.states` (if RAM budget permits), and install `TurnPlan`.
        let is_media_turn = self.media_prefill.is_some();
        let Inner {
            store,
            drafter,
            paged,
            grid,
            ..
        } = self;
        let mtp = if is_media_turn {
            None
        } else {
            drafter.as_mtp()
        };
        let p = paged.as_mut().ok_or_else(|| bad("paged pool missing"))?;
        let cell = if is_media_turn {
            OwnerCell::from_state_trunk_only(store.model.cfg(), &state, &tokens[..depth])?
        } else {
            let draft = mtp.map(|m| m.new_draft(store.ctx));
            OwnerCell::from_state(store.model.cfg(), &state, &tokens[..depth], draft)?
        };
        let (owner_base, mtp_row) = restore_budget.owner_terms(trunk_only_owner);
        let cap =
            p.restore_state_ram_budget(restore_budget.total, seq_id, depth, owner_base, mtp_row);
        p.owners.release(seq_id);
        p.owners.activate(seq_id, || Ok(cell))?;
        p.adapter
            .confirm_aux_prefix_primed(depth_u32)
            .map_err(bad)?;
        if p.states
            .promote_within(restore.entry_id, state, Some(cap), restore.ram_hit_protect)
        {
            p.states.touch(restore.entry_id);
        }
        p.restored += 1;
        if let Some(disk) = p.disk.as_ref() {
            disk.record_restored();
        }

        let turn = Turn::new(grid, depth, tokens);
        let last = turn.rows().last().map_or(0, |r| r.row);
        if last > depth {
            disk_start(p, seq_id, tokens, &keys, restore.cache_salt, last);
        }
        p.turns.insert(
            seq_id,
            TurnPlan {
                prompt: tokens.to_vec(),
                keys,
                salt: restore.cache_salt,
                publish: true,
                turn,
                nonce,
                last_published_id: None,
            },
        );

        let prefix = Prefix {
            cached: depth,
            suffix: tokens.len().saturating_sub(depth),
        };
        let materialized_blocks = p
            .adapter
            .block_table_for(seq_id)
            .map_or(0, |table| table.num_blocks() as u32);
        let profiler_prefill_tokens = u32::try_from(prefix.suffix).unwrap_or(u32::MAX);
        let extra_prefill_breaks = self.extra_prefill_breaks_for(seq_id, tokens_len_u32, depth_u32);
        tracing::debug!(
            seq = seq_id,
            depth,
            bytes_restored = kv_bytes.saturating_add(state_io_bytes),
            wait_ms = wait.as_secs_f64() * 1000.0,
            "hy_v4_flash: landed async SSD restore"
        );
        Ok(Some(ScheduledRestoreResult {
            prefix,
            bytes_restored: kv_bytes.saturating_add(state_io_bytes),
            wait,
            materialized_blocks,
            profiler_prefill_tokens,
            extra_prefill_breaks,
        }))
    }

    fn finish_fallback_landing(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
        wait: std::time::Duration,
    ) -> Result<ScheduledRestoreResult<Prefix>> {
        let prefix = self.prime_with_disk(tokens, true, cache_salt, false)?;
        let materialized_blocks = self
            .paged
            .as_ref()
            .and_then(|p| p.adapter.block_table_for(seq_id))
            .map_or(0, |table| table.num_blocks() as u32);
        let profiler_prefill_tokens = u32::try_from(prefix.suffix).unwrap_or(u32::MAX);
        let tokens_u32 = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        let cached_u32 = u32::try_from(prefix.cached).unwrap_or(u32::MAX);
        let extra_prefill_breaks = self.extra_prefill_breaks_for(seq_id, tokens_u32, cached_u32);
        Ok(ScheduledRestoreResult {
            prefix,
            bytes_restored: 0,
            wait,
            materialized_blocks,
            profiler_prefill_tokens,
            extra_prefill_breaks,
        })
    }
}

#[cfg(feature = "test-hooks")]
mod test_gate {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    use mlx_paged_attn::ColdCacheFingerprint;

    struct Gate {
        released: Mutex<bool>,
        cv: Condvar,
        entered: Mutex<usize>,
        entered_cv: Condvar,
        ignore_cancel: bool,
    }

    static ACTIVE_GATES: Mutex<Option<HashMap<ColdCacheFingerprint, Arc<Gate>>>> = Mutex::new(None);

    /// Test-only RAII gate keyed by `ColdCacheFingerprint` that pauses Track B
    /// (`hy4-ssd-state-read`) before completing its background read, enabling
    /// deterministic concurrent-decode and mid-restore cancellation tests without
    /// cross-test interference or timing races.
    pub struct TestHoldStateReadGuard {
        fingerprint: ColdCacheFingerprint,
        gate: Arc<Gate>,
    }

    impl TestHoldStateReadGuard {
        pub fn arm(fingerprint: ColdCacheFingerprint) -> Self {
            Self::arm_with_mode(fingerprint, false)
        }

        /// Arms a gate that ignores `cancel` until `release()` / `Drop`, simulating
        /// a worker thread blocked inside an uninterruptible OS filesystem read.
        pub fn arm_uninterruptible(fingerprint: ColdCacheFingerprint) -> Self {
            Self::arm_with_mode(fingerprint, true)
        }

        fn arm_with_mode(fingerprint: ColdCacheFingerprint, ignore_cancel: bool) -> Self {
            let gate = Arc::new(Gate {
                released: Mutex::new(false),
                cv: Condvar::new(),
                entered: Mutex::new(0),
                entered_cv: Condvar::new(),
                ignore_cancel,
            });
            ACTIVE_GATES
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .get_or_insert_with(HashMap::new)
                .insert(fingerprint, Arc::clone(&gate));
            Self { fingerprint, gate }
        }

        pub fn wait_entered(&self, timeout: Duration) -> bool {
            self.wait_entered_count(1, timeout)
        }

        pub fn wait_entered_count(&self, target: usize, timeout: Duration) -> bool {
            let deadline = std::time::Instant::now() + timeout;
            let mut entered = self
                .gate
                .entered
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            while *entered < target {
                let left = deadline.saturating_duration_since(std::time::Instant::now());
                if left.is_zero() {
                    return false;
                }
                entered = self
                    .gate
                    .entered_cv
                    .wait_timeout(entered, left)
                    .map(|(g, _)| g)
                    .unwrap_or_else(|poison| poison.into_inner().0);
            }
            true
        }

        pub fn release(&self) {
            let mut rel = self
                .gate
                .released
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            *rel = true;
            self.gate.cv.notify_all();
        }
    }

    impl Drop for TestHoldStateReadGuard {
        fn drop(&mut self) {
            {
                let mut map = ACTIVE_GATES
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                if let Some(gates) = map.as_mut()
                    && gates
                        .get(&self.fingerprint)
                        .is_some_and(|active| Arc::ptr_eq(active, &self.gate))
                {
                    gates.remove(&self.fingerprint);
                }
            }
            self.release();
        }
    }

    pub(super) fn maybe_wait(fingerprint: ColdCacheFingerprint, cancel: &AtomicBool) {
        let gate = ACTIVE_GATES
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .as_ref()
            .and_then(|gates| gates.get(&fingerprint).cloned());
        let Some(gate) = gate else {
            return;
        };
        {
            let mut entered = gate
                .entered
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            *entered += 1;
            gate.entered_cv.notify_all();
        }
        let mut released = gate
            .released
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        while !*released && (gate.ignore_cancel || !cancel.load(Ordering::Relaxed)) {
            released = gate
                .cv
                .wait_timeout(released, Duration::from_millis(1))
                .map(|(g, _)| g)
                .unwrap_or_else(|poison| poison.into_inner().0);
        }
    }
}
