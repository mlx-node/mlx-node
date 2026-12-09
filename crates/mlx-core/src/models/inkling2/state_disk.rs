//! Qwen 3.8-style **StateDisk SSD Cache** (`8 Global KV chains + 1 State Blob`) for Inkling-2-Mini.
//!
//! Architecture:
//! - **Group 0 (8 Global KV visits)** persist as content-addressed chained `ColdGroup::Kv` blocks
//!   via `ColdContextBacking::StateOnly` on `full_adapter`.
//! - **Group 1 (40 SWA-1024 trailing KV windows, ~82.5 MiB INT8) + 48 ShortConv(k=4) ring states
//!   (~1.9 MiB BF16)** pack into **1 content-keyed state blob** (~84.3 MiB constant regardless of
//!   context length) stored via `ColdCacheManager`'s prioritized state lane (`ColdGroup::DFlash2State`
//!   isolated by Inkling2's persistent namespace & geometry string).
//! - Captured at turn end (`StateClass::Ordinary`) AND at rolling prefill checkpoints every
//!   4,096 tokens (`StateClass::Checkpoint`, disposable first under governor pressure).
//! - **Async restore (`TurnStatus::WaitingForSsd`)**: restoring a cold prompt from SSD runs on
//!   `ColdCacheManager`'s reader thread via `ChainPrefetch` without stalling active decode lanes.
//! - **Restart survival**: persistent `DiskTier` (`persistPagedCache` / `MLX_PERSIST_PAGED_CACHE=1`)
//!   adopts complete `(state blob + 8-layer Global KV chain)` entries via `adopt_states` on startup.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::{Deref, DerefMut};
#[cfg(any(test, feature = "test-hooks"))]
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use mlx_paged_attn::{
    CacheRecency, ColdCacheFingerprint, ColdCacheKey, ColdGroup, ColdKeyHold, ColdStateLabel,
    ColdStateObject, EnqueueRefused, MakeRoom, block_object_bytes,
};
use napi::bindgen_prelude::{Error, Result};

use crate::array::memory::WeightsResident;
use crate::array::{DType, MxArray};
use crate::cold_tier::{
    CheckpointFiles, CheckpointLoadGuard, ColdTierGeometry, build_model_fingerprint,
};
use crate::disk_tier::state_disk::{
    EntryLiveCheck, KvPoolHandle, PendingWrite, PersistStatus, Reclaimed, Staged, StateDiskCodec,
    StateDiskEngine, Tick, WriteBehind, anchor_hold_keys, label_of, lineage_keys, missing_keys,
    state_context,
};
use crate::disk_tier::store::{
    DiskCopy, Entry, EntryId, HybridStateStore, Lineage, StateBytes, StateClass, StoreHit,
};
use crate::disk_tier::{
    DiskTier, DiskTierOptions, PersistentIdentity, open_disk_tier_with_queue_depth,
};
use crate::engine::governor::governor::{Failure, Governor, Scope};
use crate::engine::governor::host::Pressure;
use crate::engine::governor::ledger::{
    ClaimClass, ClaimId, ClaimRank, ClaimSpec, NeedTiming, ReachClass,
};
use crate::models::qwen3_5::dflash2::DFlash2Config;
use crate::models::qwen3_5::draft_context::DraftContextWindow;
use crate::transformer::KvFormat;
use crate::transformer::paged_kv_cache_adapter::{
    ChainPrefetch, ChainPrefetchStart, ColdTierContext, PagedKVCacheAdapter, RestoreUploadBudget,
    SeqId,
};

pub(crate) use crate::disk_tier::state_disk::ReadWait;

use super::config::Inkling2Config;
use super::kv_cache::Inkling2KVCacheCoordinator;
use super::memory::{
    DRAFT_WINDOW_HEADER_BYTES, draft_window_span_bytes, global_visit_count, short_conv_state_bytes,
    swa_visit_count, swa_window_blocks,
};
use super::short_conv::{Inkling2ShortConvState, VisitShortConvState};

/// Default rolling prefill checkpoint spacing (tokens).
pub const INKLING2_CHECKPOINT_INTERVAL: u32 = 4096;

/// Default minimum prefix depth / reply length (tokens) for write-behind & long-reply preemption.
pub const INKLING2_WRITE_BEHIND_MIN_TOKENS: usize = 2048;

/// Default hard cap on RAM-resident state anchors in `Inkling2StateStore`.
pub const INKLING2_DEFAULT_RAM_STATES: usize = 16;

/// Default backoff delay (seconds) after a failed/refused SSD spill or upgrade before retrying.
const INKLING2_SPILL_BACKOFF_SECS: f64 = 10.0;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    pub static CHECKPOINT_INTERVAL_OVERRIDE: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
    pub static WRITE_BEHIND_MIN_TOKENS_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    pub static WRITE_BEHIND_DELAY_OVERRIDE: std::cell::Cell<Option<f64>> =
        const { std::cell::Cell::new(None) };
    pub static STAGING_WAIT_OVERRIDE: std::cell::Cell<Option<Duration>> =
        const { std::cell::Cell::new(None) };
}

pub fn checkpoint_interval_tokens() -> u32 {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = CHECKPOINT_INTERVAL_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    INKLING2_CHECKPOINT_INTERVAL
}

pub fn write_behind_min_tokens() -> usize {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        if let Some(v) = WRITE_BEHIND_MIN_TOKENS_OVERRIDE.with(std::cell::Cell::get) {
            return v;
        }
        crate::disk_tier::state_disk::MINIMUM_TOKENS as usize
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        INKLING2_WRITE_BEHIND_MIN_TOKENS
    }
}

fn spill_backoff_secs() -> f64 {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = WRITE_BEHIND_DELAY_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    INKLING2_SPILL_BACKOFF_SECS
}

fn upgrade_retry_after() -> Instant {
    Instant::now() + Duration::from_secs_f64(spill_backoff_secs().max(0.0))
}

/// Longest an uncontended turn-end capture waits for an in-flight write to return `staging`.
const INKLING2_STAGING_WAIT: Duration = Duration::from_millis(250);

fn staging_wait_limit() -> Duration {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = STAGING_WAIT_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    INKLING2_STAGING_WAIT
}

/// True when any per-block `extra_keys` entry carries multimodal image digests.
#[inline]
fn has_image_extra_keys(extra_keys: &[Vec<u64>]) -> bool {
    extra_keys.iter().any(|keys| !keys.is_empty())
}

/// Whether an `Ordinary` state should pass `head = true` to
/// `WriteBehind::record_published`: explicit prompt heads always do, and
/// image-bearing turns shorter than the write-behind text floor (`2048` in
/// release) also do on persistent tiers because re-running the vision encoder
/// and image prefill after restart is far costlier than reading one SSD blob.
#[inline]
pub fn write_behind_head_for_ordinary(
    effective_is_head: bool,
    extra_keys: &[Vec<u64>],
    boundary: u32,
) -> bool {
    let min_tokens =
        write_behind_min_tokens().max(crate::disk_tier::state_disk::MINIMUM_TOKENS as usize);
    effective_is_head || (has_image_extra_keys(extra_keys) && (boundary as usize) < min_tokens)
}

/// Whether Tier 1a `Failure::EngineBudget` recovery inside `capture_boundary`
/// may call `gov.clear_free_pool()`.
///
/// On Metal, clearing the free pool is cheap and always permitted. On CUDA
/// (`!host_has_metal`), `clear_free_pool()` triggers `cudaMemPoolTrimTo(0)`
/// which stalls in-flight compute kernels, so only uncontended turn-end
/// `StateClass::Ordinary` captures (`allow_staging_wait == true`) may clear it;
/// mid-turn checkpoints and contended captures skip directly to lossless
/// store-RAM reclaim / Tier 2 direct-to-SSD.
#[inline]
pub fn should_clear_free_pool_on_engine_budget(
    host_has_metal: bool,
    class: StateClass,
    opts: CaptureOptions,
) -> bool {
    host_has_metal || (class == StateClass::Ordinary && opts.allow_staging_wait)
}

/// Shared host-heap payload for one [`PackedDraftWindow`].
///
/// Once attached to an [`Inkling2StateStore`]'s [`HostBudgetAccount`], its exact byte charge stays
/// live across both `self.store` and any live sequence clones (e.g. `block_boundary_draft_window`),
/// releasing automatically when the final `Arc<TrackedPackedBytes>` drops.
pub struct TrackedPackedBytes {
    pub bytes: Vec<u8>,
    account: OnceLock<Arc<HostBudgetAccount>>,
}

impl std::fmt::Debug for TrackedPackedBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrackedPackedBytes")
            .field("len", &self.bytes.len())
            .field("tracked", &self.account.get().is_some())
            .finish()
    }
}

impl PartialEq for TrackedPackedBytes {
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes
    }
}

impl Eq for TrackedPackedBytes {}

impl Deref for TrackedPackedBytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.bytes
    }
}

impl Drop for TrackedPackedBytes {
    fn drop(&mut self) {
        if let Some(account) = self.account.get() {
            account.sub_packed_dw_bytes(self.bytes.len() as u64);
        }
    }
}

impl TrackedPackedBytes {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            account: OnceLock::new(),
        }
    }

    pub fn attach_to(&self, account: &Arc<HostBudgetAccount>) {
        if !self.bytes.is_empty() && self.account.set(Arc::clone(account)).is_ok() {
            account.add_packed_dw_bytes(self.bytes.len() as u64);
        }
    }

    pub fn is_tracked_by(&self, account: &Arc<HostBudgetAccount>) -> bool {
        self.account
            .get()
            .is_some_and(|bound| Arc::ptr_eq(bound, account))
    }
}

/// Flat, host-resident snapshot of one DFlash2 4-bit [`DraftContextWindow`] ring buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedDraftWindow {
    pub bytes: Arc<TrackedPackedBytes>,
    pub width: u32,
    pub slots: u32,
    pub begin: u32,
    pub end: u32,
}

impl PackedDraftWindow {
    /// Snapshot a live [`DraftContextWindow`] into one flat host `Arc<TrackedPackedBytes>` buffer.
    pub fn from_window(window: &DraftContextWindow) -> Result<Self> {
        let nbytes = usize::try_from(window.nbytes())
            .map_err(|_| Error::from_reason("Inkling2 draft window size overflows usize"))?;
        let buf = window.host_bytes()?;
        if buf.len() != nbytes {
            return Err(Error::from_reason(
                "Inkling2 PackedDraftWindow::from_window failed to serialize window bytes",
            ));
        }
        Ok(Self {
            bytes: Arc::new(TrackedPackedBytes::new(buf)),
            width: window.width(),
            slots: window.slots(),
            begin: window.begin(),
            end: window.end(),
        })
    }

    /// Stable pointer identity of the underlying packed byte buffer for deduplication.
    pub fn ptr_id(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    pub fn attach_to(&self, account: &Arc<HostBudgetAccount>) {
        self.bytes.attach_to(account);
    }

    pub fn is_tracked_by(&self, account: &Arc<HostBudgetAccount>) -> bool {
        self.bytes.is_tracked_by(account)
    }

    /// Materialize a fresh [`DraftContextWindow`] populated from this packed snapshot.
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn to_window(&self) -> Result<DraftContextWindow> {
        let mut window = DraftContextWindow::new(self.width, self.slots)?;
        if !window.read_bytes(&self.bytes, self.begin, self.end)? {
            return Err(Error::from_reason(
                "Inkling2 PackedDraftWindow::to_window failed to restore window bytes",
            ));
        }
        Ok(window)
    }

    /// Load this packed snapshot directly into an existing [`DraftContextWindow`] in place.
    /// Returns `Ok(false)` on geometry, length, or bounds mismatch.
    pub fn load_into(&self, dst: &mut DraftContextWindow) -> Result<bool> {
        if dst.width() != self.width || dst.slots() != self.slots {
            return Ok(false);
        }
        dst.read_bytes(&self.bytes, self.begin, self.end)
    }

    /// True iff this packed window covers the complete trailing
    /// `[boundary.saturating_sub(slots), boundary)` range with an exact 4-bit payload.
    pub fn is_complete_for(&self, boundary: u32) -> bool {
        self.width > 0
            && self.slots > 0
            && self.end == boundary
            && self.begin == boundary.saturating_sub(self.slots)
            && self.bytes.len() as u64 == DraftContextWindow::bytes(self.width, self.slots)
    }
}

/// Block-boundary DFlash2 context window snapshot held per live sequence until a
/// checkpoint or turn-end state is actually published into [`Inkling2StateStore`].
///
/// - Live prefill/decode stores [`BoundaryDraftWindow::Device`] (detached MLX GPU
///   buffer) so crossing 32-token boundaries never stalls decode or copies 2.53 MiB
///   to host RAM unless `capture_boundary` actually publishes a state.
/// - Restored sequences from `StateStore` retain [`BoundaryDraftWindow::Packed`]
///   (`Arc<TrackedPackedBytes>`) without an unnecessary GPU upload when the suffix will refill
///   the ring before the next boundary.
pub enum BoundaryDraftWindow {
    Device(DraftContextWindow),
    Packed(PackedDraftWindow),
}

impl BoundaryDraftWindow {
    fn to_packed_for(
        &self,
        geom: &Inkling2StateGeometry,
        boundary: u32,
        pack_device: impl FnOnce(&DraftContextWindow) -> Result<PackedDraftWindow>,
    ) -> Result<Option<PackedDraftWindow>> {
        if geom.draft_window_span_bytes == 0
            || geom.draft_window_width == 0
            || geom.draft_window_slots == 0
        {
            return Ok(None);
        }
        match self {
            BoundaryDraftWindow::Packed(dw) => {
                if dw.width == geom.draft_window_width
                    && dw.slots == geom.draft_window_slots
                    && dw.is_complete_for(boundary)
                {
                    Ok(Some(dw.clone()))
                } else {
                    Ok(None)
                }
            }
            BoundaryDraftWindow::Device(dw) => {
                if dw.width() == geom.draft_window_width
                    && dw.slots() == geom.draft_window_slots
                    && dw.end() == boundary
                    && dw.begin() == boundary.saturating_sub(geom.draft_window_slots)
                {
                    pack_device(dw).map(|packed| packed.is_complete_for(boundary).then_some(packed))
                } else {
                    Ok(None)
                }
            }
        }
    }
}

pub enum DraftWindowInput<'a> {
    #[cfg(feature = "test-hooks")]
    Packed(&'a PackedDraftWindow),
    Boundary(&'a BoundaryDraftWindow),
}

impl DraftWindowInput<'_> {
    fn matches_geometry_for(&self, geom: &Inkling2StateGeometry, boundary: u32) -> bool {
        if geom.draft_window_span_bytes == 0
            || geom.draft_window_width == 0
            || geom.draft_window_slots == 0
        {
            return false;
        }
        match *self {
            #[cfg(feature = "test-hooks")]
            DraftWindowInput::Packed(dw) => {
                dw.width == geom.draft_window_width
                    && dw.slots == geom.draft_window_slots
                    && dw.is_complete_for(boundary)
            }
            DraftWindowInput::Boundary(BoundaryDraftWindow::Packed(dw)) => {
                dw.width == geom.draft_window_width
                    && dw.slots == geom.draft_window_slots
                    && dw.is_complete_for(boundary)
            }
            DraftWindowInput::Boundary(BoundaryDraftWindow::Device(dw)) => {
                dw.width() == geom.draft_window_width
                    && dw.slots() == geom.draft_window_slots
                    && dw.end() == boundary
                    && dw.begin() == boundary.saturating_sub(geom.draft_window_slots)
            }
        }
    }

    fn new_host_bytes_for(
        &self,
        geom: &Inkling2StateGeometry,
        boundary: u32,
        account: &Arc<HostBudgetAccount>,
    ) -> u64 {
        if !self.matches_geometry_for(geom, boundary) {
            return 0;
        }
        match *self {
            #[cfg(feature = "test-hooks")]
            DraftWindowInput::Packed(dw) => {
                if dw.is_tracked_by(account) {
                    0
                } else {
                    dw.bytes.len() as u64
                }
            }
            DraftWindowInput::Boundary(BoundaryDraftWindow::Packed(dw)) => {
                if dw.is_tracked_by(account) {
                    0
                } else {
                    dw.bytes.len() as u64
                }
            }
            DraftWindowInput::Boundary(BoundaryDraftWindow::Device(_)) => {
                DraftContextWindow::bytes(geom.draft_window_width, geom.draft_window_slots)
            }
        }
    }
}

/// Pack a 48-visit [`Inkling2ShortConvState`] directly into a caller-provided little-endian BF16
/// byte slice (`geom.conv_span_bytes` long) with zero intermediate host allocation.
pub fn pack_short_conv_state_into(
    geom: &Inkling2StateGeometry,
    conv: &Inkling2ShortConvState,
    conv_buf: &mut [u8],
) -> std::result::Result<(), String> {
    if conv.visits.len() != geom.num_visits as usize {
        return Err(format!(
            "Inkling2 ShortConv visit count {} != {}",
            conv.visits.len(),
            geom.num_visits
        ));
    }
    let conv_len = usize::try_from(geom.conv_span_bytes)
        .map_err(|_| "Inkling2 ShortConv span overflows usize".to_string())?;
    if conv_buf.len() != conv_len {
        return Err(format!(
            "Inkling2 ShortConv buffer length {} != expected {conv_len}",
            conv_buf.len()
        ));
    }
    let hist = geom.conv_history as usize;
    let kv_elems = hist * geom.kv_dim as usize;
    let hidden_elems = hist * geom.hidden_size as usize;

    // On CUDA, batch-copy all 4*N BF16 conv state tensors in ONE pinned GPU-gathered
    // D2H transfer without calling `to_uint16_native()` (which calls
    // `move_to_unified_memory` 192x and migrates live GPU state buffers to host).
    if cfg!(target_endian = "little") && crate::accelerator::cuda_ops_available() {
        let total_tensors = conv.visits.len().saturating_mul(4);
        let mut bf16_arrays: Vec<MxArray> = Vec::with_capacity(total_tensors);
        let mut dst_offsets: Vec<usize> = Vec::with_capacity(total_tensors);
        let mut nbytes: Vec<usize> = Vec::with_capacity(total_tensors);
        let mut cursor = 0usize;
        let mut stage_bf16 =
            |arr: &MxArray, expected_elems: usize| -> std::result::Result<(), String> {
                let dt = arr
                    .dtype()
                    .map_err(|e| format!("Inkling2 ShortConv dtype failed: {e}"))?;
                let bf16 = if dt == DType::BFloat16 {
                    arr.clone()
                } else {
                    arr.astype(DType::BFloat16)
                        .map_err(|e| format!("Inkling2 ShortConv cast to bf16 failed: {e}"))?
                };
                let actual_elems = bf16
                    .size()
                    .map_err(|e| format!("Inkling2 ShortConv size failed: {e}"))?;
                if actual_elems != expected_elems as u64 {
                    return Err(format!(
                        "Inkling2 ShortConv element count {actual_elems} != {expected_elems}"
                    ));
                }
                let byte_len = expected_elems
                    .checked_mul(2)
                    .ok_or_else(|| "Inkling2 ShortConv buffer overflow".to_string())?;
                let next_cursor = cursor
                    .checked_add(byte_len)
                    .filter(|&end| end <= conv_buf.len())
                    .ok_or_else(|| "Inkling2 ShortConv buffer overflow".to_string())?;
                bf16_arrays.push(bf16);
                dst_offsets.push(cursor);
                nbytes.push(byte_len);
                cursor = next_cursor;
                Ok(())
            };
        for visit in &conv.visits {
            stage_bf16(&visit.k, kv_elems)?;
            stage_bf16(&visit.v, kv_elems)?;
            stage_bf16(&visit.attn_post, hidden_elems)?;
            stage_bf16(&visit.mlp_post, hidden_elems)?;
        }
        if cursor != conv_buf.len() {
            return Err(format!(
                "Inkling2 ShortConv packed bytes {cursor} != expected {}",
                conv_buf.len()
            ));
        }

        let pending: Vec<&MxArray> = bf16_arrays
            .iter()
            .filter(|arr| !arr.is_available())
            .collect();
        if !pending.is_empty() {
            MxArray::eval_arrays(&pending)
                .map_err(|e| format!("Inkling2 ShortConv eval failed: {e}"))?;
        }

        let srcs: Vec<*const mlx_sys::mlx_array> = bf16_arrays
            .iter()
            .map(|arr| arr.as_raw_ptr() as *const mlx_sys::mlx_array)
            .collect();
        let src_offsets = vec![0usize; srcs.len()];
        let dst_base = conv_buf.as_mut_ptr();
        let host_dsts: Vec<*mut std::ffi::c_void> = dst_offsets
            .iter()
            .map(|&off| {
                // SAFETY: every `[off..off + byte_len)` window is disjoint and within `conv_buf`.
                unsafe { dst_base.add(off) as *mut std::ffi::c_void }
            })
            .collect();

        // SAFETY: `bf16_arrays` keeps every evaluated MLX array live and `conv_buf` stays
        // exclusively borrowed through completion of this synchronized D2H batch copy.
        let ok = unsafe {
            mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                srcs.as_ptr(),
                src_offsets.as_ptr(),
                host_dsts.as_ptr(),
                nbytes.as_ptr(),
                srcs.len(),
            )
        };
        if ok {
            return Ok(());
        }
        // Fallback below handles non-row-contiguous views or unavailable fast path.
    }

    let mut cursor = 0usize;
    let mut write_bf16 =
        |arr: &MxArray, expected_elems: usize| -> std::result::Result<(), String> {
            let dt = arr
                .dtype()
                .map_err(|e| format!("Inkling2 ShortConv dtype failed: {e}"))?;
            let bf16 = if dt == DType::BFloat16 {
                arr.clone()
            } else {
                arr.astype(DType::BFloat16)
                    .map_err(|e| format!("Inkling2 ShortConv cast to bf16 failed: {e}"))?
            };
            let raw = bf16
                .to_uint16_native()
                .map_err(|e| format!("Inkling2 ShortConv readback failed: {e}"))?;
            if raw.len() != expected_elems {
                return Err(format!(
                    "Inkling2 ShortConv element count {} != {expected_elems}",
                    raw.len()
                ));
            }
            let byte_len = expected_elems * 2;
            let dst = conv_buf
                .get_mut(cursor..cursor + byte_len)
                .ok_or_else(|| "Inkling2 ShortConv buffer overflow".to_string())?;
            for (i, val) in raw.into_iter().enumerate() {
                dst[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
            }
            cursor += byte_len;
            Ok(())
        };
    for visit in &conv.visits {
        write_bf16(&visit.k, kv_elems)?;
        write_bf16(&visit.v, kv_elems)?;
        write_bf16(&visit.attn_post, hidden_elems)?;
        write_bf16(&visit.mlp_post, hidden_elems)?;
    }
    if cursor != conv_buf.len() {
        return Err(format!(
            "Inkling2 ShortConv packed bytes {cursor} != expected {}",
            conv_buf.len()
        ));
    }
    Ok(())
}

/// Pack a 48-visit [`Inkling2ShortConvState`] into a flat little-endian BF16 byte buffer
/// (`geom.conv_span_bytes` long) so RAM anchors hold pure host bytes with zero pinned GPU arrays.
pub fn pack_short_conv_state(
    geom: &Inkling2StateGeometry,
    conv: &Inkling2ShortConvState,
) -> std::result::Result<Arc<Vec<u8>>, String> {
    let conv_len = usize::try_from(geom.conv_span_bytes)
        .map_err(|_| "Inkling2 ShortConv span overflows usize".to_string())?;
    let mut conv_buf = vec![0u8; conv_len];
    pack_short_conv_state_into(geom, conv, &mut conv_buf)?;
    Ok(Arc::new(conv_buf))
}

/// Read raw physical SWA blocks covering `[max(0, boundary - sliding_window) .. boundary)` for
/// `seq_id` directly into the fixed-size `swa_buf` staging slice (`geom.swa_span_bytes` long)
/// with zero intermediate host allocation, zero-padding any unused tail identically to
/// [`Inkling2StateGeometry::encode_into`].
fn read_sliding_raw_blocks_into(
    coordinator: &Inkling2KVCacheCoordinator,
    geom: &Inkling2StateGeometry,
    seq_id: SeqId,
    boundary: u32,
    swa_buf: &mut [u8],
) -> std::result::Result<(), String> {
    let swa_len = usize::try_from(geom.swa_span_bytes)
        .map_err(|_| "Inkling2 SWA span overflows usize".to_string())?;
    if swa_buf.len() != swa_len {
        return Err(format!(
            "Inkling2 SWA staging slice length {} != expected {swa_len}",
            swa_buf.len()
        ));
    }
    if swa_len == 0 {
        return Ok(());
    }
    let swa = coordinator
        .sliding_adapter()
        .ok_or_else(|| "Inkling2 StateDisk: missing sliding adapter".to_string())?;
    let bs = swa.block_size();
    let sw = swa.sliding_window();
    if sw == 0 || bs == 0 || boundary == 0 || !boundary.is_multiple_of(bs) {
        return Err(format!(
            "Inkling2 SWA direct read: invalid geometry (sw={sw}, bs={bs}, boundary={boundary})"
        ));
    }
    let table = swa
        .block_table_for(seq_id)
        .ok_or_else(|| format!("Inkling2 SWA direct read: missing seq {seq_id}"))?;
    if table.num_tokens() < boundary {
        return Err(format!(
            "Inkling2 SWA direct read: boundary {boundary} exceeds seq {seq_id} tokens {}",
            table.num_tokens()
        ));
    }
    let first_live_block = boundary.saturating_sub(sw) / bs;
    let total_blocks = boundary / bs;
    let live_blocks = total_blocks.saturating_sub(first_live_block) as usize;
    let expected_live_bytes = geom.live_swa_bytes(boundary)?;
    if expected_live_bytes > swa_len {
        return Err(format!(
            "Inkling2 SWA live bytes {expected_live_bytes} exceed span {swa_len}"
        ));
    }
    let releasable = swa.releasable_blocks_of(&[seq_id]);
    let mut block_ids = Vec::with_capacity(live_blocks);
    for b_idx in first_live_block as usize..total_blocks as usize {
        let block = table.blocks().get(b_idx).ok_or_else(|| {
            format!("Inkling2 SWA direct read: missing block {b_idx} for seq {seq_id}")
        })?;
        if !releasable.contains(&block.block_id) {
            return Err(format!(
                "Inkling2 SWA direct read: live block {b_idx} was already pruned to null"
            ));
        }
        block_ids.push(block.block_id);
    }
    swa.layer_kv_pool()
        .read_blocks_all_layers_into(&block_ids, &mut swa_buf[..expected_live_bytes])?;
    if expected_live_bytes < swa_len {
        swa_buf[expected_live_bytes..].fill(0);
    }
    Ok(())
}

/// Unpack a flat little-endian BF16 ShortConv byte buffer (`geom.conv_span_bytes` long) back into
/// a live 48-visit [`Inkling2ShortConvState`].
pub fn unpack_short_conv_state(
    geom: &Inkling2StateGeometry,
    conv_data: &[u8],
) -> std::result::Result<Inkling2ShortConvState, String> {
    let expected_len = usize::try_from(geom.conv_span_bytes)
        .map_err(|_| "Inkling2 ShortConv span overflows usize".to_string())?;
    if conv_data.len() != expected_len {
        return Err(format!(
            "Inkling2 ShortConv payload length {} != expected {expected_len}",
            conv_data.len()
        ));
    }
    let hist = geom.conv_history as i64;
    let kv_cols = geom.kv_dim as i64;
    let hidden_cols = geom.hidden_size as i64;
    let kv_elems = (geom.conv_history as usize) * (geom.kv_dim as usize);
    let hidden_elems = (geom.conv_history as usize) * (geom.hidden_size as usize);
    let mut cursor = 0usize;
    let mut read_bf16 = |elems: usize, shape: &[i64]| -> std::result::Result<MxArray, String> {
        let byte_len = elems * 2;
        let src = conv_data
            .get(cursor..cursor + byte_len)
            .ok_or_else(|| "Inkling2 ShortConv payload truncated".to_string())?;
        cursor += byte_len;
        let mut raw = Vec::with_capacity(elems);
        for pair in src.as_chunks::<2>().0 {
            raw.push(u16::from_le_bytes(*pair));
        }
        MxArray::from_bfloat16(&raw, shape)
            .map_err(|e| format!("Inkling2 ShortConv decode array failed: {e}"))
    };

    let mut visits = Vec::with_capacity(geom.num_visits as usize);
    for _ in 0..geom.num_visits {
        let k = read_bf16(kv_elems, &[hist, kv_cols])?;
        let v = read_bf16(kv_elems, &[hist, kv_cols])?;
        let attn_post = read_bf16(hidden_elems, &[hist, hidden_cols])?;
        let mlp_post = read_bf16(hidden_elems, &[hist, hidden_cols])?;
        visits.push(VisitShortConvState {
            k,
            v,
            attn_post,
            mlp_post,
        });
    }
    if cursor != conv_data.len() {
        return Err(format!(
            "Inkling2 ShortConv unpacked bytes {cursor} != expected {}",
            conv_data.len()
        ));
    }
    Ok(Inkling2ShortConvState {
        visits,
        kernel_size: (geom.conv_history as usize) + 1,
    })
}

/// Exact geometry of Inkling-2-Mini's 1 content-keyed state blob:
/// - Span 0: `max_swa_blocks` raw physical blocks across all `swa_layers` (`40`) SWA visits
///   (INT8 KTM codes + fp32 scales, or BF16; zero-padded when `boundary < sliding_window`).
/// - Span 1: all `num_visits` (`48`) ShortConv(`k=4`) rolling states (`k, v, attn_post, mlp_post`)
///   in BF16.
/// - Span 2 (optional, when DFlash2 is attached): `[valid_flag: u32, window_begin: u32]` header
///   followed by the 4-bit [`DraftContextWindow`] ring buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inkling2StateGeometry {
    pub swa_layers: u32,
    pub max_swa_blocks: u32,
    pub swa_key_blob_bytes: u64,
    pub swa_value_blob_bytes: u64,
    pub swa_span_bytes: u64,
    pub num_visits: u32,
    pub conv_history: u32,
    pub kv_dim: u32,
    pub hidden_size: u32,
    pub conv_span_bytes: u64,
    pub draft_window_width: u32,
    pub draft_window_slots: u32,
    pub draft_window_span_bytes: u64,
    pub block_size: u32,
    pub sliding_window: u32,
    pub kv_format: KvFormat,
}

impl Inkling2StateGeometry {
    pub fn from_coordinator(
        config: &Inkling2Config,
        coordinator: &Inkling2KVCacheCoordinator,
    ) -> Result<Self> {
        Self::from_coordinator_with_draft(config, coordinator, None)
    }

    pub fn from_coordinator_with_draft(
        config: &Inkling2Config,
        coordinator: &Inkling2KVCacheCoordinator,
        dflash2: Option<&DFlash2Config>,
    ) -> Result<Self> {
        let block_size = coordinator.block_size().max(1);
        let sliding_window = u32::try_from(config.sliding_window)
            .map_err(|_| Error::from_reason("Inkling2 sliding_window overflows u32"))?;
        let swa_layers = u32::try_from(swa_visit_count(config))
            .map_err(|_| Error::from_reason("Inkling2 swa_layers overflows u32"))?;
        let max_swa_blocks = if swa_layers > 0 {
            swa_window_blocks(config, block_size)
        } else {
            0
        };
        let (swa_key_blob_bytes, swa_value_blob_bytes) = if swa_layers > 0 {
            coordinator
                .sliding_block_blob_bytes()
                .map_err(Error::from_reason)?
                .ok_or_else(|| {
                    Error::from_reason("Inkling2 StateDisk: missing sliding adapter blob geometry")
                })?
        } else {
            (0, 0)
        };
        let per_swa_block = u64::from(swa_layers)
            .checked_mul(swa_key_blob_bytes.saturating_add(swa_value_blob_bytes))
            .ok_or_else(|| Error::from_reason("Inkling2 StateDisk: SWA block bytes overflow"))?;
        let swa_span_bytes = u64::from(max_swa_blocks)
            .checked_mul(per_swa_block)
            .ok_or_else(|| Error::from_reason("Inkling2 StateDisk: SWA span bytes overflow"))?;

        let num_visits = u32::try_from(config.num_layer_visits())
            .map_err(|_| Error::from_reason("Inkling2 num_visits overflows u32"))?;
        let conv_history = u32::try_from(config.sconv_kernel_size.saturating_sub(1))
            .map_err(|_| Error::from_reason("Inkling2 conv_history overflows u32"))?;
        let kv_dim = u32::try_from(config.num_key_value_heads.saturating_mul(config.head_dim))
            .map_err(|_| Error::from_reason("Inkling2 kv_dim overflows u32"))?;
        let hidden_size = u32::try_from(config.hidden_size)
            .map_err(|_| Error::from_reason("Inkling2 hidden_size overflows u32"))?;
        let conv_span_bytes = short_conv_state_bytes(config);

        let (draft_window_width, draft_window_slots, draft_window_span_bytes) = match dflash2 {
            Some(cfg) => {
                let width = cfg.context_width();
                let slots = u32::try_from(cfg.sliding_window).map_err(|_| {
                    Error::from_reason("Inkling2 DFlash2 sliding_window overflows u32")
                })?;
                let span = draft_window_span_bytes(Some(cfg));
                (width, slots, span)
            }
            None => (0, 0, 0),
        };

        Ok(Self {
            swa_layers,
            max_swa_blocks,
            swa_key_blob_bytes,
            swa_value_blob_bytes,
            swa_span_bytes,
            num_visits,
            conv_history,
            kv_dim,
            hidden_size,
            conv_span_bytes,
            draft_window_width,
            draft_window_slots,
            draft_window_span_bytes,
            block_size,
            sliding_window,
            kv_format: coordinator.kv_format(),
        })
    }

    pub fn spans(&self) -> Vec<u64> {
        let mut s = Vec::with_capacity(3);
        if self.swa_span_bytes > 0 {
            s.push(self.swa_span_bytes);
        }
        if self.conv_span_bytes > 0 {
            s.push(self.conv_span_bytes);
        }
        if self.draft_window_span_bytes > 0 {
            s.push(self.draft_window_span_bytes);
        }
        s
    }

    pub fn payload_bytes(&self) -> u64 {
        self.swa_span_bytes
            .saturating_add(self.conv_span_bytes)
            .saturating_add(self.draft_window_span_bytes)
    }

    pub fn geometry_string(&self) -> String {
        if self.draft_window_span_bytes > 0 {
            format!(
                "inkling2-state:v2 swa={}:{}:{}:{}:{} conv={}:{}:{}:{} bs={} fmt={} dw={}:{}",
                self.swa_layers,
                self.max_swa_blocks,
                self.swa_key_blob_bytes,
                self.swa_value_blob_bytes,
                self.sliding_window,
                self.num_visits,
                self.conv_history,
                self.kv_dim,
                self.hidden_size,
                self.block_size,
                self.kv_format.as_str(),
                self.draft_window_width,
                self.draft_window_slots,
            )
        } else {
            format!(
                "inkling2-state:v1 swa={}:{}:{}:{}:{} conv={}:{}:{}:{} bs={} fmt={}",
                self.swa_layers,
                self.max_swa_blocks,
                self.swa_key_blob_bytes,
                self.swa_value_blob_bytes,
                self.sliding_window,
                self.num_visits,
                self.conv_history,
                self.kv_dim,
                self.hidden_size,
                self.block_size,
                self.kv_format.as_str(),
            )
        }
    }

    /// Number of live SWA physical blocks at block-aligned `boundary_tokens`.
    pub fn live_swa_blocks(&self, boundary_tokens: u32) -> u32 {
        if self.swa_layers == 0 || boundary_tokens == 0 {
            return 0;
        }
        let first_live = boundary_tokens.saturating_sub(self.sliding_window) / self.block_size;
        let total = boundary_tokens / self.block_size;
        total.saturating_sub(first_live)
    }

    /// Exact flat SWA byte length for the live blocks at `boundary_tokens`.
    pub fn live_swa_bytes(&self, boundary_tokens: u32) -> std::result::Result<usize, String> {
        if self.swa_span_bytes == 0 {
            return Ok(0);
        }
        let live_blocks = self.live_swa_blocks(boundary_tokens);
        if live_blocks > self.max_swa_blocks {
            return Err(format!(
                "Inkling2 SWA live_blocks {live_blocks} exceeds max {}",
                self.max_swa_blocks
            ));
        }
        let per_layer = self
            .swa_key_blob_bytes
            .checked_add(self.swa_value_blob_bytes)
            .ok_or_else(|| "Inkling2 SWA per-layer bytes overflow".to_string())?;
        let per_block = u64::from(self.swa_layers)
            .checked_mul(per_layer)
            .ok_or_else(|| "Inkling2 SWA per-block bytes overflow".to_string())?;
        let live_bytes = u64::from(live_blocks)
            .checked_mul(per_block)
            .ok_or_else(|| "Inkling2 SWA live bytes overflow".to_string())?;
        usize::try_from(live_bytes)
            .map_err(|_| "Inkling2 SWA live bytes overflow usize".to_string())
    }

    /// Encode a flat [`Inkling2StateAnchor`] into the fixed-size `into` staging buffer.
    pub fn encode_into(
        &self,
        boundary_tokens: u32,
        anchor: &Inkling2StateAnchor,
        into: &mut [u8],
    ) -> std::result::Result<(), String> {
        let total_len = usize::try_from(self.payload_bytes())
            .map_err(|_| "Inkling2 state payload overflows usize".to_string())?;
        if into.len() != total_len {
            return Err(format!(
                "Inkling2 state staging size mismatch: {} != {total_len}",
                into.len()
            ));
        }
        let swa_len = usize::try_from(self.swa_span_bytes)
            .map_err(|_| "Inkling2 SWA span overflows usize".to_string())?;
        let conv_len = usize::try_from(self.conv_span_bytes)
            .map_err(|_| "Inkling2 ShortConv span overflows usize".to_string())?;
        let (swa_buf, rest) = into.split_at_mut(swa_len);
        let (conv_buf, dw_buf) = rest.split_at_mut(conv_len);

        // Span 0: flat SWA trailing window raw blocks (zero-padded to fixed span length).
        if swa_len > 0 {
            let expected_live_bytes = self.live_swa_bytes(boundary_tokens)?;
            if anchor.swa_data.len() != expected_live_bytes || expected_live_bytes > swa_len {
                return Err(format!(
                    "Inkling2 SWA flat byte length {} != expected {expected_live_bytes} (span {swa_len})",
                    anchor.swa_data.len()
                ));
            }
            swa_buf[..expected_live_bytes].copy_from_slice(&anchor.swa_data);
            if expected_live_bytes < swa_len {
                swa_buf[expected_live_bytes..].fill(0);
            }
        } else if !anchor.swa_data.is_empty() {
            return Err(format!(
                "Inkling2 SWA flat bytes non-empty ({}) for zero-SWA geometry",
                anchor.swa_data.len()
            ));
        }

        // Span 1: flat 48-visit ShortConv(k=4) ring states in BF16 little-endian u16.
        if anchor.conv_data.len() != conv_buf.len() {
            return Err(format!(
                "Inkling2 ShortConv flat byte length {} != expected {}",
                anchor.conv_data.len(),
                conv_buf.len()
            ));
        }
        conv_buf.copy_from_slice(&anchor.conv_data);

        // Span 2: optional DFlash2 DraftContextWindow `[valid_flag: u32, window_begin: u32, raw_4bit_bytes]`.
        if self.draft_window_span_bytes > 0 {
            let header_len = DRAFT_WINDOW_HEADER_BYTES as usize;
            let raw_len = dw_buf
                .len()
                .checked_sub(header_len)
                .ok_or_else(|| "Inkling2 draft window span smaller than header".to_string())?;
            if let Some(dw) = anchor.draft_window.as_ref() {
                if dw.width != self.draft_window_width
                    || dw.slots != self.draft_window_slots
                    || dw.bytes.len() != raw_len
                    || dw.end != boundary_tokens
                    || dw.begin > dw.end
                    || dw.end - dw.begin > dw.slots
                {
                    return Err(format!(
                        "Inkling2 draft window mismatch: got {}x{} [{}, {}) ({} B) for boundary \
                         {boundary_tokens} (expected {}x{}, {raw_len} B)",
                        dw.width,
                        dw.slots,
                        dw.begin,
                        dw.end,
                        dw.bytes.len(),
                        self.draft_window_width,
                        self.draft_window_slots
                    ));
                }
                dw_buf[0..4].copy_from_slice(&1u32.to_le_bytes());
                dw_buf[4..8].copy_from_slice(&dw.begin.to_le_bytes());
                dw_buf[header_len..].copy_from_slice(&dw.bytes);
            } else {
                dw_buf.fill(0);
            }
        }
        Ok(())
    }

    /// Decode a flat [`Inkling2StateAnchor`] from a validated state blob payload.
    pub fn decode_from(
        &self,
        boundary_tokens: u32,
        payload: &[u8],
    ) -> std::result::Result<Inkling2StateAnchor, String> {
        let total_len = usize::try_from(self.payload_bytes())
            .map_err(|_| "Inkling2 state payload overflows usize".to_string())?;
        if payload.len() != total_len {
            return Err(format!(
                "Inkling2 state payload length {} != {total_len}",
                payload.len()
            ));
        }
        let swa_len = usize::try_from(self.swa_span_bytes)
            .map_err(|_| "Inkling2 SWA span overflows usize".to_string())?;
        let conv_len = usize::try_from(self.conv_span_bytes)
            .map_err(|_| "Inkling2 ShortConv span overflows usize".to_string())?;
        let (swa_buf, rest) = payload.split_at(swa_len);
        let (conv_buf, dw_buf) = rest.split_at(conv_len);

        // Span 0: live flat SWA bytes.
        let swa_data: Arc<Vec<u8>> = if swa_len > 0 {
            let expected_live_bytes = self.live_swa_bytes(boundary_tokens)?;
            if expected_live_bytes > swa_len {
                return Err(format!(
                    "Inkling2 SWA live bytes {expected_live_bytes} exceed span {swa_len}"
                ));
            }
            Arc::new(swa_buf[..expected_live_bytes].to_vec())
        } else {
            Arc::new(Vec::new())
        };

        // Span 1: flat ShortConv bytes.
        let conv_data: Arc<Vec<u8>> = Arc::new(conv_buf.to_vec());

        // Span 2: optional DFlash2 DraftContextWindow.
        let draft_window = if self.draft_window_span_bytes > 0 {
            let header_len = DRAFT_WINDOW_HEADER_BYTES as usize;
            if dw_buf.len() < header_len {
                return Err("Inkling2 draft window span truncated".to_string());
            }
            let valid_flag = u32::from_le_bytes([dw_buf[0], dw_buf[1], dw_buf[2], dw_buf[3]]);
            let window_begin = u32::from_le_bytes([dw_buf[4], dw_buf[5], dw_buf[6], dw_buf[7]]);
            match valid_flag {
                0 => None,
                1 => {
                    let raw = &dw_buf[header_len..];
                    let expected_raw = usize::try_from(DraftContextWindow::bytes(
                        self.draft_window_width,
                        self.draft_window_slots,
                    ))
                    .map_err(|_| "Inkling2 draft window size overflows usize".to_string())?;
                    if raw.len() != expected_raw
                        || window_begin > boundary_tokens
                        || boundary_tokens - window_begin > self.draft_window_slots
                    {
                        return Err(format!(
                            "Inkling2 draft window decode invalid bounds [{window_begin}, \
                             {boundary_tokens}) for slots={} (raw {} != {expected_raw})",
                            self.draft_window_slots,
                            raw.len()
                        ));
                    }
                    Some(PackedDraftWindow {
                        bytes: Arc::new(TrackedPackedBytes::new(raw.to_vec())),
                        width: self.draft_window_width,
                        slots: self.draft_window_slots,
                        begin: window_begin,
                        end: boundary_tokens,
                    })
                }
                other => {
                    return Err(format!("Inkling2 draft window invalid valid_flag={other}"));
                }
            }
        } else {
            None
        };

        let cached_bytes = (swa_data.len() as u64)
            .saturating_add(conv_data.len() as u64)
            .saturating_add(draft_window.as_ref().map_or(0, |d| d.bytes.len() as u64));
        Ok(Inkling2StateAnchor {
            swa_data,
            conv_data,
            draft_window,
            cached_bytes,
        })
    }
}

/// In-memory hybrid state snapshot at one block-aligned prefix boundary:
/// - `swa_data`: flat raw physical block buffer for Group 1 (40 SWA visits, `<= 32` blocks).
/// - `conv_data`: flat little-endian BF16 buffer for 48-visit ShortConv(`k=4`) rolling states.
/// - `draft_window`: optional flat 4-bit DFlash2 [`PackedDraftWindow`] snapshot.
///
/// Holds NO Global (Group 0) KV copy and NO live MLX GPU tensors: Group 0 blocks stay
/// content-addressed in the Global `PagedKVCacheAdapter` and are kept resident via
/// `set_state_marks`, while `Arc<Vec<u8>>` moves readback buffers in O(1) with zero copy.
#[derive(Clone)]
pub struct Inkling2StateAnchor {
    pub swa_data: Arc<Vec<u8>>,
    pub conv_data: Arc<Vec<u8>>,
    pub draft_window: Option<PackedDraftWindow>,
    pub cached_bytes: u64,
}

impl Inkling2StateAnchor {
    /// Host RAM bytes exclusively owned by this anchor (`Arc::strong_count == 1`).
    ///
    /// Shared `Arc<[u8]>` buffers (such as a `PackedDraftWindow` still cloned inside a live
    /// sequence's `block_boundary_draft_window`) remain resident when this anchor drops and must
    /// not be credited to the governor as reclaimed RAM.
    pub fn exclusive_ram_bytes(&self) -> u64 {
        let swa = if Arc::strong_count(&self.swa_data) == 1 {
            self.swa_data.len() as u64
        } else {
            0
        };
        let conv = if Arc::strong_count(&self.conv_data) == 1 {
            self.conv_data.len() as u64
        } else {
            0
        };
        let dw = self
            .draft_window
            .as_ref()
            .filter(|dw| Arc::strong_count(&dw.bytes) == 1)
            .map_or(0, |dw| dw.bytes.len() as u64);
        swa.saturating_add(conv).saturating_add(dw)
    }
}

impl StateBytes for Inkling2StateAnchor {
    fn state_bytes(&self) -> u64 {
        self.cached_bytes
    }
}

/// Counters tracking Inkling2's StateDisk lifecycle (useful for telemetry and parity gates).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inkling2DiskCounters {
    pub ram_hits: u64,
    pub ssd_hits: u64,
    pub async_ssd_restores: u64,
    pub offloads: u64,
    pub offload_failures: u64,
    pub invalidations: u64,
    pub disk_state_publications: u64,
    pub publication_refusals: u64,
    pub checkpoints_published: u64,
    pub ordinary_published: u64,
    pub adopted: u64,
}

/// Policy flags for [`Inkling2StateStore::capture_boundary_with_options`].
#[derive(Clone, Copy, Debug)]
pub struct CaptureOptions {
    /// When `true` (publishing a prompt junction / head / turn end), detach `seq_checkpoints`
    /// without retiring the prior rolling checkpoint so another conversation sharing the
    /// earlier prefix still hits it as a disposable `Checkpoint`.
    pub keep_prev_checkpoint: bool,
    /// When `true` and publishing `StateClass::Ordinary`, enqueue into background `WriteBehind`.
    /// Set `false` for preempted long replies (`Reply::Kept` semantics: protected from
    /// Checkpoint-first eviction and spilled on reclaim, without eager write-behind).
    pub enqueue_write_behind: bool,
    /// Persistent prompt head (`Splash Cache::persist(..., head = true)`): survives superseding
    /// ordinary turns on a persistent SSD tier.
    pub is_head: bool,
    /// When `true` and publishing `StateClass::Ordinary` via Tier 2 direct-to-SSD, allow a
    /// bounded wait (<= 250ms) for an in-flight write to return the staging buffer.
    /// Must ONLY be set on uncontended turn-end `finalize_paged_turn` (never during scheduled
    /// prefill, never for `Checkpoint`, and never when another scheduled lane is active on the
    /// shared model thread).
    pub allow_staging_wait: bool,
    /// Governor clock timestamp (`governor.now()`) for `WriteBehind::record_published`.
    pub now: f64,
}

impl Default for CaptureOptions {
    fn default() -> Self {
        Self {
            keep_prev_checkpoint: false,
            enqueue_write_behind: true,
            is_head: false,
            allow_staging_wait: false,
            now: 0.0,
        }
    }
}

/// Inkling2 codec for the shared governor-driven [`StateDiskEngine`].
pub struct Inkling2StateCodec {
    pub geometry: Inkling2StateGeometry,
}

impl StateDiskCodec for Inkling2StateCodec {
    type State = Inkling2StateAnchor;
    type EncodeCtx<'a> = ();

    /// Allow `StateDiskEngine::chain_step` to fill available `ColdCacheManager`
    /// block-writer queue slots per `Tick::Full` (breaking immediately once
    /// `!manager.has_block_room() && Instant::now() >= deadline`, matching Qwen3.5)
    /// instead of stopping after 1 block per tick, while capping single-tick work
    /// via `MAX_CHAIN_CAPTURES_PER_TICK` once `deadline` has elapsed.
    const STOP_CHAIN_AT_DEADLINE: bool = false;

    /// Cap single-tick `chain_step` captures once `deadline` has elapsed to match
    /// `INKLING2_COLD_QUEUE_DEPTH` (`32`), bounding idle `Tick::Full` latency while
    /// letting `flush()` (future deadline) drain without throttling.
    const MAX_CHAIN_CAPTURES_PER_TICK: Option<usize> = Some(32);

    fn encode_into(
        &self,
        _ctx: (),
        _spans: &[u64],
        entry: &Entry<Inkling2StateAnchor>,
        state: &Inkling2StateAnchor,
        into: &mut [u8],
    ) -> Option<u32> {
        let depth = u32::try_from(entry.depth()).ok()?;
        if let Err(err) = self.geometry.encode_into(depth, state, into) {
            tracing::warn!(
                "Inkling2 StateDisk encode failed for entry {}: {err}",
                entry.id()
            );
            return None;
        }
        let window_begin = state.draft_window.as_ref().map_or_else(
            || depth.saturating_sub(self.geometry.sliding_window),
            |dw| dw.begin,
        );
        Some(window_begin)
    }

    fn adopt_copy(&self, _spans: &[u64], label: &ColdStateLabel) -> Option<(u64, u32)> {
        let row = u32::try_from(label.tokens.len()).ok()?;
        let window_begin = if self.geometry.draft_window_slots > 0 {
            row.saturating_sub(self.geometry.draft_window_slots)
        } else {
            row.saturating_sub(self.geometry.sliding_window)
        };
        Some((self.geometry.payload_bytes(), window_begin))
    }
}

/// In-flight off-thread SSD label relabel (`PendingDiskUpgrade::LabelPromote`).
///
/// Owns the [`ColdKeyHold`] pinning both `key` and its complete Global KV chain against
/// competing `MakeRoom::Evict` writes so [`Inkling2StateStore::clear_ram_and_checkpoints`]
/// cannot release the hold while the relabel is still queued or running on the writer thread.
pub struct PendingRelabel {
    pub id: EntryId,
    pub key: ColdCacheKey,
    pub _fallback_hold: ColdKeyHold,
}

/// Deferred publication bookkeeping for a direct-to-SSD write-through enqueued by
/// [`Inkling2StateStore::capture_boundary_to_disk`].
///
/// Neither increments `disk_state_publications` / `checkpoints_published` / `ordinary_published`
/// nor retires `retire_prev_cp` until BOTH `id`'s state blob AND its complete Global KV chain are
/// confirmed durable on SSD (`copy.landed && !copy.chain_owed`). If either the state blob write or
/// a subsequent KV chain block write fails, `protect_prev_cp` remains intact and (when
/// `retire_prev_cp` is set) `seq_checkpoints[seq_id]` restores to it.
///
/// Tracks `protect_prev_cp` (for `keep_prev_checkpoint: false` rolling replacements,
/// `keep_prev_checkpoint: true` prompt-junction / turn-end Ordinary saves, and fallback lookups of
/// the deepest disk-backed ancestor when `seq_checkpoints` was already cleared, e.g. by
/// `scheduled_turn_closed` before `finalize_paged_turn`) separately from `retire_prev_cp`
/// (populated ONLY from `seq_checkpoints[seq_id]` when `!keep_prev_checkpoint`):
/// - Owns `_prev_hold`, a [`ColdKeyHold`] pinning `protect_prev_cp`'s SSD state blob and complete
///   Global KV chain against competing `MakeRoom::Evict` writes (including `id`'s own state blob
///   and KV chain writes under tight SSD quota) for the entire lifetime of this pending publish.
/// - On Case B durable commit, releases `_prev_hold` and retires `retire_prev_cp` ONLY (so
///   `keep_prev_checkpoint: true` and fallback ancestors stay intact on disk).
/// - `count_publication` is `true` for the original creator that enqueued `id` in
///   `capture_boundary_to_disk`, and `false` for follower lanes that adopted an already-pending
///   `existing_id` so `disk_state_publications`, `checkpoints_published`/`ordinary_published`, and
///   `publication_refusals`/`unreported_direct_failures` are never double-counted.
pub struct PendingDirectPublish {
    pub id: EntryId,
    pub seq_id: SeqId,
    pub protect_prev_cp: Option<EntryId>,
    pub retire_prev_cp: Option<EntryId>,
    pub is_checkpoint: bool,
    pub count_publication: bool,
    pub _prev_hold: Option<ColdKeyHold>,
}

/// Predecessor protection resolved for a pending direct-to-SSD publication.
struct ResolvedPendingPrev {
    protect_prev_cp: Option<EntryId>,
    retire_prev_cp: Option<EntryId>,
    prev_hold: Option<ColdKeyHold>,
    /// `true` when `seq_checkpoints[seq_id]` pointed to a landed disk-only checkpoint whose
    /// SSD blob or Global KV chain was already evicted before `prev_hold` could be acquired.
    seq_prev_disk_lost: bool,
}

/// Acquire a [`ColdKeyHold`] pinning `id`'s SSD state blob and complete Global KV chain against
/// competing `MakeRoom::Evict` writes if `id` currently has a disk copy.
fn hold_disk_entry_keys(
    store: &HybridStateStore<Inkling2StateAnchor>,
    disk: &Inkling2StateDisk,
    id: EntryId,
) -> Option<ColdKeyHold> {
    let entry = store.get(id)?;
    let copy = entry.disk()?;
    let hold_keys = anchor_hold_keys(&disk.tier, entry, copy.key);
    Some(disk.tier.manager.hold_keys(hold_keys))
}

/// Pin `id`'s SSD state blob and complete Global KV chain via [`ColdKeyHold`] FIRST, then verify
/// under `ColdCacheManager`'s index lock (`entry_disk_restorable`) that `id` is durably backed on
/// SSD (`landed && !chain_owed`, state blob present in `ColdGroup::DFlash2State`, and every Global
/// KV block in `entry.chain()` present in `ColdGroup::Kv`).
///
/// Because `ColdCacheManager::hold_keys` registers all keys before `contains_in` locks
/// `shared.index` and `clear_key` holds `shared.held` across the hold check, unlink, and index
/// removal under `shared.index`, returning `Some(hold)` guarantees every backing object exists on
/// SSD and cannot be evicted by any in-flight or future `MakeRoom::Evict` / `fit_quota` pass while
/// `hold` stays alive.
fn hold_and_verify_disk_entry_durable(
    store: &HybridStateStore<Inkling2StateAnchor>,
    disk: &Inkling2StateDisk,
    id: EntryId,
) -> Option<ColdKeyHold> {
    let entry = store.get(id)?;
    let copy = entry.disk()?;
    if !copy.landed || copy.chain_owed {
        return None;
    }
    let hold = hold_disk_entry_keys(store, disk, id)?;
    if disk.entry_disk_restorable(entry) {
        Some(hold)
    } else {
        drop(hold);
        None
    }
}

/// Outcome of polling completed off-thread SSD label relabels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RelabelPollOutcome {
    landed: bool,
    landed_ok: u64,
    failures: u64,
    resync: bool,
    failed_id: Option<EntryId>,
}

/// Model-owned StateDisk tier for Inkling-2-Mini backed by the shared
/// [`StateDiskEngine`] (single reusable host staging buffer, dual-lane
/// `ColdCacheManager` writer, 8-layer Global KV chain cursor, shared `WriteBehind`).
pub struct Inkling2StateDisk {
    pub engine: StateDiskEngine<Inkling2StateCodec>,
    pub write_behind: WriteBehind,
    /// The landing pages the governor last read from this tier.
    pub published_landing: u32,
    pub counters: Inkling2DiskCounters,
    /// Dedicated channel for off-thread `ColdCacheManager::enqueue_state_relabel` completions
    /// (kept separate from `engine.landed_tx` so `StateDiskEngine::poll_offload` never
    /// overwrites `engine.staging` or clears `entry.disk` on relabel completion/refusal).
    relabel_tx: std::sync::mpsc::Sender<mlx_paged_attn::StateRelabelLanded>,
    relabel_rx: std::sync::mpsc::Receiver<mlx_paged_attn::StateRelabelLanded>,
    /// In-flight off-thread `LabelPromote` rewrite (kept separate from `engine.pending` so
    /// `entry.disk()` remains `Some(DiskCopy { landed: true, .. })` and `engine.staging` stays
    /// free for concurrent restores throughout the rewrite).
    pub pending_relabel: Option<PendingRelabel>,
    /// Direct-to-SSD publications awaiting confirmed durability of BOTH their state blob AND their
    /// full Global KV chain (`landed && !chain_owed`) before retiring `retire_prev_cp` and
    /// incrementing `disk_state_publications`. Multiple entries may be tracked simultaneously
    /// because `staging` frees as soon as a blob lands while its KV chain is still draining.
    pub pending_direct_publishes: Vec<PendingDirectPublish>,
}

impl Deref for Inkling2StateDisk {
    type Target = StateDiskEngine<Inkling2StateCodec>;

    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}

impl DerefMut for Inkling2StateDisk {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.engine
    }
}

impl Inkling2StateDisk {
    pub fn new(
        tier: Arc<DiskTier>,
        geometry: Inkling2StateGeometry,
        global_block_bytes: u64,
    ) -> Result<Self> {
        let spans = geometry.spans();
        let geometry_str = geometry.geometry_string();
        let write_behind = WriteBehind::new(tier.persistent);
        let engine = StateDiskEngine::new(
            tier,
            spans,
            geometry_str,
            global_block_bytes,
            Inkling2StateCodec { geometry },
        )
        .ok_or_else(|| Error::from_reason("Inkling2 StateDisk staging size overflows usize"))?;
        let (relabel_tx, relabel_rx) = std::sync::mpsc::channel();
        Ok(Self {
            engine,
            write_behind,
            published_landing: 0,
            counters: Inkling2DiskCounters::default(),
            relabel_tx,
            relabel_rx,
            pending_relabel: None,
            pending_direct_publishes: Vec::new(),
        })
    }

    /// Whether any state write or off-thread label relabel is currently in flight.
    pub fn writing(&self) -> bool {
        self.engine.writing() || self.pending_relabel.is_some()
    }

    /// Entry ID of the in-flight state write or off-thread label relabel, if any.
    pub fn pending_write_id(&self) -> Option<EntryId> {
        self.engine
            .pending
            .as_ref()
            .map(|p| p.id)
            .or_else(|| self.pending_relabel.as_ref().map(|p| p.id))
    }

    /// Wait up to 50 ms (never past `deadline`) for either an off-thread relabel or a normal
    /// `StateDiskEngine` landing, re-queueing the event so the next poll observes it.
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
            if !self.engine.writing() && self.engine.chain.is_none() {
                if let Ok(landing) = self
                    .relabel_rx
                    .recv_timeout((deadline - now).min(Duration::from_millis(50)))
                {
                    let _ = self.relabel_tx.send(landing);
                }
                return true;
            }
            if let Ok(landing) = self.engine.landed_rx.try_recv() {
                let _ = self.engine.landed_tx.send(landing);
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
        self.engine.await_landing(deadline)
    }

    /// Drain completed off-thread label relabels from `self.relabel_rx`.
    fn poll_relabel(
        &mut self,
        store: &mut HybridStateStore<Inkling2StateAnchor>,
    ) -> RelabelPollOutcome {
        let mut out = RelabelPollOutcome::default();
        while let Ok(landing) = self.relabel_rx.try_recv() {
            out.landed = true;
            let Some(write) = self.pending_relabel.take_if(|w| w.key == landing.key) else {
                // Unlike initial spills, a relabel only atomically updates the header label of an
                // already-committed durable SSD anchor (`!entry.checkpoint()`), so an unmatched
                // completion must never delete `landing.key` from disk.
                continue;
            };
            if landing.ok {
                out.landed_ok += 1;
                if let Some(chain_missing) = store
                    .get(write.id)
                    .filter(|entry| entry.disk().is_some_and(|copy| copy.key == landing.key))
                    .map(|entry| !self.engine.chain_on_disk(entry))
                    && let Some(copy) = store
                        .disk_mut(write.id)
                        .filter(|copy| copy.key == landing.key)
                {
                    copy.landed = true;
                    copy.bytes = landing.bytes;
                    if chain_missing && !copy.chain_owed {
                        copy.chain_owed = true;
                        out.resync = true;
                    }
                }
                // If the in-memory entry was cleared while the relabel was in flight (e.g., by
                // `clear_ram_and_checkpoints()` during `ResetCaches`), treat the completion as a
                // bookkeeping no-op and leave the committed SSD anchor intact on disk.
            } else {
                out.failures += 1;
                out.failed_id = Some(write.id);
                out.resync = true;
            }
        }
        out
    }

    pub fn entry_disk_restorable(&self, entry: &Entry<Inkling2StateAnchor>) -> bool {
        entry.disk().is_some_and(|copy| {
            copy.landed
                && self
                    .tier
                    .manager
                    .contains_in(&copy.key, ColdGroup::DFlash2State)
                && !entry.chain().is_empty()
                && self.engine.chain_on_disk(entry)
        })
    }

    /// Whether `entry`'s state object plus its complete Global KV chain can ever fit within
    /// `self.tier.limit` (distinguishing permanently un-fittable entries from transient volume
    /// headroom or writer refusals).
    pub fn entry_fits_tier_limit(&self, entry: &Entry<Inkling2StateAnchor>) -> bool {
        let Some(layout) = self.engine.layout(entry.depth()) else {
            return false;
        };
        let state = mlx_paged_attn::state_object_bytes(
            &layout,
            &crate::disk_tier::state_disk::label_of(entry),
        );
        let blocks = entry.chain().len() as u64;
        blocks
            .saturating_mul(self.engine.block_bytes)
            .saturating_add(state)
            <= self.tier.limit
    }
}

/// Queued SSD upgrade, repair, or label promotion:
/// - `InPlace`: RAM-resident entry still holds an intact old `DiskCopy` on SSD that must be
///   preserved on failure (`MakeRoom::Refuse` + rollback). `promote_label` records whether the
///   underlying on-disk copy also still carries `checkpoint: true` so dropping RAM before `InPlace`
///   lands falls back to `LabelPromote`.
/// - `Repair`: the old SSD blob or its Global KV chain was already evicted (or an upgrade
///   landed with `chain_owed == true`), so a fresh replacement blob AND its full Global KV
///   chain must land (`landed && !chain_owed && entry_disk_restorable`) before the repair
///   is complete.
/// - `LabelPromote`: persistent-tier label relabeling for an SSD-backed `Checkpoint` promoted to
///   `Ordinary` (`!entry.checkpoint()`), rewriting its `ColdStateLabel` with `checkpoint: false`
///   under `MakeRoom::Refuse` + rollback (works with or without a RAM copy).
#[derive(Clone, Copy, Debug)]
pub enum PendingDiskUpgrade {
    InPlace {
        retry_after: Instant,
        promote_label: bool,
    },
    Repair {
        retry_after: Instant,
    },
    LabelPromote {
        retry_after: Instant,
    },
}

impl PendingDiskUpgrade {
    fn retry_after(self) -> Instant {
        match self {
            Self::InPlace { retry_after, .. }
            | Self::Repair { retry_after }
            | Self::LabelPromote { retry_after } => retry_after,
        }
    }

    pub fn set_retry_after(&mut self, retry: Instant) {
        match self {
            Self::InPlace { retry_after, .. }
            | Self::Repair { retry_after }
            | Self::LabelPromote { retry_after } => *retry_after = retry,
        }
    }

    fn is_repair(&self) -> bool {
        matches!(self, Self::Repair { .. })
    }
}

/// Discriminant for [`InFlightDiskUpgrade`] so rollback restores the exact pending kind without
/// ever corrupting `entries_missing_draft_window` on a `LabelPromote` failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InFlightDiskUpgradeKind {
    InPlace { promote_label: bool },
    LabelPromote,
}

/// Active in-place SSD upgrade or label-promotion write: retains the previous durable `DiskCopy`
/// for rollback if the replacement write fails before landing.
///
/// Ownership of the [`ColdKeyHold`] pinning `old_copy.key` and its entire Global KV chain lives on
/// [`PendingRelabel`] (for `LabelPromote`) or [`StateDiskEngine`] (for `InPlace`) so
/// [`Inkling2StateStore::clear_ram_and_checkpoints`] does not release the eviction hold while the
/// replacement write is still queued or running on the writer thread.
pub struct InFlightDiskUpgrade {
    pub id: EntryId,
    pub kind: InFlightDiskUpgradeKind,
    pub old_copy: DiskCopy,
}

/// Target coordinator charging Inkling2's host-heap state store into
/// `CacheLimitCoordinator::registered_pool_bytes()` (and thus `Governor::charge()`).
enum HostBudgetTarget {
    Global,
    #[cfg(feature = "test-hooks")]
    Local(Arc<crate::cache_limit::CacheLimitCoordinator>),
}

struct HostBudgetAccountInner {
    target: Option<HostBudgetTarget>,
    guard: Option<crate::cache_limit::HostPoolCacheLimitGuard>,
    store_non_dw_bytes: u64,
    packed_dw_bytes: u64,
    reported_bytes: u64,
}

/// Shared host-budget accounting owner for one [`Inkling2StateStore`] and all live
/// [`TrackedPackedBytes`] allocations published or loaded through it.
pub struct HostBudgetAccount {
    inner: Mutex<HostBudgetAccountInner>,
}

impl HostBudgetAccount {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(HostBudgetAccountInner {
                target: None,
                guard: None,
                store_non_dw_bytes: 0,
                packed_dw_bytes: 0,
                reported_bytes: 0,
            }),
        })
    }

    fn sync_locked(inner: &mut HostBudgetAccountInner) {
        let Some(target) = inner.target.as_ref() else {
            inner.guard = None;
            inner.reported_bytes = 0;
            return;
        };
        let total = inner
            .store_non_dw_bytes
            .saturating_add(inner.packed_dw_bytes);
        if total == 0 {
            inner.guard = None;
            inner.reported_bytes = 0;
            return;
        }
        if total == inner.reported_bytes && inner.guard.is_some() {
            return;
        }
        if let Some(guard) = inner.guard.as_ref() {
            guard.update(total);
        } else {
            let guard = match target {
                HostBudgetTarget::Global => {
                    crate::cache_limit::coordinator().register_host_pool(total)
                }
                #[cfg(feature = "test-hooks")]
                HostBudgetTarget::Local(coord) => coord.register_host_pool_local(total),
            };
            inner.guard = Some(guard);
        }
        inner.reported_bytes = total;
    }

    fn set_target(&self, target: HostBudgetTarget) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(target, HostBudgetTarget::Global)
            && matches!(inner.target, Some(HostBudgetTarget::Global))
        {
            Self::sync_locked(&mut inner);
            return;
        }
        inner.guard = None;
        inner.reported_bytes = 0;
        inner.target = Some(target);
        Self::sync_locked(&mut inner);
    }

    fn set_store_non_dw_bytes(&self, bytes: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.store_non_dw_bytes = bytes;
        Self::sync_locked(&mut inner);
    }

    fn add_packed_dw_bytes(&self, bytes: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.packed_dw_bytes = inner.packed_dw_bytes.saturating_add(bytes);
        Self::sync_locked(&mut inner);
    }

    fn sub_packed_dw_bytes(&self, bytes: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.packed_dw_bytes = inner.packed_dw_bytes.saturating_sub(bytes);
        Self::sync_locked(&mut inner);
    }

    fn packed_dw_bytes(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .packed_dw_bytes
    }
}

/// Complete Inkling-2-Mini hybrid prefix state store (in-memory RAM store + optional StateDisk).
pub struct Inkling2StateStore {
    pub store: HybridStateStore<Inkling2StateAnchor>,
    pub disk: Option<Inkling2StateDisk>,
    /// Hard cap on the number of state anchors kept resident in host RAM.
    pub ram_cap: usize,
    /// Active state-blob geometry (SWA + ShortConv + optional DFlash2 draft context window).
    pub geometry: Option<Inkling2StateGeometry>,
    /// Shared host-budget account charging both `self.store`'s non-draft-window bytes and all
    /// live [`TrackedPackedBytes`] draft windows into `CacheLimitCoordinator`.
    host_budget: Arc<HostBudgetAccount>,
    /// Most recent rolling prefill checkpoint published per active sequence.
    pub seq_checkpoints: HashMap<SeqId, EntryId>,
    /// Entries marked as persistent prompt heads (explicitly via `CaptureOptions::is_head`,
    /// adopted on startup, or promoted on a confirmed non-preemption Checkpoint hit at
    /// `depth >= write_behind_min_tokens()`). Survive superseding turns in `WriteBehind` and
    /// `trim_ram_to_cap_inner` Priority 2b, and are evicted last in Priority 4.
    prompt_heads: HashSet<EntryId>,
    /// Active `HybridStateStore::use_state(block)` pin held per sequence for its current turn's
    /// restored state hit, released via [`Self::end_seq_use`] on turn close, reset, or release.
    seq_used_blocks: HashMap<SeqId, u64>,
    /// Entries known to lack a `PackedDraftWindow` (`draft_window == None`, either captured
    /// without one or decoded from SSD with `valid_flag == 0`) under a v2 draft-window geometry.
    pub entries_missing_draft_window: HashSet<EntryId>,
    /// SSD-only entries adopted on startup whose on-disk `valid_flag` has not yet been decoded.
    pub adopted_unverified_window: HashSet<EntryId>,
    /// Entries awaiting either in-place SSD overwrite (`InPlace`), full blob+chain rewrite
    /// (`Repair`), or persistent-tier checkpoint->ordinary label rewrite (`LabelPromote`), paired
    /// with a `retry_after` backoff instant so failed/refused writes do not tight-loop.
    pub pending_disk_upgrades: HashMap<EntryId, PendingDiskUpgrade>,
    /// In-flight SSD upgrade write: retains the previous durable `DiskCopy` and holds both
    /// `old_copy.key` and its Global KV chain against LRU eviction so a failed replacement write
    /// (even after urgent RAM drop) immediately restores the old SSD hit without data loss.
    pub in_flight_disk_upgrade: Option<InFlightDiskUpgrade>,
    /// Upgrade/repair entry IDs whose recent staging, write, or KV chain capture failed;
    /// drained by `flush_to_disk` into its per-pass failed-upgrade skip set so a repeatedly
    /// failing upgrade/repair never tight-spins until deadline.
    pub recent_failed_upgrades: HashSet<EntryId>,
    /// Ordinary (non-upgrade) entry IDs whose recent staging, write, or KV chain capture failed;
    /// drained alongside `recent_failed_upgrades` by `flush_to_disk` so transient failures return
    /// `false` promptly without tight-spinning while remaining queued in `write_behind`.
    pub recent_failed_spills: HashSet<EntryId>,
    /// Backoff deadline per entry whose recent SSD spill failed or was refused by the writer,
    /// so `trim_ram_to_cap` (and non-forced write-behind) do not tight-loop re-staging the same
    /// refused ordinary entry.
    pub spill_backoff: HashMap<EntryId, Instant>,
    /// RAM-backed entries whose reclaim was deferred while awaiting SSD state/KV chain durability;
    /// once both state blob and Global KV chain are restorable on SSD (with no pending/in-flight
    /// upgrade or active use), drop RAM automatically even when `ram_len() <= ram_cap` so pinned
    /// Global KV pages become evictable immediately.
    demote_ram_on_durable: HashSet<EntryId>,
    /// Counters tracked even when `disk` is disabled.
    pub ram_hits: u64,
    pub checkpoints_published: u64,
    pub ordinary_published: u64,
    pub publication_refusals: u64,
    /// Asynchronous direct-to-SSD publication failures observed in
    /// [`Self::reconcile_pending_direct_publishes`] that have not yet been flushed into
    /// [`Governor::publication_refused`].
    unreported_direct_failures: std::sync::atomic::AtomicU64,
    /// Test-only fault-injection flag: forces the next deferred `BoundaryDraftWindow::Device`
    /// serialization inside `capture_boundary_with_window` to fail.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fail_next_draft_window_pack: bool,
}

impl Drop for Inkling2StateStore {
    fn drop(&mut self) {
        self.host_budget.set_store_non_dw_bytes(0);
    }
}

impl Inkling2StateStore {
    pub fn new(block_size: u32, recency: Arc<CacheRecency>) -> Self {
        let mut store = HybridStateStore::new(block_size);
        store.share_recency(recency);
        Self {
            store,
            disk: None,
            ram_cap: INKLING2_DEFAULT_RAM_STATES,
            geometry: None,
            host_budget: HostBudgetAccount::new(),
            seq_checkpoints: HashMap::new(),
            prompt_heads: HashSet::new(),
            seq_used_blocks: HashMap::new(),
            entries_missing_draft_window: HashSet::new(),
            adopted_unverified_window: HashSet::new(),
            pending_disk_upgrades: HashMap::new(),
            in_flight_disk_upgrade: None,
            recent_failed_upgrades: HashSet::new(),
            recent_failed_spills: HashSet::new(),
            spill_backoff: HashMap::new(),
            demote_ram_on_durable: HashSet::new(),
            ram_hits: 0,
            checkpoints_published: 0,
            ordinary_published: 0,
            publication_refusals: 0,
            unreported_direct_failures: std::sync::atomic::AtomicU64::new(0),
            #[cfg(any(test, feature = "test-hooks"))]
            fail_next_draft_window_pack: false,
        }
    }

    /// Wire this state store to charge its resident host-RAM bytes into the process-wide
    /// [`crate::cache_limit::coordinator()`] (and therefore into `Governor::charge()`).
    pub fn attach_host_budget(&mut self) {
        self.host_budget.set_target(HostBudgetTarget::Global);
        self.sync_host_budget();
    }

    /// Test-only: wire this state store to an isolated [`crate::cache_limit::CacheLimitCoordinator`]
    /// so parallel tests never interfere on process-wide pool totals.
    #[cfg(feature = "test-hooks")]
    pub fn attach_host_budget_to(&mut self, coord: Arc<crate::cache_limit::CacheLimitCoordinator>) {
        self.host_budget.set_target(HostBudgetTarget::Local(coord));
        self.sync_host_budget();
    }

    /// Exact deduplicated host-heap bytes owned directly by `self.store` excluding
    /// [`TrackedPackedBytes`] draft windows tracked by `self.host_budget` (lineage vectors plus
    /// unique RAM anchor `swa_data` and `conv_data` buffers).
    fn store_non_dw_host_bytes(&self) -> u64 {
        let mut seen_ptrs: HashSet<*const u8> = HashSet::new();
        let mut total = 0u64;
        for entry in self.store.entries() {
            let ram_bytes = entry.ram().map_or(0, StateBytes::state_bytes);
            let lineage = entry.state_bytes().saturating_sub(ram_bytes);
            total = total.saturating_add(lineage);
            if let Some(anchor) = entry.ram() {
                if !anchor.swa_data.is_empty() && seen_ptrs.insert(anchor.swa_data.as_ptr()) {
                    total = total.saturating_add(anchor.swa_data.len() as u64);
                }
                if !anchor.conv_data.is_empty() && seen_ptrs.insert(anchor.conv_data.as_ptr()) {
                    total = total.saturating_add(anchor.conv_data.len() as u64);
                }
            }
        }
        total
    }

    /// Exact deduplicated host-heap bytes accounted to this state store: `self.store`'s lineage +
    /// `swa_data` + `conv_data` plus all live [`TrackedPackedBytes`] draft windows attached to
    /// `self.host_budget` (whether currently in `self.store`, cloned in a live sequence's
    /// `block_boundary_draft_window`, or both — never double-counted).
    pub fn host_resident_bytes(&self) -> u64 {
        self.store_non_dw_host_bytes()
            .saturating_add(self.host_budget.packed_dw_bytes())
    }

    /// Synchronize the registered host-pool budget with `self.store_non_dw_host_bytes()` +
    /// `self.host_budget.packed_dw_bytes()`.
    pub fn sync_host_budget(&mut self) {
        let non_dw = self.store_non_dw_host_bytes();
        self.host_budget.set_store_non_dw_bytes(non_dw);
    }

    pub fn request_ram_demote_on_durable(&mut self, id: EntryId) {
        if !self.is_protected_by_pending_direct_publish(id)
            && self.store.get(id).is_some_and(|e| e.ram().is_some())
        {
            self.demote_ram_on_durable.insert(id);
        }
    }

    /// Drop RAM copies for entries in `demote_ram_on_durable` that are now durably restorable on
    /// SSD, even when `ram_len() <= ram_cap`. Returns `true` if any RAM copy was dropped so the
    /// caller can prune tracking and resync Global KV state marks.
    fn demote_requested_ram(&mut self) -> bool {
        if self.demote_ram_on_durable.is_empty() {
            return false;
        }
        let pending_id = self.disk.as_ref().and_then(|d| d.pending_write_id());
        let ready: Vec<EntryId> = self
            .demote_ram_on_durable
            .iter()
            .copied()
            .filter(|&id| {
                !self.is_protected_by_pending_direct_publish(id)
                    && !matches!(
                        self.pending_disk_upgrades.get(&id),
                        Some(
                            PendingDiskUpgrade::InPlace { .. } | PendingDiskUpgrade::Repair { .. }
                        )
                    )
                    && self
                        .in_flight_disk_upgrade
                        .as_ref()
                        .is_none_or(|u| u.id != id)
                    && pending_id != Some(id)
                    && self.store.get(id).is_some_and(|entry| {
                        entry.ram().is_some()
                            && entry.disk().is_some_and(|c| c.landed && !c.chain_owed)
                            && !self.store.in_use(entry.mark())
                            && self
                                .disk
                                .as_ref()
                                .is_some_and(|d| d.entry_disk_restorable(entry))
                    })
            })
            .collect();
        if ready.is_empty() {
            return false;
        }
        for id in ready {
            self.demote_ram_on_durable.remove(&id);
            self.spill_backoff.remove(&id);
            self.store.drop_ram(id);
        }
        self.sync_host_budget();
        true
    }

    fn clear_window_tracking(&mut self, id: EntryId) {
        self.entries_missing_draft_window.remove(&id);
        self.adopted_unverified_window.remove(&id);
    }

    fn clear_upgrade_tracking(&mut self, id: EntryId) {
        self.pending_disk_upgrades.remove(&id);
        self.recent_failed_upgrades.remove(&id);
        self.recent_failed_spills.remove(&id);
        self.spill_backoff.remove(&id);
        self.demote_ram_on_durable.remove(&id);
        if self
            .in_flight_disk_upgrade
            .as_ref()
            .is_some_and(|u| u.id == id)
        {
            self.in_flight_disk_upgrade = None;
        }
        if let Some(disk) = self.disk.as_mut()
            && disk.preserve_entry_on_state_failure == Some(id)
        {
            disk.preserve_entry_on_state_failure = None;
        }
    }

    /// Queue a persistent-tier `checkpoint: true -> false` on-disk label rewrite for an SSD-backed
    /// entry just promoted to `StateClass::Ordinary`.
    ///
    /// No-op on non-persistent or unwritable tiers, or when `Repair` is already queued (since
    /// `Repair` writes `label_of(entry)` fresh). When `InPlace` is already queued, marks its
    /// `promote_label` bit so dropping RAM before `InPlace` lands falls back to `LabelPromote`.
    fn enqueue_label_promote(&mut self, id: EntryId) {
        if !self
            .disk
            .as_ref()
            .is_some_and(|d| d.tier.persistent && d.writable())
        {
            return;
        }
        if !self
            .store
            .get(id)
            .is_some_and(|e| !e.checkpoint() && e.disk().is_some())
        {
            return;
        }
        match self.pending_disk_upgrades.get_mut(&id) {
            Some(PendingDiskUpgrade::InPlace { promote_label, .. }) => {
                *promote_label = true;
                return;
            }
            Some(PendingDiskUpgrade::Repair { .. } | PendingDiskUpgrade::LabelPromote { .. }) => {
                return;
            }
            None => {}
        }
        self.pending_disk_upgrades.insert(
            id,
            PendingDiskUpgrade::LabelPromote {
                retry_after: Instant::now(),
            },
        );
        self.recent_failed_upgrades.remove(&id);
    }

    pub fn is_prompt_head(&self, id: EntryId) -> bool {
        self.prompt_heads.contains(&id)
    }

    #[cfg(feature = "test-hooks")]
    pub fn entry_missing_draft_window(&self, id: EntryId) -> bool {
        self.entries_missing_draft_window.contains(&id)
    }

    pub fn mark_prompt_head(&mut self, id: EntryId) {
        if self.prompt_heads.len() >= 64 {
            let store = &self.store;
            self.prompt_heads.retain(|eid| store.get(*eid).is_some());
        }
        self.prompt_heads.insert(id);
    }

    pub fn end_seq_use(&mut self, seq_id: SeqId) {
        if let Some(block) = self.seq_used_blocks.remove(&seq_id) {
            self.store.end_use(block);
        }
    }

    pub fn end_all_seq_uses(&mut self) {
        for (_, block) in std::mem::take(&mut self.seq_used_blocks) {
            self.store.end_use(block);
        }
    }

    /// Record a confirmed state-store restore hit for `seq_id` on `id`.
    ///
    /// Releases any previous `use_state` pin held by `seq_id`, touches `id`, and pins `id`'s
    /// block via `store.use_state(block)` (which upgrades a `Checkpoint` to `Ordinary`). Strictly
    /// for a hit `Checkpoint` (`was_checkpoint == true`), detaches `seq_checkpoints` and — only
    /// when `!is_preemption_replay && depth >= write_behind_min_tokens()` — marks `id` in
    /// `prompt_heads` and enqueues `WriteBehind(..., head = true)`. Restored `Ordinary` entries
    /// are never added to `prompt_heads`.
    pub fn note_state_hit(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        seq_id: SeqId,
        id: EntryId,
        is_preemption_replay: bool,
        now: f64,
    ) {
        self.end_seq_use(seq_id);
        let Some((was_checkpoint, block, depth, has_ram, has_disk)) =
            self.store.get(id).and_then(|entry| {
                let depth = u32::try_from(entry.depth()).ok()?;
                Some((
                    entry.checkpoint(),
                    entry.mark(),
                    depth,
                    entry.ram().is_some(),
                    entry.disk().is_some(),
                ))
            })
        else {
            return;
        };
        self.store.touch(id);
        if let Some(disk) = self.disk.as_ref() {
            disk.engine.touch_entry(&self.store, id);
        }
        self.store.use_state(block);
        self.seq_used_blocks.insert(seq_id, block);
        if was_checkpoint {
            self.seq_checkpoints.retain(|_, v| *v != id);
            if !is_preemption_replay && depth >= write_behind_min_tokens() as u32 {
                self.mark_prompt_head(id);
                if has_disk {
                    self.enqueue_label_promote(id);
                } else if has_ram
                    && !self.pending_disk_upgrades.contains_key(&id)
                    && let Some(disk) = self.disk.as_mut()
                {
                    let writable = disk.writable();
                    let persistent = disk.tier.persistent;
                    disk.write_behind.record_published(
                        &self.store,
                        writable,
                        persistent,
                        id,
                        depth,
                        now,
                        true,
                    );
                }
            }
            self.sync_marks(coordinator);
        }
    }

    /// When the SSD writer has stopped accepting tracked writes (`!disk.writable()`, e.g. after a
    /// non-space I/O error tripped `ColdCacheManager::tracked_failed`), no remaining `chain_owed`
    /// Global KV blocks can ever be persisted. Retire incomplete disk copies so they never keep
    /// Global KV pages pinned indefinitely, while preserving every already-durable SSD entry
    /// (`landed && !chain_owed`) and every live RAM copy.
    pub fn retire_unwritable_incomplete_disk_copies(&mut self) -> bool {
        let (unwritable, writing) = match self.disk.as_ref() {
            Some(d) => (!d.writable(), d.writing()),
            None => return false,
        };
        if !unwritable {
            return false;
        }
        let mut changed = false;
        if let Some(disk) = self.disk.as_mut()
            && disk.chain.take().is_some()
        {
            changed = true;
        }
        enum Action {
            MarkDurable,
            DropDiskKeepRam(Option<ColdCacheKey>),
            RemoveEntry(Option<ColdCacheKey>),
        }
        let actions: Vec<(EntryId, Action)> = {
            let Some(disk) = self.disk.as_mut() else {
                return changed;
            };
            let tier_closed = disk.tier.is_closed();
            self.store
                .entries()
                .filter_map(|entry| {
                    let copy = entry.disk()?;
                    let id = entry.id();
                    if copy.landed && !copy.chain_owed {
                        return None;
                    }
                    if copy.landed && copy.chain_owed {
                        if !tier_closed && disk.engine.has_verify_backoff(id) {
                            return None;
                        }
                        if !tier_closed && disk.entry_disk_restorable(entry) {
                            match disk.engine.verify_landed_entry_live(&self.store, id) {
                                EntryLiveCheck::Live => return Some((id, Action::MarkDurable)),
                                EntryLiveCheck::Unverified => return None,
                                EntryLiveCheck::Missing => {}
                            }
                        }
                        return if entry.ram().is_none() {
                            Some((id, Action::RemoveEntry(Some(copy.key))))
                        } else {
                            Some((id, Action::DropDiskKeepRam(Some(copy.key))))
                        };
                    }
                    if !writing {
                        return if entry.ram().is_none() {
                            Some((id, Action::RemoveEntry(None)))
                        } else {
                            Some((id, Action::DropDiskKeepRam(None)))
                        };
                    }
                    None
                })
                .collect()
        };
        if actions.is_empty() {
            return changed;
        }
        for (id, action) in actions {
            match action {
                Action::MarkDurable => {
                    if let Some(copy) = self.store.disk_mut(id) {
                        copy.chain_owed = false;
                        changed = true;
                    }
                }
                Action::DropDiskKeepRam(key) => {
                    if let Some(key) = key
                        && let Some(disk) = self.disk.as_ref()
                    {
                        let tier = Arc::clone(&disk.tier);
                        let _ = tier.while_held(|| {
                            tier.manager.remove(&key);
                        });
                    }
                    self.store.set_disk(id, None);
                    self.clear_upgrade_tracking(id);
                    changed = true;
                }
                Action::RemoveEntry(key) => {
                    if let Some(key) = key
                        && let Some(disk) = self.disk.as_ref()
                    {
                        let tier = Arc::clone(&disk.tier);
                        let _ = tier.while_held(|| {
                            tier.manager.remove(&key);
                        });
                    }
                    let is_pending_direct = self
                        .disk
                        .as_ref()
                        .is_some_and(|d| d.pending_direct_publishes.iter().any(|p| p.id == id));
                    if !is_pending_direct {
                        self.seq_checkpoints.retain(|_, v| *v != id);
                    }
                    self.clear_window_tracking(id);
                    self.clear_upgrade_tracking(id);
                    self.prompt_heads.remove(&id);
                    self.store.remove(id);
                    changed = true;
                }
            }
        }
        if self.reconcile_pending_direct_publishes() {
            changed = true;
        }
        self.seq_checkpoints
            .retain(|_, id| self.store.get(*id).is_some());
        if changed {
            self.sync_host_budget();
        }
        changed
    }

    fn mark_repair_failed(&mut self, id: EntryId, retry: Instant) {
        if !self.store.get(id).is_some_and(|e| e.ram().is_some()) {
            self.pending_disk_upgrades.remove(&id);
            self.recent_failed_upgrades.remove(&id);
            return;
        }
        self.pending_disk_upgrades
            .insert(id, PendingDiskUpgrade::Repair { retry_after: retry });
        self.spill_backoff.insert(id, retry);
        self.recent_failed_upgrades.insert(id);
    }

    /// Clear `Repair` entries once both their replacement state blob AND complete Global KV chain
    /// are landed and restorable on SSD. If a landed `Repair` copy already lost its blob or chain
    /// before repair completion, strip the dead copy and re-queue it for fresh repair.
    fn reconcile_completed_disk_repairs(&mut self) {
        let mut completed = Vec::new();
        let mut stale_landed = Vec::new();
        for (&id, kind) in &self.pending_disk_upgrades {
            if !kind.is_repair() {
                continue;
            }
            let Some(entry) = self.store.get(id) else {
                continue;
            };
            let Some(copy) = entry.disk().copied() else {
                continue;
            };
            if !copy.landed || copy.chain_owed {
                continue;
            }
            if self
                .disk
                .as_ref()
                .is_some_and(|d| d.entry_disk_restorable(entry))
            {
                completed.push(id);
            } else {
                stale_landed.push((id, copy.key));
            }
        }
        for id in completed {
            self.pending_disk_upgrades.remove(&id);
            self.recent_failed_upgrades.remove(&id);
            self.spill_backoff.remove(&id);
        }
        for (id, key) in stale_landed {
            if let Some(disk) = self.disk.as_ref() {
                disk.tier.manager.remove(&key);
            }
            self.store.set_disk(id, None);
        }
    }

    fn prune_entry_tracking(&mut self) {
        self.seq_checkpoints
            .retain(|_, id| self.store.get(*id).is_some());
        self.prompt_heads.retain(|id| self.store.get(*id).is_some());
        self.entries_missing_draft_window
            .retain(|id| self.store.get(*id).is_some());
        self.adopted_unverified_window
            .retain(|id| self.store.get(*id).is_some());
        // Retain pending upgrades/repairs/label promotions:
        // - `InPlace`: requires RAM; if disk was evicted, transitions to `Repair`; if RAM vanished
        //   while `promote_label` was set on a persistent writable tier, falls back to `LabelPromote`.
        // - `Repair`: requires RAM.
        // - `LabelPromote`: does NOT require RAM; stays alive on a persistent writable tier while
        //   `!entry.checkpoint() && entry.disk().is_some()` (and transitions to `Repair` if disk
        //   was evicted while RAM is still resident).
        let persistent_writable = self
            .disk
            .as_ref()
            .is_some_and(|d| d.tier.persistent && d.writable());
        self.pending_disk_upgrades.retain(|&id, kind| {
            let Some(entry) = self.store.get(id) else {
                return false;
            };
            match kind {
                PendingDiskUpgrade::LabelPromote { .. } => {
                    if !persistent_writable || entry.checkpoint() {
                        return false;
                    }
                    if entry.disk().is_some() {
                        return true;
                    }
                    if entry.ram().is_some() {
                        *kind = PendingDiskUpgrade::Repair {
                            retry_after: Instant::now(),
                        };
                        return true;
                    }
                    false
                }
                PendingDiskUpgrade::InPlace { promote_label, .. } => {
                    if entry.ram().is_none() {
                        if *promote_label
                            && persistent_writable
                            && !entry.checkpoint()
                            && entry.disk().is_some()
                        {
                            *kind = PendingDiskUpgrade::LabelPromote {
                                retry_after: Instant::now(),
                            };
                            return true;
                        }
                        return false;
                    }
                    if entry.disk().is_none() {
                        *kind = PendingDiskUpgrade::Repair {
                            retry_after: Instant::now(),
                        };
                    }
                    true
                }
                PendingDiskUpgrade::Repair { .. } => entry.ram().is_some(),
            }
        });
        self.recent_failed_upgrades
            .retain(|id| self.store.get(*id).is_some());
        self.recent_failed_spills
            .retain(|id| self.store.get(*id).is_some());
        self.spill_backoff.retain(|id, _| {
            self.store.get(*id).is_some_and(|e| e.ram().is_some())
                || self.pending_disk_upgrades.contains_key(id)
        });
        self.demote_ram_on_durable
            .retain(|id| self.store.get(*id).is_some_and(|e| e.ram().is_some()));
    }

    /// Snapshot ordinary RAM-backed entries whose landed SSD blob still owes its Global KV chain
    /// (excluding pending/in-flight upgrades) before polling or ticking `StateDiskEngine`, so an
    /// eviction of that `chain_owed` state blob via `ColdCacheManager::take_evicted` is reconciled
    /// identically to a chain-step failure.
    fn ordinary_chain_owed_ids(&self) -> Vec<EntryId> {
        self.store
            .entries()
            .filter(|entry| {
                let id = entry.id();
                !entry.checkpoint()
                    && entry.ram().is_some()
                    && entry.disk().is_some_and(|c| c.chain_owed)
                    && !matches!(
                        self.pending_disk_upgrades.get(&id),
                        Some(
                            PendingDiskUpgrade::InPlace { .. } | PendingDiskUpgrade::Repair { .. }
                        )
                    )
                    && self
                        .in_flight_disk_upgrade
                        .as_ref()
                        .is_none_or(|u| u.id != id)
            })
            .map(Entry::id)
            .collect()
    }

    /// Whether every block of `id`'s Global KV chain is still available in either hot GPU RAM
    /// or SSD (the exact condition under which retrying an invalidated spill can succeed).
    fn chain_recoverable(&self, coordinator: &Inkling2KVCacheCoordinator, id: EntryId) -> bool {
        let Some(entry) = self.store.get(id) else {
            return false;
        };
        if entry.chain().is_empty() {
            return false;
        }
        let full = coordinator.full_adapter();
        let disk = self.disk.as_ref();
        let kv_keys = disk.map(|d| d.engine.kv_chain_keys(entry));
        entry.chain().iter().enumerate().all(|(idx, &hash)| {
            full.prefix_cached(hash)
                || disk.zip(kv_keys.as_ref()).is_some_and(|(d, keys)| {
                    keys.get(idx)
                        .is_some_and(|key| d.tier.manager.contains_in(key, ColdGroup::Kv))
                })
        })
    }

    /// Whether an ordinary (non-upgrade) RAM entry is eligible to retry background `WriteBehind`
    /// after a transient headroom/writer failure or `gone` invalidation.
    pub fn is_retryable_ordinary_wb(
        &self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
    ) -> bool {
        let Some(entry) = self.store.get(id) else {
            return false;
        };
        let persistent = self.disk.as_ref().is_some_and(|d| d.tier.persistent);
        let depth_u32 = u32::try_from(entry.depth()).unwrap_or(u32::MAX);
        let is_persistent_head = persistent
            && write_behind_head_for_ordinary(
                self.is_prompt_head(id),
                entry.extra_keys(),
                depth_u32,
            );
        !entry.checkpoint()
            && entry.ram().is_some()
            && entry.disk().is_none()
            && !self.pending_disk_upgrades.contains_key(&id)
            && self
                .in_flight_disk_upgrade
                .as_ref()
                .is_none_or(|u| u.id != id)
            && (entry.depth() >= write_behind_min_tokens() || is_persistent_head)
            && self
                .disk
                .as_ref()
                .is_some_and(|d| d.writable() && d.entry_fits_tier_limit(entry))
            && self.chain_recoverable(coordinator, id)
    }

    /// Reconcile an in-flight ordinary, repair, or upgrade spill after `StateDiskEngine::poll_offload`,
    /// `chain_step`, or `tick` (called BEFORE `reconcile_in_flight_disk_upgrade`, which may restore
    /// `old_copy`):
    /// - If `pending_before` landed cleanly, clear any `spill_backoff` for it.
    /// - For every entry whose state write or Global KV chain failed or was invalidated (including
    ///   `gone` / `lost` invalidations with `offload_failures == 0` and evicted `chain_owed` state
    ///   blobs), record `spill_backoff`, update any pending `Repair` tracking (or re-queue
    ///   recoverable ordinary RAM entries onto `write_behind` and record them in
    ///   `recent_failed_spills`), and return all failed IDs so `trim_ram_to_cap_inner` skips them.
    fn reconcile_spill_outcome(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        pending_before: Option<EntryId>,
        chain_before: Option<EntryId>,
        state_failed_id: Option<EntryId>,
        chain_failed_ids: &[Option<EntryId>],
        ordinary_owed_before: &[EntryId],
    ) -> Vec<EntryId> {
        let mut failed_ids = Vec::new();
        let retry = upgrade_retry_after();
        let mut record_failure = |this: &mut Self, id: EntryId| {
            if failed_ids.contains(&id) {
                return;
            }
            failed_ids.push(id);
            if this.store.get(id).is_some() {
                this.spill_backoff.insert(id, retry);
            }
            if matches!(
                this.pending_disk_upgrades.get(&id),
                Some(PendingDiskUpgrade::Repair { .. })
            ) {
                this.mark_repair_failed(id, retry);
            } else if !matches!(
                this.pending_disk_upgrades.get(&id),
                Some(PendingDiskUpgrade::InPlace { .. })
            ) && this
                .in_flight_disk_upgrade
                .as_ref()
                .is_none_or(|u| u.id != id)
                && this
                    .store
                    .get(id)
                    .is_some_and(|e| !e.checkpoint() && e.ram().is_some() && e.disk().is_none())
            {
                // If an initial checkpoint write or owed chain failed while `LabelPromote` was
                // queued, drop the obsolete `LabelPromote` so the RAM-resident promoted entry
                // falls back cleanly to retryable ordinary write-behind (`checkpoint: false`).
                this.pending_disk_upgrades.remove(&id);
                let requeue = this.is_retryable_ordinary_wb(coordinator, id);
                let is_head = this.is_prompt_head(id);
                if requeue
                    && let Some((depth, wb_head)) = this.store.get(id).and_then(|e| {
                        let depth = u32::try_from(e.depth()).ok()?;
                        let wb_head =
                            write_behind_head_for_ordinary(is_head, e.extra_keys(), depth);
                        Some((depth, wb_head))
                    })
                    && let Some(disk) = this.disk.as_mut()
                {
                    let writable = disk.writable();
                    let persistent = disk.tier.persistent;
                    disk.write_behind.record_published(
                        &this.store,
                        writable,
                        persistent,
                        id,
                        depth,
                        0.0,
                        wb_head,
                    );
                }
                this.recent_failed_spills.insert(id);
            }
        };

        if let Some(pid) = pending_before {
            let still_pending = self
                .disk
                .as_ref()
                .is_some_and(|d| d.pending_write_id() == Some(pid));
            if !still_pending {
                let landed_cleanly = state_failed_id != Some(pid)
                    && self
                        .store
                        .get(pid)
                        .is_some_and(|e| e.disk().is_some_and(|c| c.landed));
                if landed_cleanly {
                    self.spill_backoff.remove(&pid);
                } else {
                    record_failure(self, pid);
                }
            }
        }
        if let Some(sid) = state_failed_id {
            record_failure(self, sid);
        }
        for cid in chain_failed_ids.iter().copied().flatten() {
            record_failure(self, cid);
        }
        if let Some(cid) = chain_before {
            let still_chaining = self
                .disk
                .as_ref()
                .is_some_and(|d| d.chain.as_ref().is_some_and(|c| c.id == cid));
            if !still_chaining && self.store.get(cid).is_some_and(|e| e.disk().is_none()) {
                record_failure(self, cid);
            }
        }
        for &oid in ordinary_owed_before {
            if self
                .store
                .get(oid)
                .is_some_and(|e| e.ram().is_some() && e.disk().is_none())
            {
                record_failure(self, oid);
            }
        }
        failed_ids
    }

    /// Reconcile `in_flight_disk_upgrade` after `StateDiskEngine::poll_offload` or `tick`:
    /// - If the replacement write landed and its Global KV chain is restorable, drop `old_copy`.
    /// - If the replacement write landed with `chain_owed == true` (or missing KV blocks),
    ///   transition to `PendingDiskUpgrade::Repair` until the chain completes too.
    /// - If the replacement write failed while the old SSD blob is still intact on disk,
    ///   restore `old_copy` onto `self.store` immediately so no durable SSD hit is lost,
    ///   re-queue the upgrade with backoff, and return `Some(id)`.
    /// - If the replacement write failed AND the old SSD blob was also evicted, transition to
    ///   `PendingDiskUpgrade::Repair` with backoff and return `Some(id)`.
    fn reconcile_in_flight_disk_upgrade(
        &mut self,
        failed_state_id: Option<EntryId>,
    ) -> Option<EntryId> {
        let id = self.in_flight_disk_upgrade.as_ref()?.id;
        let still_pending = self
            .disk
            .as_ref()
            .is_some_and(|d| d.pending_write_id() == Some(id));
        if still_pending {
            return None;
        }
        let InFlightDiskUpgrade {
            id,
            kind,
            mut old_copy,
        } = self.in_flight_disk_upgrade.take()?;
        if let Some(disk) = self.disk.as_mut()
            && disk.preserve_entry_on_state_failure == Some(id)
        {
            disk.preserve_entry_on_state_failure = None;
        }
        let failed = failed_state_id == Some(id);
        if !failed
            && let Some(entry) = self.store.get(id)
            && let Some(copy) = entry.disk()
            && copy.landed
        {
            self.recent_failed_upgrades.remove(&id);
            let restorable = !copy.chain_owed
                && self
                    .disk
                    .as_ref()
                    .is_some_and(|d| d.entry_disk_restorable(entry));
            if !restorable && entry.ram().is_some() {
                self.pending_disk_upgrades.insert(
                    id,
                    PendingDiskUpgrade::Repair {
                        retry_after: Instant::now(),
                    },
                );
            }
            return None;
        }
        let old_still_on_disk = self.disk.as_ref().is_some_and(|d| {
            d.tier
                .manager
                .contains_in(&old_copy.key, ColdGroup::DFlash2State)
        });
        if old_still_on_disk && let Some(entry) = self.store.get(id) {
            if let Some(disk) = self.disk.as_ref() {
                old_copy.chain_owed = !disk.engine.chain_on_disk(entry);
            }
            let has_ram = entry.ram().is_some();
            let is_ordinary = !entry.checkpoint();
            if entry.disk().copied() != Some(old_copy) {
                self.store.set_disk(id, Some(old_copy));
            }
            let persistent_writable = self
                .disk
                .as_ref()
                .is_some_and(|d| d.tier.persistent && d.writable());
            let retry = upgrade_retry_after();
            match kind {
                InFlightDiskUpgradeKind::InPlace { promote_label } => {
                    if has_ram {
                        self.pending_disk_upgrades.insert(
                            id,
                            PendingDiskUpgrade::InPlace {
                                retry_after: retry,
                                promote_label,
                            },
                        );
                        self.recent_failed_upgrades.insert(id);
                    } else {
                        if self
                            .resolve_geometry()
                            .is_some_and(|g| g.draft_window_span_bytes > 0)
                        {
                            self.entries_missing_draft_window.insert(id);
                        }
                        if promote_label && persistent_writable && is_ordinary {
                            self.pending_disk_upgrades.insert(
                                id,
                                PendingDiskUpgrade::LabelPromote { retry_after: retry },
                            );
                            self.recent_failed_upgrades.insert(id);
                        }
                    }
                }
                InFlightDiskUpgradeKind::LabelPromote => {
                    // Never mark `entries_missing_draft_window` on a `LabelPromote` rollback:
                    // the existing SSD blob still carries its original draft-window state.
                    if persistent_writable && is_ordinary {
                        match self.pending_disk_upgrades.get_mut(&id) {
                            Some(PendingDiskUpgrade::InPlace {
                                retry_after,
                                promote_label,
                            }) => {
                                *retry_after = retry;
                                *promote_label = true;
                            }
                            Some(PendingDiskUpgrade::Repair { .. }) => {}
                            Some(PendingDiskUpgrade::LabelPromote { retry_after }) => {
                                *retry_after = retry;
                            }
                            None => {
                                self.pending_disk_upgrades.insert(
                                    id,
                                    PendingDiskUpgrade::LabelPromote { retry_after: retry },
                                );
                            }
                        }
                    }
                    self.recent_failed_upgrades.insert(id);
                }
            }
            return Some(id);
        }
        // Fallback SSD copy is also gone (e.g. corrupt source pruned during relabel):
        // clear any stale `DiskCopy` metadata before repairing from RAM or removing the entry.
        if let Some(disk) = self.disk.as_mut()
            && disk.chain.as_ref().is_some_and(|c| c.id == id)
        {
            disk.chain = None;
        }
        if self.store.get(id).is_some_and(|e| e.disk().is_some()) {
            self.store.set_disk(id, None);
        }
        if self.store.get(id).is_some_and(|e| e.ram().is_some()) {
            self.mark_repair_failed(id, upgrade_retry_after());
            return Some(id);
        }
        // Neither RAM nor the fallback SSD copy survived: remove the now-empty entry cleanly.
        if self.store.get(id).is_some_and(|e| e.disk().is_none()) {
            self.clear_window_tracking(id);
            self.clear_upgrade_tracking(id);
            self.prompt_heads.remove(&id);
            self.store.remove(id);
            self.sync_host_budget();
            return Some(id);
        }
        None
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn set_in_flight_upgrade_for_test(&mut self, id: EntryId, old_copy: DiskCopy) {
        self.in_flight_disk_upgrade = Some(InFlightDiskUpgrade {
            id,
            kind: InFlightDiskUpgradeKind::InPlace {
                promote_label: false,
            },
            old_copy,
        });
    }

    pub fn set_ram_cap(&mut self, cap: usize) {
        self.ram_cap = cap;
    }

    pub fn set_geometry(&mut self, geom: Inkling2StateGeometry) {
        self.geometry = Some(geom);
    }

    pub fn resolve_geometry(&self) -> Option<&Inkling2StateGeometry> {
        self.geometry
            .as_ref()
            .or_else(|| self.disk.as_ref().map(|d| &d.codec.geometry))
    }

    /// Number of entries currently holding a host-RAM anchor copy.
    pub fn ram_len(&self) -> usize {
        self.store
            .entries()
            .filter(|entry| entry.ram().is_some())
            .count()
    }

    /// Whether `id` is currently protected by an in-flight direct-to-SSD publication — either as
    /// the pending replacement itself (`p.id == id`) or as its protected/rollback predecessor
    /// checkpoint (`p.protect_prev_cp == Some(id) || p.retire_prev_cp == Some(id)`).
    pub fn is_protected_by_pending_direct_publish(&self, id: EntryId) -> bool {
        self.disk.as_ref().is_some_and(|disk| {
            disk.pending_direct_publishes.iter().any(|p| {
                p.id == id || p.protect_prev_cp == Some(id) || p.retire_prev_cp == Some(id)
            })
        })
    }

    /// Enforce [`Self::ram_cap`] by retiring checkpoints, dropping RAM on landed SSD copies,
    /// spilling unlanded ordinary entries to SSD, or removing LRU ordinary entries as a last
    /// resort. Never touches `protect`, entries whose block is `in_use`, an in-flight SSD state
    /// write (`disk.pending`), an actively spilling KV chain (`disk.chain`), or entries pinned by
    /// `pending_direct_publishes`.
    pub fn trim_ram_to_cap(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        protect: Option<EntryId>,
    ) {
        self.trim_ram_to_cap_inner(coordinator, protect, &[]);
    }

    fn trim_ram_to_cap_inner(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        protect: Option<EntryId>,
        skip_stage: &[EntryId],
    ) {
        let mut changed = false;
        while self.ram_len() > self.ram_cap {
            let pending_id = self.disk.as_ref().and_then(|d| d.pending_write_id());
            let chain_id = self
                .disk
                .as_ref()
                .and_then(|d| d.chain.as_ref().map(|c| c.id));

            // Priority 1: oldest Checkpoint with RAM copy -> retire completely.
            let cp_victim = self
                .store
                .entries()
                .filter(|entry| {
                    entry.checkpoint()
                        && entry.ram().is_some()
                        && Some(entry.id()) != protect
                        && !self.store.in_use(entry.mark())
                        && pending_id != Some(entry.id())
                        && chain_id != Some(entry.id())
                        && !self.is_protected_by_pending_direct_publish(entry.id())
                })
                .min_by_key(|entry| (entry.last_used(), entry.id()))
                .map(Entry::id);
            if let Some(id) = cp_victim {
                self.seq_checkpoints.retain(|_, v| *v != id);
                self.retire_entry(id);
                changed = true;
                continue;
            }

            // Priority 2: LRU Ordinary with RAM copy AND a fully SSD-restorable copy
            // (BOTH state blob landed AND complete Global KV chain on disk — never drop RAM
            // while `chain_owed` is true or while an upgraded RAM window is awaiting SSD write!).
            let landed_victim = self
                .store
                .entries()
                .filter(|entry| {
                    !entry.checkpoint()
                        && entry.ram().is_some()
                        && entry.disk().is_some_and(|c| c.landed && !c.chain_owed)
                        && !matches!(
                            self.pending_disk_upgrades.get(&entry.id()),
                            Some(
                                PendingDiskUpgrade::InPlace { .. }
                                    | PendingDiskUpgrade::Repair { .. }
                            )
                        )
                        && self
                            .in_flight_disk_upgrade
                            .as_ref()
                            .is_none_or(|u| u.id != entry.id())
                        && self
                            .disk
                            .as_ref()
                            .is_some_and(|d| d.entry_disk_restorable(entry))
                        && Some(entry.id()) != protect
                        && !self.store.in_use(entry.mark())
                        && pending_id != Some(entry.id())
                        && !self.is_protected_by_pending_direct_publish(entry.id())
                })
                .min_by_key(|entry| (entry.last_used(), entry.id()))
                .map(Entry::id);
            if let Some(id) = landed_victim {
                self.demote_ram_on_durable.remove(&id);
                self.store.drop_ram(id);
                changed = true;
                continue;
            }

            // Priority 2b: oldest RAM-only non-head Ordinary entry that is superseded by at least
            // one durably backed ordinary descendant (surviving RAM copy with hot Global KV chain,
            // or confirmed durable SSD copy) -> erase directly from RAM instead of spilling a dead
            // intermediate turn blob to SSD.
            let superseded_victim = self
                .store
                .entries()
                .filter(|entry| {
                    let id = entry.id();
                    let depth = entry.chain().len();
                    !entry.checkpoint()
                        && entry.ram().is_some()
                        && entry.disk().is_none()
                        && depth > 0
                        && Some(id) != protect
                        && !self.store.in_use(entry.mark())
                        && pending_id != Some(id)
                        && !self.is_protected_by_pending_direct_publish(id)
                        && !self.pending_disk_upgrades.contains_key(&id)
                        && self
                            .in_flight_disk_upgrade
                            .as_ref()
                            .is_none_or(|u| u.id != id)
                        && !self.is_prompt_head(id)
                        && self.store.superseded(id)
                        && self.store.entries().any(|other| {
                            !other.checkpoint()
                                && other.chain().len() > depth
                                && other.chain()[..depth] == entry.chain()[..]
                                && self.is_durably_backed_for_supersede(
                                    coordinator,
                                    other.id(),
                                    None,
                                )
                        })
                })
                .min_by_key(|entry| (entry.last_used(), entry.id()))
                .map(Entry::id);
            if let Some(id) = superseded_victim {
                if let Some(disk) = self.disk.as_mut()
                    && disk.chain.as_ref().is_some_and(|c| c.id == id)
                {
                    disk.chain = None;
                }
                self.seq_checkpoints.retain(|_, v| *v != id);
                self.clear_window_tracking(id);
                self.clear_upgrade_tracking(id);
                self.prompt_heads.remove(&id);
                self.store.remove(id);
                changed = true;
                continue;
            }

            // Priority 3: if disk is writable, not writing, and no restore is waiting on the
            // staging buffer, stage LRU Ordinary with no disk copy (or an eligible pending SSD
            // upgrade past its backoff window) while keeping RAM warm (`keep_ram = true`) until
            // both state blob and Global KV chain have landed on SSD. Do not pile up extra spills
            // once already-staged non-pinned entries (`!landed || chain_owed`) already cover the
            // excess over `ram_cap`, otherwise runaway staging marks every linear turn with
            // `disk = Some(chain_owed = true)` before prior KV chains land and bypasses Priority 2b.
            let (disk_writable, disk_writing, has_read_waiters) =
                self.disk.as_ref().map_or((false, false, false), |d| {
                    (d.writable(), d.writing(), d.has_read_waiters())
                });
            let inflight_ram_spills = self
                .store
                .entries()
                .filter(|entry| {
                    !entry.checkpoint()
                        && entry.ram().is_some()
                        && !self.store.in_use(entry.mark())
                        && entry.disk().is_some_and(|c| !c.landed || c.chain_owed)
                })
                .count();
            if disk_writable
                && !disk_writing
                && !has_read_waiters
                && self.ram_len().saturating_sub(inflight_ram_spills) > self.ram_cap
            {
                let now = Instant::now();
                let spill_victim = self
                    .store
                    .entries()
                    .filter(|entry| {
                        let id = entry.id();
                        let backed_off = skip_stage.contains(&id)
                            || self
                                .spill_backoff
                                .get(&id)
                                .is_some_and(|&retry_after| now < retry_after)
                            || self
                                .pending_disk_upgrades
                                .get(&id)
                                .is_some_and(|pending| now < pending.retry_after());
                        let needs_stage = match self.pending_disk_upgrades.get(&id) {
                            Some(PendingDiskUpgrade::InPlace { .. }) => true,
                            Some(PendingDiskUpgrade::LabelPromote { .. }) => false,
                            Some(PendingDiskUpgrade::Repair { .. }) | None => {
                                entry.disk().is_none()
                            }
                        };
                        !entry.checkpoint()
                            && entry.ram().is_some()
                            && !backed_off
                            && needs_stage
                            && Some(id) != protect
                            && !self.store.in_use(entry.mark())
                            && pending_id != Some(id)
                            && !self.is_protected_by_pending_direct_publish(id)
                    })
                    .min_by_key(|entry| (entry.last_used(), entry.id()))
                    .map(Entry::id);
                if let Some(id) = spill_victim
                    && self.stage_entry(coordinator, id, MakeRoom::Evict, true)
                {
                    changed = true;
                    continue;
                }
            }

            // Priority 4: still above cap — without a writable disk, enforce `ram_cap` strictly;
            // with a writable disk, allow a bounded in-flight slack (`ram_cap + 2`) while blob and
            // KV chain writes finish, and only erase LRU eligible Ordinary entries past that
            // ceiling so a stalled/failing SSD cannot grow RAM without bound.
            if disk_writable && self.ram_len() <= self.ram_cap.saturating_add(2) {
                break;
            }
            let erase_victim = self
                .store
                .entries()
                .filter(|entry| {
                    !entry.checkpoint()
                        && entry.ram().is_some()
                        && Some(entry.id()) != protect
                        && !self.store.in_use(entry.mark())
                        && pending_id != Some(entry.id())
                        && chain_id != Some(entry.id())
                        && !self.is_protected_by_pending_direct_publish(entry.id())
                })
                .min_by_key(|entry| {
                    (
                        self.is_prompt_head(entry.id()),
                        entry.disk().is_some_and(|c| c.landed && c.chain_owed),
                        entry.last_used(),
                        entry.id(),
                    )
                })
                .map(Entry::id);
            let Some(id) = erase_victim else {
                break;
            };
            // If `id` has a pending in-place disk upgrade or label promotion whose previous SSD
            // copy is still durable and restorable, fall back cleanly to that old SSD copy by
            // dropping only RAM.
            let pending_for_victim = self.pending_disk_upgrades.get(&id).copied();
            let keep_durable_old_ssd = matches!(
                pending_for_victim,
                Some(PendingDiskUpgrade::InPlace { .. } | PendingDiskUpgrade::LabelPromote { .. })
            ) && self.disk.as_ref().is_some_and(|d| {
                self.store.get(id).is_some_and(|e| {
                    e.disk().is_some_and(|c| c.landed && !c.chain_owed)
                        && d.entry_disk_restorable(e)
                })
            });
            if keep_durable_old_ssd {
                match self.pending_disk_upgrades.remove(&id) {
                    Some(PendingDiskUpgrade::InPlace { promote_label, .. }) => {
                        self.recent_failed_upgrades.remove(&id);
                        if self
                            .resolve_geometry()
                            .is_some_and(|g| g.draft_window_span_bytes > 0)
                        {
                            self.entries_missing_draft_window.insert(id);
                        }
                        if promote_label
                            && self
                                .disk
                                .as_ref()
                                .is_some_and(|d| d.tier.persistent && d.writable())
                            && self.store.get(id).is_some_and(|e| !e.checkpoint())
                        {
                            self.pending_disk_upgrades.insert(
                                id,
                                PendingDiskUpgrade::LabelPromote {
                                    retry_after: Instant::now(),
                                },
                            );
                        }
                    }
                    Some(PendingDiskUpgrade::LabelPromote { retry_after }) => {
                        self.pending_disk_upgrades
                            .insert(id, PendingDiskUpgrade::LabelPromote { retry_after });
                    }
                    Some(PendingDiskUpgrade::Repair { .. }) | None => {}
                }
                self.demote_ram_on_durable.remove(&id);
                self.store.drop_ram(id);
                changed = true;
                continue;
            }
            if let Some(disk) = self.disk.as_mut() {
                if disk.chain.as_ref().is_some_and(|c| c.id == id) {
                    disk.chain = None;
                }
                disk.engine.erase(&mut self.store, id);
            } else {
                self.store.remove(id);
            }
            self.seq_checkpoints.retain(|_, v| *v != id);
            self.clear_window_tracking(id);
            self.clear_upgrade_tracking(id);
            self.prompt_heads.remove(&id);
            changed = true;
        }
        if changed {
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
    }

    pub fn clear_ram_and_checkpoints(&mut self) {
        self.seq_checkpoints.clear();
        self.prompt_heads.clear();
        self.entries_missing_draft_window.clear();
        self.adopted_unverified_window.clear();
        self.pending_disk_upgrades.clear();
        self.in_flight_disk_upgrade = None;
        self.recent_failed_upgrades.clear();
        self.recent_failed_spills.clear();
        self.spill_backoff.clear();
        self.demote_ram_on_durable.clear();
        if let Some(disk) = self.disk.as_mut() {
            disk.preserve_entry_on_state_failure = None;
            disk.pending_direct_publishes.clear();
        }
        let ids: Vec<EntryId> = self.store.entries().map(Entry::id).collect();
        for id in ids {
            self.store.remove(id);
        }
        self.end_all_seq_uses();
        self.sync_host_budget();
    }

    /// Clear only RAM copies of entries that have a durable disk copy (and remove entries without one).
    #[cfg(feature = "test-hooks")]
    pub fn drop_all_ram_keeping_disk(&mut self) {
        let has_dw_span = self
            .resolve_geometry()
            .is_some_and(|g| g.draft_window_span_bytes > 0);
        let ids: Vec<(EntryId, bool)> = self
            .store
            .entries()
            .map(|e| (e.id(), e.disk().is_some_and(|d| d.landed && !d.chain_owed)))
            .collect();
        for (id, has_durable_disk) in ids {
            if has_durable_disk {
                match self.pending_disk_upgrades.remove(&id) {
                    Some(PendingDiskUpgrade::InPlace { promote_label, .. }) => {
                        if has_dw_span {
                            self.entries_missing_draft_window.insert(id);
                        }
                        if promote_label
                            && self
                                .disk
                                .as_ref()
                                .is_some_and(|d| d.tier.persistent && d.writable())
                            && self.store.get(id).is_some_and(|e| !e.checkpoint())
                        {
                            self.pending_disk_upgrades.insert(
                                id,
                                PendingDiskUpgrade::LabelPromote {
                                    retry_after: Instant::now(),
                                },
                            );
                        }
                    }
                    Some(PendingDiskUpgrade::LabelPromote { retry_after }) => {
                        self.pending_disk_upgrades
                            .insert(id, PendingDiskUpgrade::LabelPromote { retry_after });
                    }
                    Some(PendingDiskUpgrade::Repair { .. }) | None => {}
                }
                self.store.drop_ram(id);
            } else {
                self.seq_checkpoints.retain(|_, v| *v != id);
                self.clear_window_tracking(id);
                self.clear_upgrade_tracking(id);
                self.prompt_heads.remove(&id);
                self.store.remove(id);
            }
        }
        self.in_flight_disk_upgrade = None;
        self.recent_failed_upgrades.clear();
        self.recent_failed_spills.clear();
        self.spill_backoff.clear();
        self.demote_ram_on_durable.clear();
        if let Some(disk) = self.disk.as_mut() {
            disk.preserve_entry_on_state_failure = None;
            disk.pending_direct_publishes.clear();
        }
        self.sync_host_budget();
    }

    pub fn total_ram_bytes(&self) -> u64 {
        self.store.bytes().state_bytes
    }

    pub fn generation(&self) -> u64 {
        self.store.generation()
    }

    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn disk_counters(&self) -> Inkling2DiskCounters {
        let mut c = self
            .disk
            .as_ref()
            .map_or_else(Inkling2DiskCounters::default, |d| d.counters);
        c.ram_hits = self.ram_hits;
        c.checkpoints_published = self.checkpoints_published;
        c.ordinary_published = self.ordinary_published;
        c.publication_refusals = self.publication_refusals;
        c
    }

    /// What a load's warm-up compares of the store: its entries (checkpoints,
    /// in use, with a disk copy) and bytes, the entries it tracks for heads,
    /// upgrades and demotion, and what it published and hit.
    pub fn warmup_reads(&self) -> Vec<u64> {
        let (mut entries, mut checkpoints, mut in_use, mut on_disk) = (0u64, 0u64, 0u64, 0u64);
        for entry in self.store.entries() {
            entries += 1;
            checkpoints += u64::from(entry.checkpoint());
            in_use += u64::from(self.store.in_use(entry.mark()));
            on_disk += u64::from(entry.disk().is_some());
        }
        vec![
            entries,
            self.total_ram_bytes(),
            checkpoints,
            in_use,
            on_disk,
            self.prompt_heads.len() as u64,
            self.pending_disk_upgrades.len() as u64,
            u64::from(self.in_flight_disk_upgrade.is_some()),
            self.demote_ram_on_durable.len() as u64,
            self.ram_hits,
            self.checkpoints_published,
            self.ordinary_published,
        ]
    }

    /// Entries the store keeps per sequence: rolling checkpoints and pins.
    pub fn per_sequence_entries(&self) -> usize {
        self.seq_checkpoints.len() + self.seq_used_blocks.len()
    }

    /// What a load's warm-up compares of the SSD tier: whether it is open,
    /// its limits, what it took back, wrote and restored, its write-behind
    /// and its writer; empty without a tier.
    pub fn tier_warmup_reads(&self) -> Vec<u64> {
        let Some(disk) = self.disk.as_ref() else {
            return Vec::new();
        };
        let behind = disk.write_behind.snapshot();
        let writer = disk.tier.manager.stats();
        let counters = disk.counters;
        vec![
            u64::from(disk.tier.is_open()),
            u64::from(disk.tier.persistent),
            disk.tier.limit,
            disk.tier.held,
            disk.tier.manager.total_bytes(),
            writer.enqueued,
            writer.bytes_written,
            counters.adopted,
            counters.offloads,
            counters.offload_failures,
            counters.ssd_hits,
            counters.async_ssd_restores,
            u64::from(behind.waiting),
            behind.durable,
            behind.unneeded,
            behind.refused,
            u64::from(disk.writing()),
        ]
    }

    /// Compute the active state marks (Global KV block hashes that must stay resident).
    pub fn sync_marks(&self, coordinator: &Inkling2KVCacheCoordinator) {
        coordinator.set_full_state_marks(self.store.marks());
    }

    /// Check whether `id` can currently restore (matching `qwen3_5::disk::restorable`):
    /// - RAM copy with a hot Group 0 Global KV chain, OR
    /// - Disk copy whose state blob is either already on SSD (`landed && contains_in`) or
    ///   currently in flight (`!landed && pending_write_id == id`, awaited by `load_anchor`),
    ///   and whose Group 0 Global KV chain comes back whole (leading `resident` blocks hot in
    ///   RAM and every remaining block `chain[resident..]` present on SSD).
    pub fn is_restorable(&self, coordinator: &Inkling2KVCacheCoordinator, id: EntryId) -> bool {
        let Some(entry) = self.store.get(id) else {
            return false;
        };
        if entry.chain().is_empty() {
            return false;
        }
        let full_adapter = coordinator.full_adapter();
        let resident = entry
            .chain()
            .iter()
            .take_while(|&&hash| full_adapter.prefix_cached(hash))
            .count();
        let chain_hot = resident == entry.chain().len();
        if entry.ram().is_some() && chain_hot {
            return true;
        }
        let Some(disk) = self.disk.as_ref() else {
            return false;
        };
        let Some(copy) = entry.disk() else {
            return false;
        };
        let blob_available = if copy.landed {
            disk.tier
                .manager
                .contains_in(&copy.key, ColdGroup::DFlash2State)
        } else {
            disk.engine.pending.as_ref().is_some_and(|p| p.id == id)
        };
        if !blob_available {
            return false;
        }
        if chain_hot {
            return true;
        }
        let kv_keys = disk.engine.kv_chain_keys(entry);
        kv_keys.get(resident..).is_some_and(|keys| {
            keys.iter()
                .all(|key| disk.tier.manager.contains_in(key, ColdGroup::Kv))
        })
    }

    /// Deepest restorable text-lineage state strictly shorter than `tokens.len()`.
    pub fn lookup_deepest_restorable(
        &self,
        coordinator: &Inkling2KVCacheCoordinator,
        tokens: &[u32],
        cache_salt: u64,
    ) -> Option<StoreHit> {
        self.lookup_deepest_restorable_with_extra_keys(coordinator, tokens, &[], cache_salt)
    }

    /// Deepest restorable state strictly shorter than `tokens.len()`, keyed by per-block
    /// `extra_keys` (empty slice = text-only lineage).
    pub fn lookup_deepest_restorable_with_extra_keys(
        &self,
        coordinator: &Inkling2KVCacheCoordinator,
        tokens: &[u32],
        extra_keys: &[Vec<u64>],
        cache_salt: u64,
    ) -> Option<StoreHit> {
        if tokens.len() <= 1 {
            return None;
        }
        self.store
            .deepest_accepted_within(
                Lineage {
                    tokens,
                    extra_keys,
                    salt: cache_salt,
                },
                tokens.len().saturating_sub(1),
                |id| self.is_restorable(coordinator, id),
            )
            .filter(|hit| hit.depth > 0)
    }

    /// Whether `id`'s Global KV chain is already hot in Group 0's prefix cache.
    pub fn chain_is_hot(&self, coordinator: &Inkling2KVCacheCoordinator, id: EntryId) -> bool {
        let Some(entry) = self.store.get(id) else {
            return false;
        };
        let full = coordinator.full_adapter();
        !entry.chain().is_empty() && entry.chain().iter().all(|&h| full.prefix_cached(h))
    }

    /// Whether `id` has a durable backing that will survive RAM reclaim/trimming:
    /// - a RAM copy NOT in `planned_ram_drops` with a hot Global KV chain, OR
    /// - a confirmed durable SSD copy (`copy.landed && !copy.chain_owed` with both its state blob
    ///   and its complete Global KV chain on SSD).
    ///
    /// Unlike [`Self::is_restorable`], an in-flight disk-only entry (`!landed || chain_owed`)
    /// returns `false`, so RAM reclaim/trimming never erases an older RAM-only prefix while a
    /// deeper SSD successor can still fail.
    fn is_durably_backed_for_supersede(
        &self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
        planned_ram_drops: Option<&HashSet<EntryId>>,
    ) -> bool {
        let Some(entry) = self.store.get(id) else {
            return false;
        };
        if entry.chain().is_empty() {
            return false;
        }
        if entry.ram().is_some()
            && !planned_ram_drops.is_some_and(|drops| drops.contains(&id))
            && self.chain_is_hot(coordinator, id)
        {
            return true;
        }
        entry.disk().is_some_and(|c| c.landed && !c.chain_owed)
            && self
                .disk
                .as_ref()
                .is_some_and(|d| d.entry_disk_restorable(entry))
    }

    /// Flush any asynchronously observed direct-to-SSD publication failures into
    /// [`Governor::publication_refused`]. Atomic `swap(0, AcqRel)` guarantees each failed save is
    /// reported to the governor exactly once, even across repeated or concurrent status polls.
    pub fn flush_direct_failures_to_governor(&self, gov: &Governor, model_id: u64) {
        let count = self
            .unreported_direct_failures
            .swap(0, std::sync::atomic::Ordering::AcqRel);
        for _ in 0..count {
            gov.publication_refused(model_id);
        }
    }

    /// Capture `(40 SWA trailing blocks + 48 ShortConv states + optional DFlash2 DraftContextWindow)`
    /// at block-aligned `boundary` and publish into `HybridStateStore` as `class`
    /// (`Ordinary` or `Checkpoint`) with default [`CaptureOptions`].
    #[cfg(feature = "test-hooks")]
    #[allow(clippy::too_many_arguments)]
    pub fn capture_boundary(
        &mut self,
        coordinator: &mut Inkling2KVCacheCoordinator,
        conv_state: &Inkling2ShortConvState,
        seq_id: SeqId,
        tokens: &[u32],
        boundary: u32,
        cache_salt: u64,
        class: StateClass,
        draft_window: Option<&PackedDraftWindow>,
    ) -> Result<Option<EntryId>> {
        self.capture_boundary_inner(
            coordinator,
            conv_state,
            seq_id,
            tokens,
            boundary,
            &[],
            cache_salt,
            class,
            draft_window.map(DraftWindowInput::Packed),
            None,
            CaptureOptions::default(),
        )
    }

    /// Capture `(40 SWA trailing blocks + 48 ShortConv states + optional DFlash2 BoundaryDraftWindow)`
    /// at block-aligned `boundary` and publish into `HybridStateStore` as `class`
    /// (`Ordinary` or `Checkpoint`) with default [`CaptureOptions`].
    #[cfg(feature = "test-hooks")]
    #[allow(clippy::too_many_arguments)]
    pub fn capture_boundary_with_window(
        &mut self,
        coordinator: &mut Inkling2KVCacheCoordinator,
        conv_state: &Inkling2ShortConvState,
        seq_id: SeqId,
        tokens: &[u32],
        boundary: u32,
        cache_salt: u64,
        class: StateClass,
        draft_window: Option<&BoundaryDraftWindow>,
        governor: Option<(&Governor, u64)>,
    ) -> Result<Option<EntryId>> {
        self.capture_boundary_with_window_and_options(
            coordinator,
            conv_state,
            seq_id,
            tokens,
            boundary,
            cache_salt,
            class,
            draft_window,
            governor,
            CaptureOptions::default(),
        )
    }

    /// Capture `(40 SWA trailing blocks + 48 ShortConv states)` at block-aligned `boundary`
    /// and publish into `HybridStateStore` as `class` (`Ordinary` or `Checkpoint`) with explicit
    /// checkpoint retention, write-behind, and persistent-head options (no draft window).
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub fn capture_boundary_with_options(
        &mut self,
        coordinator: &mut Inkling2KVCacheCoordinator,
        conv_state: &Inkling2ShortConvState,
        seq_id: SeqId,
        tokens: &[u32],
        boundary: u32,
        cache_salt: u64,
        class: StateClass,
        opts: CaptureOptions,
    ) -> Result<Option<EntryId>> {
        self.capture_boundary_with_window_and_options(
            coordinator,
            conv_state,
            seq_id,
            tokens,
            boundary,
            cache_salt,
            class,
            None,
            None,
            opts,
        )
    }

    /// Capture `(40 SWA trailing blocks + 48 ShortConv states + optional DFlash2 BoundaryDraftWindow)`
    /// at block-aligned `boundary` and publish into `HybridStateStore` as `class`
    /// (`Ordinary` or `Checkpoint`), deferring GPU-to-host [`PackedDraftWindow::from_window`]
    /// serialization until publication actually occurs, checking Governor admission before
    /// allocating host RAM for new or upgraded anchors, and honoring explicit [`CaptureOptions`].
    #[allow(clippy::too_many_arguments)]
    pub fn capture_boundary_with_window_and_options(
        &mut self,
        coordinator: &mut Inkling2KVCacheCoordinator,
        conv_state: &Inkling2ShortConvState,
        seq_id: SeqId,
        tokens: &[u32],
        boundary: u32,
        cache_salt: u64,
        class: StateClass,
        draft_window: Option<&BoundaryDraftWindow>,
        governor: Option<(&Governor, u64)>,
        opts: CaptureOptions,
    ) -> Result<Option<EntryId>> {
        self.capture_boundary_with_window_and_options_and_extra_keys(
            coordinator,
            conv_state,
            seq_id,
            tokens,
            boundary,
            &[],
            cache_salt,
            class,
            draft_window,
            governor,
            opts,
        )
    }

    /// Per-block `extra_keys`-aware variant of
    /// [`Self::capture_boundary_with_window_and_options`], isolating multimodal image-bearing
    /// anchors by their per-block image digests alongside `(tokens, cache_salt)`.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_boundary_with_window_and_options_and_extra_keys(
        &mut self,
        coordinator: &mut Inkling2KVCacheCoordinator,
        conv_state: &Inkling2ShortConvState,
        seq_id: SeqId,
        tokens: &[u32],
        boundary: u32,
        extra_keys: &[Vec<u64>],
        cache_salt: u64,
        class: StateClass,
        draft_window: Option<&BoundaryDraftWindow>,
        governor: Option<(&Governor, u64)>,
        opts: CaptureOptions,
    ) -> Result<Option<EntryId>> {
        self.capture_boundary_inner(
            coordinator,
            conv_state,
            seq_id,
            tokens,
            boundary,
            extra_keys,
            cache_salt,
            class,
            draft_window.map(DraftWindowInput::Boundary),
            governor,
            opts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn reuse_existing_entry(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        seq_id: SeqId,
        old_id: EntryId,
        boundary: u32,
        effective_class: StateClass,
        opts: CaptureOptions,
        chain_re_registered: bool,
        count_publication: bool,
    ) -> EntryId {
        let (was_checkpoint, has_ram, has_disk) =
            self.store
                .get(old_id)
                .map_or((false, false, false), |existing| {
                    (
                        existing.checkpoint(),
                        existing.ram().is_some(),
                        existing.disk().is_some(),
                    )
                });
        let needs_write_behind = has_ram && !has_disk;
        let effective_is_head = opts.is_head || self.is_prompt_head(old_id);
        self.store
            .reuse(old_id, effective_class == StateClass::Checkpoint);
        if chain_re_registered {
            self.store.mark_changed();
        }
        self.demote_ram_on_durable.remove(&old_id);
        match effective_class {
            StateClass::Checkpoint => {
                if count_publication {
                    self.checkpoints_published += 1;
                }
                self.seq_checkpoints.insert(seq_id, old_id);
            }
            StateClass::Ordinary => {
                if count_publication {
                    self.ordinary_published += 1;
                }
                self.seq_checkpoints.retain(|_, v| *v != old_id);
                if effective_is_head {
                    self.mark_prompt_head(old_id);
                }
                if was_checkpoint && has_disk {
                    self.enqueue_label_promote(old_id);
                }
                if opts.enqueue_write_behind
                    && needs_write_behind
                    && !self.pending_disk_upgrades.contains_key(&old_id)
                {
                    let wb_head = write_behind_head_for_ordinary(
                        effective_is_head,
                        self.store.get(old_id).map_or(&[][..], Entry::extra_keys),
                        boundary,
                    );
                    if let Some(disk) = self.disk.as_mut() {
                        let writable = disk.writable();
                        let persistent = disk.tier.persistent;
                        disk.write_behind.record_published(
                            &self.store,
                            writable,
                            persistent,
                            old_id,
                            boundary,
                            opts.now,
                            wb_head,
                        );
                    }
                }
            }
        }
        self.sync_marks(coordinator);
        self.sync_host_budget();
        self.trim_ram_to_cap(coordinator, Some(old_id));
        old_id
    }

    /// Tier 1b (`Failure::EngineBudget`) strictly lossless RAM recovery for
    /// `capture_boundary_inner`: frees RAM already owned by `self.store` ONLY when doing so can
    /// actually cover the governor's deficit AND NEVER loses a usable prefix even if the
    /// subsequent `try_reserve` or readback fails (never destructively pre-retires unbacked
    /// checkpoints / `prev_cp`, and never erases RAM-only ancestors — even when a deeper
    /// descendant exists, because shorter prompts or divergent branches still need the shallower
    /// anchor; when budget remains tight after lossless RAM drops, `capture_boundary_inner` falls
    /// through to Tier 2 direct-to-SSD or Tier 3 refusal while preserving all RAM-only entries
    /// intact).
    ///
    /// Only drops RAM (`drop_ram`) on durably-landed SSD entries (`Checkpoint` first, then
    /// `Ordinary`, oldest first within each group) whose exact same state blob AND complete Global
    /// KV chain are confirmed restorable on SSD (never touching `existing_id`, `in_use`,
    /// `pending_write_id`, pending `InPlace`/`Repair` upgrades, or entries protected by
    /// `pending_direct_publishes`).
    fn reclaim_store_ram_for_capture(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        gov: &Governor,
        claim_id: ClaimId,
        existing_id: Option<EntryId>,
        peak_bytes: u64,
    ) -> (bool, Vec<ColdKeyHold>) {
        let snap = gov.snapshot();
        let held = gov.ledger(|ledger| ledger.held_bytes(claim_id));
        let deficit = if snap.charged > snap.limit {
            snap.charged
                .saturating_sub(snap.limit)
                .saturating_add(held)
                .saturating_add(peak_bytes)
        } else {
            let avail = snap.headroom.saturating_sub(held);
            peak_bytes.saturating_sub(avail)
        };
        if deficit == 0 {
            return (true, Vec::new());
        }

        let pending_id = self.disk.as_ref().and_then(|d| d.pending_write_id());

        // Strictly lossless RAM drops on durably-landed SSD entries (durable Checkpoints before
        // durable Ordinary entries, oldest first within each group): every dropped entry remains
        // 100% restorable at its exact same depth from SSD.
        let mut candidates: Vec<(bool, u64, EntryId, u64)> = self
            .store
            .entries()
            .filter_map(|entry| {
                let id = entry.id();
                let ram = entry.ram()?;
                if Some(id) == existing_id
                    || self.store.in_use(entry.mark())
                    || pending_id == Some(id)
                    || self.is_protected_by_pending_direct_publish(id)
                    || !entry.disk().is_some_and(|c| c.landed && !c.chain_owed)
                    || matches!(
                        self.pending_disk_upgrades.get(&id),
                        Some(
                            PendingDiskUpgrade::InPlace { .. } | PendingDiskUpgrade::Repair { .. }
                        )
                    )
                    || self
                        .in_flight_disk_upgrade
                        .as_ref()
                        .is_some_and(|u| u.id == id)
                    || !self
                        .disk
                        .as_ref()
                        .is_some_and(|d| d.entry_disk_restorable(entry))
                {
                    return None;
                }
                let bytes = ram.exclusive_ram_bytes();
                (bytes > 0).then_some((!entry.checkpoint(), entry.last_used(), id, bytes))
            })
            .collect();
        candidates.sort_by_key(|&(not_cp, stamp, id, _)| (not_cp, stamp, id));

        let total_reclaimable: u64 = candidates
            .iter()
            .fold(0u64, |acc, &(_, _, _, bytes)| acc.saturating_add(bytes));
        if total_reclaimable < deficit {
            return (false, Vec::new());
        }

        // Pin each candidate's SSD blob + complete Global KV chain via pure in-memory
        // `ColdKeyHold` BEFORE dropping any RAM, re-checking `entry_disk_restorable` under the
        // hold so a concurrent background SSD eviction cannot race between check and `drop_ram`,
        // and only drop RAM once the pinned set covers `deficit`. Keep the holds alive across the
        // caller's retry `try_reserve` with zero blocking disk I/O.
        let mut selected: Vec<EntryId> = Vec::new();
        let mut holds: Vec<ColdKeyHold> = Vec::new();
        let mut pinned_bytes = 0u64;
        for (_, _, id, bytes) in candidates {
            let Some(hold) = self
                .disk
                .as_ref()
                .and_then(|d| hold_and_verify_disk_entry_durable(&self.store, d, id))
            else {
                continue;
            };
            holds.push(hold);
            selected.push(id);
            pinned_bytes = pinned_bytes.saturating_add(bytes);
            if pinned_bytes >= deficit {
                break;
            }
        }
        if pinned_bytes < deficit {
            drop(holds);
            return (false, Vec::new());
        }

        for id in selected {
            self.demote_ram_on_durable.remove(&id);
            self.store.drop_ram(id);
        }
        self.sync_marks(coordinator);
        self.sync_host_budget();
        (true, holds)
    }

    /// Resolve predecessor protection (`protect_prev_cp`, `retire_prev_cp`, `prev_hold`, and
    /// whether a landed disk-only `seq_prev_cp` already lost an SSD key before `prev_hold`
    /// arrived) for a pending direct-to-SSD publication (`target_id`) on `seq_id`, pinning
    /// `protect_prev_cp`'s SSD blob and complete Global KV chain against competing
    /// `MakeRoom::Evict` writes while `target_id` is in flight.
    fn resolve_pending_prev_protection(
        &self,
        seq_id: SeqId,
        target_id: EntryId,
        lineage: Lineage<'_>,
        boundary: u32,
        keep_prev_checkpoint: bool,
    ) -> ResolvedPendingPrev {
        let seq_prev_cp = self
            .seq_checkpoints
            .get(&seq_id)
            .copied()
            .filter(|&p| p != target_id);
        let retire_prev_cp = seq_prev_cp.filter(|_| !keep_prev_checkpoint);
        if let Some(prev_id) = seq_prev_cp {
            let Some(prev_entry) = self.store.get(prev_id) else {
                return ResolvedPendingPrev {
                    protect_prev_cp: Some(prev_id),
                    retire_prev_cp,
                    prev_hold: None,
                    seq_prev_disk_lost: false,
                };
            };
            let is_landed_disk_only = prev_entry.ram().is_none()
                && prev_entry.disk().is_some_and(|c| c.landed && !c.chain_owed);
            if is_landed_disk_only {
                // Acquire `ColdKeyHold` FIRST, then verify `entry_disk_restorable` under the
                // hold so a concurrent eviction is mutually ordered with `hold_keys`.
                let prev_hold = self
                    .disk
                    .as_ref()
                    .and_then(|d| hold_and_verify_disk_entry_durable(&self.store, d, prev_id));
                if prev_hold.is_some() {
                    return ResolvedPendingPrev {
                        protect_prev_cp: Some(prev_id),
                        retire_prev_cp,
                        prev_hold,
                        seq_prev_disk_lost: false,
                    };
                }
                return ResolvedPendingPrev {
                    protect_prev_cp: None,
                    retire_prev_cp,
                    prev_hold: None,
                    seq_prev_disk_lost: true,
                };
            }
            let prev_hold = self
                .disk
                .as_ref()
                .and_then(|d| hold_disk_entry_keys(&self.store, d, prev_id));
            return ResolvedPendingPrev {
                protect_prev_cp: Some(prev_id),
                retire_prev_cp,
                prev_hold,
                seq_prev_disk_lost: false,
            };
        }

        // `seq_prev_cp` is `None`: fall back to the deepest SSD-backed ancestor along `lineage`
        // strictly shallower than `boundary`, verifying landed disk-only ancestors under their
        // `ColdKeyHold` so we never hold a dead ancestor key.
        let mut protect_prev_cp = None;
        let mut prev_hold = None;
        if let Some(disk) = self.disk.as_ref() {
            let mut limit = boundary.saturating_sub(1) as usize;
            while limit > 0 {
                let Some(hit) = self.store.deepest_accepted_within(lineage, limit, |eid| {
                    eid != target_id
                        && self.store.get(eid).is_some_and(|e| {
                            e.disk().is_some_and(|c| {
                                !c.landed || c.chain_owed || disk.entry_disk_restorable(e)
                            })
                        })
                }) else {
                    break;
                };
                let Some(entry) = self.store.get(hit.id) else {
                    if hit.depth == 0 {
                        break;
                    }
                    limit = hit.depth.saturating_sub(1);
                    continue;
                };
                let is_landed_disk_only = entry.ram().is_none()
                    && entry.disk().is_some_and(|c| c.landed && !c.chain_owed);
                if is_landed_disk_only {
                    if let Some(hold) =
                        hold_and_verify_disk_entry_durable(&self.store, disk, hit.id)
                    {
                        protect_prev_cp = Some(hit.id);
                        prev_hold = Some(hold);
                        break;
                    }
                    if hit.depth == 0 {
                        break;
                    }
                    limit = hit.depth.saturating_sub(1);
                    continue;
                }
                let hold = if entry.disk().is_some_and(|c| c.landed && !c.chain_owed) {
                    hold_and_verify_disk_entry_durable(&self.store, disk, hit.id)
                } else {
                    hold_disk_entry_keys(&self.store, disk, hit.id)
                };
                protect_prev_cp = Some(hit.id);
                prev_hold = hold;
                break;
            }
        }
        ResolvedPendingPrev {
            protect_prev_cp,
            retire_prev_cp: None,
            prev_hold,
            seq_prev_disk_lost: false,
        }
    }

    /// Tier 2 zero-alloc direct-to-SSD write-through when RAM reservation is refused
    /// (`Failure::HostPressure` under non-Critical pressure, or `Failure::EngineBudget` after
    /// Tier 1): encodes SWA + ShortConv + optional DraftWindow directly into the preallocated
    /// `StateDiskEngine::staging` buffer with zero multi-MiB host RAM allocation and enqueues
    /// the write onto `ColdCacheManager`.
    #[allow(clippy::too_many_arguments)]
    fn capture_boundary_to_disk(
        &mut self,
        coordinator: &mut Inkling2KVCacheCoordinator,
        conv_state: &Inkling2ShortConvState,
        geom: &Inkling2StateGeometry,
        seq_id: SeqId,
        lineage: Lineage<'_>,
        boundary: u32,
        boundary_extra_keys: &[Vec<u64>],
        cache_salt: u64,
        class: StateClass,
        draft_window: Option<DraftWindowInput<'_>>,
        opts: CaptureOptions,
    ) -> Result<Option<EntryId>> {
        if self.disk.is_none() {
            return Ok(None);
        }
        // Drain any already-landed completion before deciding whether staging is free.
        let _ = self.poll_offload(coordinator);

        // Only uncontended turn-end `StateClass::Ordinary` captures (`allow_staging_wait == true`)
        // may wait briefly (<= 250ms) for an in-flight write to return `staging` so a short
        // uncontended turn's `finalize_paged_turn` does not lose the race to its own
        // prompt-junction write. Scheduled prefill captures, checkpoints, and contended turns
        // (`allow_staging_wait == false`) return immediately without stalling the model thread.
        if opts.allow_staging_wait && class == StateClass::Ordinary {
            let wait_deadline = Instant::now() + staging_wait_limit();
            loop {
                let should_wait = self.disk.as_ref().is_some_and(|d| {
                    d.writable() && !d.has_read_waiters() && d.writing() && !d.staging_free()
                });
                if !should_wait
                    || Instant::now() >= wait_deadline
                    || crate::engine::governor::governor::cancelled()
                {
                    break;
                }
                let awaited = self
                    .disk
                    .as_ref()
                    .is_some_and(|d| d.await_landing(wait_deadline));
                let _ = self.poll_offload(coordinator);
                if !awaited {
                    break;
                }
            }
        }

        // Re-locate `lineage` after any offload poll: if an entry already exists at this exact
        // boundary (e.g. a still-in-flight or `chain_owed` prompt-junction direct-to-SSD publish,
        // or an existing entry that only skipped early reuse for an optional draft-window upgrade),
        // reuse it safely only when verified durable or properly tracked as a follower.
        let (mark, existing_id) = self.store.locate(lineage);
        if let Some(old_id) = existing_id {
            let Some(existing) = self.store.get(old_id) else {
                return Ok(None);
            };
            if existing.chain().is_empty() {
                return Ok(None);
            }
            let was_checkpoint = existing.checkpoint();
            let effective_class = if was_checkpoint {
                class
            } else {
                StateClass::Ordinary
            };
            let has_ram = existing.ram().is_some();
            let disk_copy = existing.disk().copied();

            if has_ram {
                // RAM-backed entry: genuinely durable; safe to re-register hot chain if needed,
                // retire `prev_cp`, and reuse in place.
                let chain_re_registered = !self.chain_is_hot(coordinator, old_id);
                if chain_re_registered {
                    coordinator
                        .eval_pending_pool_writes_all()
                        .map_err(Error::from_reason)?;
                    coordinator
                        .register_full_committed_blocks_with_extra_keys(
                            seq_id,
                            boundary,
                            boundary_extra_keys,
                            cache_salt,
                        )
                        .map_err(Error::from_reason)?;
                }
                if let Some(prev_cp) = self.seq_checkpoints.remove(&seq_id)
                    && !opts.keep_prev_checkpoint
                    && prev_cp != old_id
                {
                    self.retire_entry(prev_cp);
                }
                return Ok(Some(self.reuse_existing_entry(
                    coordinator,
                    seq_id,
                    old_id,
                    boundary,
                    effective_class,
                    opts,
                    chain_re_registered,
                    true,
                )));
            }

            let Some(copy) = disk_copy else {
                return Ok(None);
            };

            if copy.landed && !copy.chain_owed {
                // Claimed-landed disk-only entry: pin `old_id`'s SSD state blob + complete Global
                // KV chain FIRST and re-verify `entry_disk_restorable` under that hold BEFORE
                // retiring `prev_cp` or switching `seq_checkpoints`. A later KV eviction on
                // `ColdCacheManager` does not flip `copy.chain_owed`, so `is_restorable` can still
                // be `true` via hot RAM KV while SSD backing is incomplete. Keeping `old_hold`
                // alive across `retire_entry(prev_cp)` and `reuse_existing_entry` also prevents a
                // concurrent writer from evicting `old_id` while `prev_cp` is retired.
                // If verification fails, invalidate the dead disk-only `old_id` (without touching
                // `prev_cp`) so subsequent retries at this boundary can write afresh instead of
                // hitting the stale entry forever.
                let Some(old_hold) = self
                    .disk
                    .as_ref()
                    .and_then(|d| hold_and_verify_disk_entry_durable(&self.store, d, old_id))
                else {
                    self.invalidate_stale_disk_only_entry(old_id);
                    return Ok(None);
                };
                let chain_re_registered = !self.chain_is_hot(coordinator, old_id);
                if chain_re_registered {
                    coordinator
                        .eval_pending_pool_writes_all()
                        .map_err(Error::from_reason)?;
                    coordinator
                        .register_full_committed_blocks_with_extra_keys(
                            seq_id,
                            boundary,
                            boundary_extra_keys,
                            cache_salt,
                        )
                        .map_err(Error::from_reason)?;
                }
                if let Some(prev_cp) = self.seq_checkpoints.remove(&seq_id)
                    && !opts.keep_prev_checkpoint
                    && prev_cp != old_id
                {
                    self.retire_entry(prev_cp);
                }
                let reused = self.reuse_existing_entry(
                    coordinator,
                    seq_id,
                    old_id,
                    boundary,
                    effective_class,
                    opts,
                    chain_re_registered,
                    true,
                );
                drop(old_hold);
                return Ok(Some(reused));
            }

            // In-flight disk-only entry (`!landed || chain_owed`): follower path.
            if !self.is_restorable(coordinator, old_id) {
                return Ok(None);
            }
            let already_tracked = self.disk.as_ref().is_some_and(|d| {
                d.pending_direct_publishes
                    .iter()
                    .any(|p| p.id == old_id && p.seq_id == seq_id)
            });
            let follower_pending = if already_tracked {
                None
            } else {
                let resolved = self.resolve_pending_prev_protection(
                    seq_id,
                    old_id,
                    lineage,
                    boundary,
                    opts.keep_prev_checkpoint,
                );
                if resolved.seq_prev_disk_lost {
                    drop(resolved.prev_hold);
                    return Ok(None);
                }
                Some(PendingDirectPublish {
                    id: old_id,
                    seq_id,
                    protect_prev_cp: resolved.protect_prev_cp,
                    retire_prev_cp: resolved.retire_prev_cp,
                    is_checkpoint: effective_class == StateClass::Checkpoint,
                    count_publication: false,
                    _prev_hold: resolved.prev_hold,
                })
            };

            let chain_re_registered = !self.chain_is_hot(coordinator, old_id);
            if chain_re_registered {
                coordinator
                    .eval_pending_pool_writes_all()
                    .map_err(Error::from_reason)?;
                coordinator
                    .register_full_committed_blocks_with_extra_keys(
                        seq_id,
                        boundary,
                        boundary_extra_keys,
                        cache_salt,
                    )
                    .map_err(Error::from_reason)?;
            }
            // Register follower `PendingDirectPublish` (`count_publication: false`) BEFORE
            // `reuse_existing_entry` updates `seq_checkpoints` or trims RAM so this lane's
            // `prev_cp` stays protected against reclaim/trim/tight-quota eviction and restores
            // cleanly if `old_id` fails.
            if let Some(pending) = follower_pending
                && let Some(disk) = self.disk.as_mut()
            {
                disk.pending_direct_publishes.push(pending);
            }
            if effective_class == StateClass::Ordinary {
                if opts.keep_prev_checkpoint {
                    self.seq_checkpoints.remove(&seq_id);
                }
                if was_checkpoint {
                    // Promoting an in-flight `Checkpoint` to `Ordinary` detaches
                    // `old_id` from other lanes' `seq_checkpoints`; roll those lanes'
                    // pointers back to their pending `retire_prev_cp` until `old_id`
                    // commits (Case B) or fails (Case A).
                    let rollback_pairs: Vec<(SeqId, Option<EntryId>)> =
                        self.disk.as_mut().map_or_else(Vec::new, |disk| {
                            disk.pending_direct_publishes
                                .iter_mut()
                                .filter(|p| p.id == old_id)
                                .map(|p| {
                                    p.is_checkpoint = false;
                                    (p.seq_id, p.retire_prev_cp)
                                })
                                .collect()
                        });
                    for (p_seq, prev_cp) in rollback_pairs {
                        if self.seq_checkpoints.get(&p_seq) == Some(&old_id) {
                            if let Some(prev) = prev_cp
                                && self.store.get(prev).is_some_and(Entry::checkpoint)
                            {
                                self.seq_checkpoints.insert(p_seq, prev);
                            } else {
                                self.seq_checkpoints.remove(&p_seq);
                            }
                        }
                    }
                }
            }
            return Ok(Some(self.reuse_existing_entry(
                coordinator,
                seq_id,
                old_id,
                boundary,
                effective_class,
                opts,
                chain_re_registered,
                false,
            )));
        }

        let bs = coordinator.block_size().max(1);
        let blocks = (boundary / bs) as usize;
        let total_len = usize::try_from(geom.payload_bytes())
            .map_err(|_| Error::from_reason("Inkling2 state payload overflows usize"))?;
        let swa_len = usize::try_from(geom.swa_span_bytes)
            .map_err(|_| Error::from_reason("Inkling2 SWA span overflows usize"))?;
        let conv_len = usize::try_from(geom.conv_span_bytes)
            .map_err(|_| Error::from_reason("Inkling2 ShortConv span overflows usize"))?;

        // Pre-check tier availability, staging availability, key/layout validity, and quota/volume
        // fit under `MakeRoom::Evict` BEFORE doing any GPU readback.
        let (layout, key, chain) = {
            let Some(disk) = self.disk.as_ref() else {
                return Ok(None);
            };
            if !disk.engine.can_snapshot_to_disk()
                || disk.pending_relabel.is_some()
                || disk.has_read_waiters()
            {
                return Ok(None);
            }
            if disk.engine.staging.as_ref().map(Vec::len) != Some(total_len) {
                return Ok(None);
            }
            let Some(layout) = disk.engine.layout(boundary as usize) else {
                return Ok(None);
            };
            let Some(key) = lineage_keys(
                ColdGroup::DFlash2State,
                disk.tier.state_fingerprint,
                lineage,
                bs,
            )
            .last()
            .copied() else {
                return Ok(None);
            };
            let chain = lineage_keys(ColdGroup::Kv, disk.tier.kv_fingerprint, lineage, bs);
            if chain.is_empty() {
                return Ok(None);
            }
            let mut preview_extra_keys: Vec<Vec<u64>> =
                boundary_extra_keys.iter().take(blocks).cloned().collect();
            while preview_extra_keys.last().is_some_and(Vec::is_empty) {
                preview_extra_keys.pop();
            }
            let preview_label = ColdStateLabel {
                tokens: lineage.tokens.to_vec(),
                extra_keys: preview_extra_keys,
                salt: lineage.salt,
                last_used: 0,
                checkpoint: class == StateClass::Checkpoint && !self.store.in_use(mark),
            };
            let state_bytes = mlx_paged_attn::state_object_bytes(&layout, &preview_label);
            let missing = missing_keys(&disk.tier, &chain) as u64;
            let lacking = missing
                .saturating_mul(disk.engine.block_bytes)
                .saturating_add(state_bytes);
            let taken = disk.tier.manager.total_bytes();
            let Some(free) = disk.tier.manager.room_above_reserve() else {
                return Ok(None);
            };
            if (chain.len() as u64)
                .saturating_mul(disk.engine.block_bytes)
                .saturating_add(state_bytes)
                > disk.tier.limit
                || lacking > free.saturating_add(taken)
            {
                return Ok(None);
            }
            (layout, key, chain)
        };

        // Ensure Metal pool writes & ShortConv arrays are materialized and register Group 0 blocks.
        coordinator
            .eval_pending_pool_writes_all()
            .map_err(Error::from_reason)?;
        eval_conv_state_arrays(conv_state)?;
        coordinator
            .register_full_committed_blocks_with_extra_keys(
                seq_id,
                boundary,
                boundary_extra_keys,
                cache_salt,
            )
            .map_err(Error::from_reason)?;

        // Borrow the single preallocated staging buffer (zero multi-MiB heap allocation).
        let Some(mut staging) = self
            .disk
            .as_mut()
            .and_then(|d| d.engine.staging_for_write())
        else {
            return Ok(None);
        };
        if staging.len() != total_len {
            if let Some(disk) = self.disk.as_mut() {
                disk.engine.staging = Some(staging);
            }
            return Ok(None);
        }

        // Encode Span 0 (SWA), Span 1 (ShortConv), and Span 2 (optional DraftContextWindow)
        // directly into `&mut staging[..]` with 100% byte-identical layout to `encode_into`.
        let encode_res: std::result::Result<(bool, u32, u64), String> = (|| {
            let (swa_buf, rest) = staging.split_at_mut(swa_len);
            let (conv_buf, dw_buf) = rest.split_at_mut(conv_len);
            read_sliding_raw_blocks_into(coordinator, geom, seq_id, boundary, swa_buf)?;
            pack_short_conv_state_into(geom, conv_state, conv_buf)?;
            if geom.draft_window_span_bytes > 0 {
                let header_len = DRAFT_WINDOW_HEADER_BYTES as usize;
                let raw_len = dw_buf
                    .len()
                    .checked_sub(header_len)
                    .ok_or_else(|| "Inkling2 draft window span smaller than header".to_string())?;
                let mut encoded_begin: Option<u32> = None;
                if let Some(dw_in) = draft_window.as_ref()
                    && dw_in.matches_geometry_for(geom, boundary)
                {
                    match *dw_in {
                        #[cfg(feature = "test-hooks")]
                        DraftWindowInput::Packed(dw) => {
                            if dw.bytes.len() == raw_len {
                                dw_buf[0..4].copy_from_slice(&1u32.to_le_bytes());
                                dw_buf[4..8].copy_from_slice(&dw.begin.to_le_bytes());
                                dw_buf[header_len..].copy_from_slice(&dw.bytes);
                                encoded_begin = Some(dw.begin);
                            }
                        }
                        DraftWindowInput::Boundary(BoundaryDraftWindow::Packed(dw)) => {
                            if dw.bytes.len() == raw_len {
                                dw_buf[0..4].copy_from_slice(&1u32.to_le_bytes());
                                dw_buf[4..8].copy_from_slice(&dw.begin.to_le_bytes());
                                dw_buf[header_len..].copy_from_slice(&dw.bytes);
                                encoded_begin = Some(dw.begin);
                            }
                        }
                        DraftWindowInput::Boundary(BoundaryDraftWindow::Device(win)) => {
                            #[cfg(any(test, feature = "test-hooks"))]
                            let fail_pack = std::mem::take(&mut self.fail_next_draft_window_pack);
                            #[cfg(not(any(test, feature = "test-hooks")))]
                            let fail_pack = false;
                            let write_res = if fail_pack {
                                Err(Error::from_reason(
                                    "injected draft-window serialization failure",
                                ))
                            } else {
                                win.write_bytes(&mut dw_buf[header_len..])
                            };
                            match write_res {
                                Ok(true) => {
                                    dw_buf[0..4].copy_from_slice(&1u32.to_le_bytes());
                                    dw_buf[4..8].copy_from_slice(&win.begin().to_le_bytes());
                                    encoded_begin = Some(win.begin());
                                }
                                Ok(false) => {}
                                Err(err) => {
                                    tracing::warn!(
                                        seq_id,
                                        boundary,
                                        error = %err,
                                        "Inkling2StateStore::capture_boundary_to_disk: optional draft-window serialization failed (publishing target state without draft window)"
                                    );
                                }
                            }
                        }
                    }
                }
                if let Some(begin) = encoded_begin {
                    Ok((true, begin, raw_len as u64))
                } else {
                    dw_buf.fill(0);
                    Ok((false, boundary.saturating_sub(geom.sliding_window), 0))
                }
            } else {
                Ok((false, boundary.saturating_sub(geom.sliding_window), 0))
            }
        })();
        let (has_draft_window, window_begin, dw_raw_bytes) = match encode_res {
            Ok(encoded) => encoded,
            Err(err) => {
                if let Some(disk) = self.disk.as_mut() {
                    disk.engine.staging = Some(staging);
                }
                return Err(Error::from_reason(err));
            }
        };

        let swa_live_bytes = if coordinator.sliding_adapter().is_some() {
            geom.live_swa_bytes(boundary).map_err(Error::from_reason)? as u64
        } else {
            0
        };
        let cached_bytes = swa_live_bytes
            .saturating_add(geom.conv_span_bytes)
            .saturating_add(dw_raw_bytes);

        let (write_hold, chain_owed) = {
            let Some(disk) = self.disk.as_ref() else {
                return Ok(None);
            };
            disk.tier.manager.touch(&chain);
            let mut hold_keys = chain.clone();
            hold_keys.push(key);
            let hold = disk.tier.manager.hold_keys(hold_keys);
            let owed = missing_keys(&disk.tier, &chain) > 0;
            (hold, owed)
        };
        let copy = DiskCopy {
            key,
            bytes: 0,
            landed: false,
            window_begin,
            chain_owed,
        };
        let Ok(id) = self.store.insert_disk(lineage, cached_bytes, class, copy) else {
            if let Some(disk) = self.disk.as_mut() {
                disk.engine.staging = Some(staging);
            }
            return Ok(None);
        };
        let Some(label) = self.store.get(id).map(label_of) else {
            self.store.remove(id);
            if let Some(disk) = self.disk.as_mut() {
                disk.engine.staging = Some(staging);
            }
            return Ok(None);
        };
        if let Some(copy_mut) = self.store.disk_mut(id) {
            copy_mut.bytes = mlx_paged_attn::state_object_bytes(&layout, &label);
        }
        let is_checkpoint = self.store.get(id).is_some_and(Entry::checkpoint);
        // Pin `protect_prev_cp`'s SSD blob and complete Global KV chain BEFORE enqueueing the
        // write so `MakeRoom::Evict` (for either the state blob or a subsequent KV chain block)
        // can never evict the predecessor under tight SSD quota — for rolling checkpoint
        // replacements (`keep_prev_checkpoint: false`), prompt-junction Ordinary saves
        // (`keep_prev_checkpoint: true`), and turn-end saves after `scheduled_turn_closed`
        // cleared `seq_checkpoints`.
        let ResolvedPendingPrev {
            protect_prev_cp,
            retire_prev_cp,
            prev_hold,
            seq_prev_disk_lost: _,
        } = self.resolve_pending_prev_protection(
            seq_id,
            id,
            lineage,
            boundary,
            opts.keep_prev_checkpoint,
        );
        let enqueued = if let Some(disk) = self.disk.as_mut() {
            let object = ColdStateObject {
                key,
                fingerprint: disk.tier.state_fingerprint,
                layout,
                label,
                payload: staging,
            };
            match disk.tier.manager.enqueue_state(
                object,
                MakeRoom::Evict,
                disk.engine.landed_tx.clone(),
            ) {
                Ok(()) => {
                    disk.engine.pending = Some(PendingWrite {
                        id,
                        key,
                        _hold: Some(write_hold),
                    });
                    disk.pending_direct_publishes.push(PendingDirectPublish {
                        id,
                        seq_id,
                        protect_prev_cp,
                        retire_prev_cp,
                        is_checkpoint,
                        count_publication: true,
                        _prev_hold: prev_hold,
                    });
                    true
                }
                Err(EnqueueRefused::Busy(object) | EnqueueRefused::Gone(object)) => {
                    disk.engine.staging = Some(object.payload);
                    false
                }
            }
        } else {
            false
        };
        if !enqueued {
            self.store.remove(id);
            self.sync_host_budget();
            return Ok(None);
        }

        // Enqueue succeeded: keep `prev_cp` intact and defer `disk_state_publications` /
        // `checkpoints_published` / `ordinary_published` until `reconcile_pending_direct_publishes`
        // observes BOTH a landed state blob AND a durable Global KV chain (`!chain_owed`), so
        // neither a blob write failure nor a subsequent KV chain failure ever destroys `prev_cp`
        // or falsely increments publication counters.
        if geom.draft_window_span_bytes > 0 {
            if has_draft_window {
                self.clear_window_tracking(id);
            } else {
                self.adopted_unverified_window.remove(&id);
                self.entries_missing_draft_window.insert(id);
            }
        }
        if is_checkpoint {
            self.seq_checkpoints.insert(seq_id, id);
        } else {
            self.seq_checkpoints.retain(|_, v| *v != id);
            if opts.keep_prev_checkpoint {
                self.seq_checkpoints.remove(&seq_id);
            }
            if opts.is_head {
                self.mark_prompt_head(id);
            }
        }
        self.sync_marks(coordinator);
        self.sync_host_budget();
        Ok(Some(id))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capture_boundary_inner(
        &mut self,
        coordinator: &mut Inkling2KVCacheCoordinator,
        conv_state: &Inkling2ShortConvState,
        seq_id: SeqId,
        tokens: &[u32],
        boundary: u32,
        extra_keys: &[Vec<u64>],
        cache_salt: u64,
        class: StateClass,
        draft_window: Option<DraftWindowInput<'_>>,
        governor: Option<(&Governor, u64)>,
        opts: CaptureOptions,
    ) -> Result<Option<EntryId>> {
        if let Some((gov, model_id)) = governor {
            self.flush_direct_failures_to_governor(gov, model_id);
        }
        let bs = coordinator.block_size().max(1);
        if boundary == 0 || !boundary.is_multiple_of(bs) || boundary as usize > tokens.len() {
            return Ok(None);
        }
        let geom = self.resolve_geometry().cloned().ok_or_else(|| {
            Error::from_reason(
                "Inkling2StateStore::capture_boundary: state geometry is not initialized",
            )
        })?;

        let blocks = (boundary / bs) as usize;
        let boundary_extra_keys = &extra_keys[..extra_keys.len().min(blocks)];
        let lineage = Lineage {
            tokens: &tokens[..boundary as usize],
            extra_keys: boundary_extra_keys,
            salt: cache_salt,
        };
        let (_mark, existing_id) = self.store.locate(lineage);

        // 1. Early reuse fast-path BEFORE any SWA/conv/draft readback, host allocation, or
        //    Governor reservation: if `lineage` ALREADY holds a reusable anchor and this capture
        //    cannot upgrade it with a missing draft window, reuse it in place with zero readback.
        let incoming_matches_dw = draft_window
            .as_ref()
            .is_some_and(|w| w.matches_geometry_for(&geom, boundary));
        if let Some(old_id) = existing_id
            && let Some(existing) = self.store.get(old_id)
        {
            let existing_has_ram = existing.ram().is_some();
            let existing_missing_dw = geom.draft_window_span_bytes > 0
                && (existing.ram().is_some_and(|a| a.draft_window.is_none())
                    || (!existing_has_ram
                        && (self.entries_missing_draft_window.contains(&old_id)
                            || self.adopted_unverified_window.contains(&old_id))));
            let pending_same = self
                .disk
                .as_ref()
                .is_some_and(|d| d.pending_write_id() == Some(old_id));
            let incoming_can_upgrade = existing_missing_dw && incoming_matches_dw && !pending_same;
            let _existing_hold = if !existing_has_ram && !incoming_can_upgrade {
                self.disk
                    .as_ref()
                    .and_then(|d| hold_and_verify_disk_entry_durable(&self.store, d, old_id))
            } else {
                None
            };
            let existing_reusable = existing_has_ram || _existing_hold.is_some();
            if existing_reusable && !incoming_can_upgrade {
                let effective_class = if existing.checkpoint() {
                    class
                } else {
                    StateClass::Ordinary
                };
                let chain_re_registered = !self.chain_is_hot(coordinator, old_id);
                if chain_re_registered {
                    coordinator
                        .eval_pending_pool_writes_all()
                        .map_err(Error::from_reason)?;
                    coordinator
                        .register_full_committed_blocks_with_extra_keys(
                            seq_id,
                            boundary,
                            boundary_extra_keys,
                            cache_salt,
                        )
                        .map_err(Error::from_reason)?;
                }
                if let Some(prev_cp) = self.seq_checkpoints.remove(&seq_id)
                    && !opts.keep_prev_checkpoint
                    && prev_cp != old_id
                {
                    self.retire_entry(prev_cp);
                }
                let reused = self.reuse_existing_entry(
                    coordinator,
                    seq_id,
                    old_id,
                    boundary,
                    effective_class,
                    opts,
                    chain_re_registered,
                    true,
                );
                drop(_existing_hold);
                return Ok(Some(reused));
            }
        }

        // 2. Governor admission BEFORE allocating SWA/ShortConv/draft-window host RAM, with a
        //    3-tier recovery stack:
        //    - Fast path: `ClaimClass::Optional` (`Immediate`) RAM reservation.
        //    - Tier 1 (`Failure::EngineBudget` only): clear MLX free pool, then perform strictly
        //      lossless store-owned RAM recovery ONLY when doing so covers the deficit, and retry
        //      RAM reservation.
        //    - Tier 2 (non-Critical `HostPressure` or unrecovered `EngineBudget`): zero-alloc
        //      direct-to-SSD write-through via preallocated `staging` buffer.
        //    - Tier 3 (True refusal): increment `publications_refused` and return `Ok(None)`.
        let swa_bytes = if coordinator.sliding_adapter().is_some() {
            geom.live_swa_bytes(boundary).map_err(Error::from_reason)? as u64
        } else {
            0
        };
        let dw_bytes = draft_window.as_ref().map_or(0, |w| {
            w.new_host_bytes_for(&geom, boundary, &self.host_budget)
        });
        let lineage_bytes = if existing_id.is_none() {
            crate::disk_tier::store::lineage_bytes(boundary as usize, (boundary / bs) as usize)
        } else {
            0
        };
        let peak_bytes = swa_bytes
            .saturating_add(geom.conv_span_bytes)
            .saturating_add(dw_bytes)
            .saturating_add(lineage_bytes);
        let reservation = if let Some((gov, model_id)) = governor
            && peak_bytes > 0
        {
            let parent_spec = gov.scope_claim().and_then(|id| gov.spec(id));
            let (request_id, rank) = parent_spec.map_or((0, ClaimRank::default()), |spec| {
                (spec.request_id, spec.rank)
            });
            let opt_claim = gov.open(
                ClaimSpec {
                    cls: ClaimClass::Optional,
                    request_id,
                    rank,
                    reach: ReachClass::Ordinary,
                    timing: NeedTiming::Immediate,
                },
                model_id,
            );
            let mut res = {
                let _opt_scope = Scope::enter(opt_claim.claim());
                gov.try_reserve(peak_bytes)
            };
            // Tier 1: `Failure::EngineBudget` RAM recovery (never on `HostPressure`).
            let mut reclaim_holds: Vec<ColdKeyHold> = Vec::new();
            let allow_free_pool_clear = should_clear_free_pool_on_engine_budget(
                crate::accelerator::host_has_metal(),
                class,
                opts,
            );
            if matches!(res, Err(Failure::EngineBudget)) {
                if allow_free_pool_clear && gov.clear_free_pool() {
                    let _opt_scope = Scope::enter(opt_claim.claim());
                    res = gov.try_reserve(peak_bytes);
                }
                if matches!(res, Err(Failure::EngineBudget)) {
                    let (reclaimed, holds) = self.reclaim_store_ram_for_capture(
                        coordinator,
                        gov,
                        opt_claim.id(),
                        existing_id,
                        peak_bytes,
                    );
                    reclaim_holds = holds;
                    if reclaimed {
                        let _opt_scope = Scope::enter(opt_claim.claim());
                        res = gov.try_reserve(peak_bytes);
                    }
                }
            }
            drop(reclaim_holds);
            drop(opt_claim);
            match res {
                Ok(reservation) => Some(reservation),
                Err(failure) => {
                    // Tier 2: zero-alloc direct-to-SSD write-through when not under `Critical`.
                    let direct_id =
                        if matches!(failure, Failure::HostPressure | Failure::EngineBudget)
                            && self.disk.is_some()
                            && gov.snapshot().pressure != Pressure::Critical
                        {
                            let id = self.capture_boundary_to_disk(
                                coordinator,
                                conv_state,
                                &geom,
                                seq_id,
                                lineage,
                                boundary,
                                boundary_extra_keys,
                                cache_salt,
                                class,
                                draft_window,
                                opts,
                            )?;
                            self.flush_direct_failures_to_governor(gov, model_id);
                            id
                        } else {
                            None
                        };
                    if let Some(id) = direct_id {
                        return Ok(Some(id));
                    }
                    // Tier 3: true refusal (neither RAM nor SSD succeeded).
                    gov.publication_refused(model_id);
                    self.publication_refusals = self.publication_refusals.saturating_add(1);
                    if class == StateClass::Ordinary {
                        tracing::warn!(
                            seq_id,
                            boundary,
                            peak_bytes,
                            ?failure,
                            "Inkling2StateStore::capture_boundary: refused ordinary state publication (RAM denied and SSD write-through unavailable)"
                        );
                    } else {
                        tracing::debug!(
                            seq_id,
                            boundary,
                            peak_bytes,
                            ?failure,
                            "Inkling2StateStore::capture_boundary: refused optional checkpoint publication"
                        );
                    }
                    return Ok(None);
                }
            }
        } else {
            None
        };

        // Ensure all Metal pool writes & ShortConv arrays are materialized before readback.
        coordinator
            .eval_pending_pool_writes_all()
            .map_err(Error::from_reason)?;
        eval_conv_state_arrays(conv_state)?;

        // Register Group 0 full blocks so their chained hashes are live in the prefix cache.
        let existing_chain_was_hot =
            existing_id.is_some_and(|id| self.chain_is_hot(coordinator, id));
        coordinator
            .register_full_committed_blocks_with_extra_keys(
                seq_id,
                boundary,
                boundary_extra_keys,
                cache_salt,
            )
            .map_err(Error::from_reason)?;

        // Snapshot flat raw SWA blocks covering `[max(0, boundary - sliding_window) .. boundary)`.
        let swa_data: Arc<Vec<u8>> = if coordinator.sliding_adapter().is_some() {
            let flat = coordinator
                .read_sliding_raw_blocks_flat_for(seq_id, boundary)
                .map_err(Error::from_reason)?;
            Arc::new(flat)
        } else {
            Arc::new(Vec::new())
        };
        let conv_data = pack_short_conv_state(&geom, conv_state).map_err(Error::from_reason)?;
        let packed_dw = match draft_window {
            #[cfg(feature = "test-hooks")]
            Some(DraftWindowInput::Packed(dw)) => {
                if geom.draft_window_span_bytes > 0
                    && dw.width == geom.draft_window_width
                    && dw.slots == geom.draft_window_slots
                    && dw.is_complete_for(boundary)
                {
                    Some(dw.clone())
                } else {
                    None
                }
            }
            Some(DraftWindowInput::Boundary(dw)) => {
                #[cfg(any(test, feature = "test-hooks"))]
                let fail_pack = &mut self.fail_next_draft_window_pack;
                match dw.to_packed_for(&geom, boundary, |win| {
                    #[cfg(any(test, feature = "test-hooks"))]
                    if std::mem::take(fail_pack) {
                        return Err(Error::from_reason(
                            "injected draft-window serialization failure",
                        ));
                    }
                    PackedDraftWindow::from_window(win)
                }) {
                    Ok(packed) => packed,
                    Err(err) => {
                        tracing::warn!(
                            seq_id,
                            boundary,
                            error = %err,
                            "Inkling2StateStore::capture_boundary: optional draft-window serialization failed (publishing target checkpoint without draft window)"
                        );
                        None
                    }
                }
            }
            None => None,
        };
        let cached_bytes = (swa_data.len() as u64)
            .saturating_add(conv_data.len() as u64)
            .saturating_add(packed_dw.as_ref().map_or(0, |d| d.bytes.len() as u64));
        let anchor = Inkling2StateAnchor {
            swa_data,
            conv_data,
            draft_window: packed_dw,
            cached_bytes,
        };

        // Detach any previous rolling checkpoint for this sequence; only retire it when
        // `!keep_prev_checkpoint` (e.g. a deeper rolling checkpoint replacing an older one)
        // and never retire `existing_id` itself when recapturing the exact same boundary.
        if let Some(prev_cp) = self.seq_checkpoints.remove(&seq_id)
            && !opts.keep_prev_checkpoint
            && Some(prev_cp) != existing_id
        {
            self.retire_entry(prev_cp);
        }

        let mut effective_class = class;
        if existing_id
            .and_then(|id| self.store.get(id))
            .is_some_and(|e| !e.checkpoint())
        {
            effective_class = StateClass::Ordinary;
        }
        let has_draft_window = anchor.draft_window.is_some();

        // Post-pack fallback: if an entry at `lineage` already holds a complete draft window and
        // this recapture ended up without one (e.g. `to_packed_for` failed), preserve and reuse
        // the existing complete entry in place rather than overwriting it.
        if !has_draft_window
            && let Some(old_id) = existing_id
            && let Some(existing) = self.store.get(old_id)
        {
            let existing_has_complete_dw = existing.ram().is_some_and(|a| a.draft_window.is_some())
                || (existing.ram().is_none()
                    && existing.disk().is_some_and(|c| c.landed && !c.chain_owed)
                    && self
                        .disk
                        .as_ref()
                        .is_some_and(|d| d.entry_disk_restorable(existing))
                    && !self.entries_missing_draft_window.contains(&old_id)
                    && !self.adopted_unverified_window.contains(&old_id));
            if existing_has_complete_dw {
                drop(anchor);
                drop(reservation);
                return Ok(Some(self.reuse_existing_entry(
                    coordinator,
                    seq_id,
                    old_id,
                    boundary,
                    effective_class,
                    opts,
                    !existing_chain_was_hot,
                    true,
                )));
            }
        }

        // Never let a disk-only `existing_id` (`ram().is_none()`) fall through to
        // `HybridStateStore::insert`, which discards duplicate `anchor` payloads.
        if let Some(old_id) = existing_id
            && self.store.get(old_id).is_some_and(|e| e.ram().is_none())
        {
            let was_checkpoint = self.store.get(old_id).is_some_and(Entry::checkpoint);
            let had_label_promote = matches!(
                self.pending_disk_upgrades.get(&old_id),
                Some(PendingDiskUpgrade::LabelPromote { .. })
            );
            let pending_same = self
                .disk
                .as_ref()
                .is_some_and(|d| d.pending_write_id() == Some(old_id));
            let old_disk_copy = self.store.get(old_id).and_then(|e| e.disk().copied());
            let disk_restorable = self.store.get(old_id).is_some_and(|e| {
                self.disk
                    .as_ref()
                    .is_some_and(|d| d.entry_disk_restorable(e))
            });
            let was_missing_dw = self.entries_missing_draft_window.contains(&old_id)
                || self.adopted_unverified_window.contains(&old_id);
            let wants_in_place_upgrade =
                !pending_same && disk_restorable && has_draft_window && was_missing_dw;
            if !wants_in_place_upgrade {
                let disk_unusable = !pending_same && !disk_restorable;
                if disk_unusable {
                    if let Some(disk) = self.disk.as_mut() {
                        if disk.chain.as_ref().is_some_and(|c| c.id == old_id) {
                            disk.chain = None;
                        }
                        if let Some(copy) = old_disk_copy
                            && copy.landed
                        {
                            let tier = Arc::clone(&disk.tier);
                            let _ = tier.while_held(|| {
                                tier.manager.remove(&copy.key);
                            });
                        }
                    }
                    self.store.set_disk(old_id, None);
                    self.clear_upgrade_tracking(old_id);
                } else if !pending_same
                    && disk_restorable
                    && old_disk_copy.is_some_and(|c| c.landed && c.chain_owed)
                    && let Some(copy) = self.store.disk_mut(old_id)
                {
                    copy.chain_owed = false;
                }
                self.store.replace_ram(old_id, anchor);
                let _ = self.reconcile_pending_direct_publishes();
                if let Some(dw) = self
                    .store
                    .get(old_id)
                    .and_then(Entry::ram)
                    .and_then(|a| a.draft_window.as_ref())
                {
                    dw.attach_to(&self.host_budget);
                }
                self.store
                    .reuse(old_id, effective_class == StateClass::Checkpoint);
                self.demote_ram_on_durable.remove(&old_id);
                self.spill_backoff.remove(&old_id);
                self.recent_failed_upgrades.remove(&old_id);
                self.recent_failed_spills.remove(&old_id);
                if geom.draft_window_span_bytes > 0 {
                    if has_draft_window {
                        self.clear_window_tracking(old_id);
                    } else {
                        self.adopted_unverified_window.remove(&old_id);
                        self.entries_missing_draft_window.insert(old_id);
                    }
                }
                if effective_class == StateClass::Checkpoint {
                    self.checkpoints_published += 1;
                    self.seq_checkpoints.insert(seq_id, old_id);
                } else {
                    let effective_is_head = opts.is_head || self.is_prompt_head(old_id);
                    self.ordinary_published += 1;
                    self.seq_checkpoints.retain(|_, v| *v != old_id);
                    if effective_is_head {
                        self.mark_prompt_head(old_id);
                    }
                    if self.disk.as_ref().is_some_and(|d| d.writable()) {
                        let upgrade = if disk_unusable && old_disk_copy.is_some() {
                            Some(PendingDiskUpgrade::Repair {
                                retry_after: Instant::now(),
                            })
                        } else if pending_same && has_draft_window && was_missing_dw {
                            Some(PendingDiskUpgrade::InPlace {
                                retry_after: Instant::now(),
                                promote_label: was_checkpoint || had_label_promote,
                            })
                        } else {
                            None
                        };
                        if let Some(kind) = upgrade {
                            self.pending_disk_upgrades.insert(old_id, kind);
                        } else if was_checkpoint
                            && self.store.get(old_id).is_some_and(|e| e.disk().is_some())
                        {
                            self.enqueue_label_promote(old_id);
                        } else if disk_unusable
                            && opts.enqueue_write_behind
                            && let Some(disk) = self.disk.as_mut()
                        {
                            let writable = disk.writable();
                            let persistent = disk.tier.persistent;
                            let wb_head = write_behind_head_for_ordinary(
                                effective_is_head,
                                boundary_extra_keys,
                                boundary,
                            );
                            disk.write_behind.record_published(
                                &self.store,
                                writable,
                                persistent,
                                old_id,
                                boundary,
                                opts.now,
                                wb_head,
                            );
                        }
                    }
                }
                self.sync_marks(coordinator);
                self.sync_host_budget();
                drop(reservation);
                self.trim_ram_to_cap(coordinator, Some(old_id));
                return Ok(Some(old_id));
            }
        }

        // If an entry ALREADY exists at `lineage` without a draft window (either RAM-resident or
        // SSD-only/adopted-unverified) and our new capture has one (and is not currently in flight
        // on SSD), upgrade it without downgrading an Ordinary entry and WITHOUT losing its
        // durable `DiskCopy` before the upgraded blob atomically replaces it on SSD.
        let mut preserved_head = false;
        if has_draft_window && let Some(old_id) = existing_id {
            let pending_same = self
                .disk
                .as_ref()
                .is_some_and(|d| d.pending_write_id() == Some(old_id));
            let can_upgrade = !pending_same
                && self.store.get(old_id).is_some_and(|e| {
                    e.ram().is_some_and(|a| a.draft_window.is_none())
                        || (e.ram().is_none()
                            && (self.entries_missing_draft_window.contains(&old_id)
                                || self.adopted_unverified_window.contains(&old_id)))
                });
            if can_upgrade {
                let was_checkpoint = self.store.get(old_id).is_some_and(Entry::checkpoint);
                let old_disk_copy = self.store.get(old_id).and_then(|e| e.disk().copied());
                if old_disk_copy.is_some() {
                    let promote_label = (was_checkpoint && effective_class == StateClass::Ordinary)
                        || matches!(
                            self.pending_disk_upgrades.get(&old_id),
                            Some(
                                PendingDiskUpgrade::LabelPromote { .. }
                                    | PendingDiskUpgrade::InPlace {
                                        promote_label: true,
                                        ..
                                    }
                            )
                        );
                    // Preserve `old_id` and its existing `DiskCopy` in-place! Atomically
                    // replace its RAM anchor (updating `cached_bytes`), preserve/upgrade
                    // `Ordinary` class and recency, and record the pending disk upgrade.
                    self.store.replace_ram(old_id, anchor);
                    let _ = self.reconcile_pending_direct_publishes();
                    if let Some(dw) = self
                        .store
                        .get(old_id)
                        .and_then(Entry::ram)
                        .and_then(|a| a.draft_window.as_ref())
                    {
                        dw.attach_to(&self.host_budget);
                    }
                    self.store
                        .reuse(old_id, effective_class == StateClass::Checkpoint);
                    self.clear_window_tracking(old_id);
                    self.demote_ram_on_durable.remove(&old_id);
                    self.pending_disk_upgrades.insert(
                        old_id,
                        PendingDiskUpgrade::InPlace {
                            retry_after: Instant::now(),
                            promote_label,
                        },
                    );
                    self.recent_failed_upgrades.remove(&old_id);
                    match effective_class {
                        StateClass::Checkpoint => {
                            self.checkpoints_published += 1;
                            self.seq_checkpoints.insert(seq_id, old_id);
                        }
                        StateClass::Ordinary => {
                            self.ordinary_published += 1;
                            self.seq_checkpoints.retain(|_, v| *v != old_id);
                            if opts.is_head {
                                self.mark_prompt_head(old_id);
                            }
                        }
                    }
                    self.sync_marks(coordinator);
                    self.sync_host_budget();
                    drop(reservation);
                    self.trim_ram_to_cap(coordinator, Some(old_id));
                    return Ok(Some(old_id));
                }
                // RAM-only entry (`disk().is_none()`): safe to replace directly in RAM.
                preserved_head = self.prompt_heads.remove(&old_id);
                self.seq_checkpoints.retain(|_, v| *v != old_id);
                if let Some(disk) = self.disk.as_mut()
                    && disk.chain.as_ref().is_some_and(|c| c.id == old_id)
                {
                    disk.chain = None;
                }
                self.clear_window_tracking(old_id);
                self.clear_upgrade_tracking(old_id);
                self.store.remove(old_id);
            }
        }

        let inserted = self.store.insert(lineage, anchor, effective_class)?;
        if let Some(dw) = self
            .store
            .get(inserted.id)
            .and_then(Entry::ram)
            .and_then(|a| a.draft_window.as_ref())
        {
            dw.attach_to(&self.host_budget);
        }
        self.demote_ram_on_durable.remove(&inserted.id);
        if geom.draft_window_span_bytes > 0 {
            if inserted.new {
                if has_draft_window {
                    self.clear_window_tracking(inserted.id);
                } else {
                    self.adopted_unverified_window.remove(&inserted.id);
                    self.entries_missing_draft_window.insert(inserted.id);
                }
            } else if self
                .store
                .get(inserted.id)
                .and_then(Entry::ram)
                .is_some_and(|a| a.draft_window.is_some())
            {
                self.clear_window_tracking(inserted.id);
            }
        }

        match effective_class {
            StateClass::Checkpoint => {
                self.checkpoints_published += 1;
                self.seq_checkpoints.insert(seq_id, inserted.id);
            }
            StateClass::Ordinary => {
                let effective_is_head =
                    opts.is_head || preserved_head || self.is_prompt_head(inserted.id);
                self.ordinary_published += 1;
                self.seq_checkpoints.retain(|_, v| *v != inserted.id);
                if effective_is_head {
                    self.mark_prompt_head(inserted.id);
                }
                let has_disk = self
                    .store
                    .get(inserted.id)
                    .is_some_and(|e| e.disk().is_some());
                if inserted.upgraded && has_disk {
                    self.enqueue_label_promote(inserted.id);
                } else if (opts.enqueue_write_behind || preserved_head)
                    && !self.pending_disk_upgrades.contains_key(&inserted.id)
                    && let Some(disk) = self.disk.as_mut()
                {
                    let writable = disk.writable();
                    let persistent = disk.tier.persistent;
                    let wb_head = write_behind_head_for_ordinary(
                        effective_is_head,
                        boundary_extra_keys,
                        boundary,
                    );
                    disk.write_behind.record_published(
                        &self.store,
                        writable,
                        persistent,
                        inserted.id,
                        boundary,
                        opts.now,
                        wb_head,
                    );
                }
            }
        }
        self.sync_marks(coordinator);
        self.sync_host_budget();
        drop(reservation);
        self.trim_ram_to_cap(coordinator, Some(inserted.id));
        Ok(Some(inserted.id))
    }

    #[cfg(feature = "test-hooks")]
    pub fn has_pending_disk_upgrade(&self, id: EntryId) -> bool {
        self.pending_disk_upgrades.contains_key(&id)
    }

    pub fn clear_seq_checkpoint(&mut self, seq_id: SeqId) {
        self.seq_checkpoints.remove(&seq_id);
    }

    /// Remove a disposable checkpoint from RAM and SSD (if not currently in flight, not protected
    /// by a pending direct-to-SSD publication, and not still referenced by another sequence).
    pub fn retire_entry(&mut self, id: EntryId) {
        let Some(entry) = self.store.get(id) else {
            return;
        };
        if !entry.checkpoint() {
            return;
        }
        if self.is_protected_by_pending_direct_publish(id)
            || self.seq_checkpoints.values().any(|&eid| eid == id)
        {
            return;
        }
        let disk_key = entry.disk().map(|copy| copy.key);
        if self
            .disk
            .as_ref()
            .is_some_and(|disk| disk.pending_write_id() == Some(id))
        {
            return;
        }
        if let Some(disk) = self.disk.as_mut() {
            if disk.chain.as_ref().is_some_and(|c| c.id == id) {
                disk.chain = None;
            }
            if let Some(key) = disk_key {
                let tier = Arc::clone(&disk.tier);
                let _ = tier.while_held(|| {
                    tier.manager.remove(&key);
                });
            }
        }
        self.seq_checkpoints.retain(|_, v| *v != id);
        self.clear_window_tracking(id);
        self.clear_upgrade_tracking(id);
        self.prompt_heads.remove(&id);
        self.store.remove(id);
        self.sync_host_budget();
    }

    /// Remove a dead claimed-landed disk-only entry (`ram().is_none()`, `landed && !chain_owed`)
    /// whose SSD state blob or Global KV chain was evicted, so future captures at that exact
    /// boundary can write afresh instead of repeatedly hitting the stale entry.
    ///
    /// Tradeoff note: once SSD KV backing is incomplete, invalidating an unheld/unused entry (while
    /// leaving the intact predecessor `prev_cp` untouched) lets the next capture under sustained
    /// host pressure write a fresh durable SSD entry instead of being permanently stuck refusing
    /// that boundary. Any entry currently `in_use` or pinned by an active [`ColdKeyHold`] (e.g. an
    /// in-flight async restore) is left intact so `ColdCacheManager::remove` never unlinks an
    /// active restore's state blob.
    ///
    /// Unlike [`Self::retire_entry`], this cleans up both `StateClass::Checkpoint` and
    /// `StateClass::Ordinary` entries once verified unbacked on SSD, while refusing to touch any
    /// entry that still has RAM, is not claimed-landed (`!landed || chain_owed`), is currently
    /// `in_use` or pinned by any `ColdKeyHold`, is in flight on the disk writer/relabel/upgrade
    /// lane, or is still referenced by `disk.pending_direct_publishes`.
    fn invalidate_stale_disk_only_entry(&mut self, id: EntryId) {
        let Some(entry) = self.store.get(id) else {
            return;
        };
        if entry.ram().is_some() {
            return;
        }
        let Some(copy) = entry.disk().copied() else {
            return;
        };
        if !copy.landed || copy.chain_owed {
            return;
        }
        if self.store.in_use(entry.mark()) {
            return;
        }
        if self.is_protected_by_pending_direct_publish(id) {
            return;
        }
        if self
            .in_flight_disk_upgrade
            .as_ref()
            .is_some_and(|u| u.id == id)
        {
            return;
        }
        if self.disk.as_ref().is_some_and(|disk| {
            disk.pending_write_id() == Some(id)
                || disk.engine.pending.as_ref().is_some_and(|p| p.id == id)
                || disk.pending_relabel.as_ref().is_some_and(|p| p.id == id)
                || disk.engine.has_pending_relabel(id)
                || disk.tier.manager.is_held(&copy.key)
        }) {
            return;
        }
        if let Some(disk) = self.disk.as_mut() {
            if disk.chain.as_ref().is_some_and(|c| c.id == id) {
                disk.chain = None;
            }
            let tier = Arc::clone(&disk.tier);
            let _ = tier.while_held(|| {
                tier.manager.remove(&copy.key);
            });
        }
        self.seq_checkpoints.retain(|_, v| *v != id);
        self.clear_window_tracking(id);
        self.clear_upgrade_tracking(id);
        self.prompt_heads.remove(&id);
        self.store.remove(id);
        self.sync_host_budget();
    }

    /// Enqueue an off-thread `LabelPromote` rewrite on `ColdCacheManager`'s writer thread under
    /// `MakeRoom::Refuse`. Neither reads from SSD on the scheduler thread nor borrows
    /// `StateDiskEngine`'s reusable staging buffer, and keeps `entry.disk()` at
    /// `Some(old_copy)` (`landed: true`) throughout the rewrite so concurrent restores continue
    /// hitting the already-landed SSD copy without interruption.
    fn stage_state_relabel(
        &mut self,
        id: EntryId,
        old_copy: DiskCopy,
        fallback_hold: ColdKeyHold,
    ) -> Staged {
        let Some(entry) = self.store.get(id) else {
            return Staged::Refused;
        };
        let Some(disk) = self.disk.as_mut() else {
            return Staged::Refused;
        };
        let (Some(layout), Some(key)) = (
            disk.engine.layout(entry.depth()),
            disk.engine.state_key(entry),
        ) else {
            return Staged::Refused;
        };
        if key != old_copy.key {
            return Staged::Refused;
        }
        disk.engine.touch_kv_chain(entry);
        let relabel = mlx_paged_attn::ColdStateRelabel {
            key,
            fingerprint: disk.tier.state_fingerprint,
            layout,
            label: crate::disk_tier::state_disk::label_of(entry),
        };
        match disk.tier.manager.enqueue_state_relabel(
            relabel,
            MakeRoom::Refuse,
            disk.relabel_tx.clone(),
        ) {
            Ok(()) => {
                disk.pending_relabel = Some(PendingRelabel {
                    id,
                    key,
                    _fallback_hold: fallback_hold,
                });
                Staged::Started
            }
            Err(mlx_paged_attn::EnqueueRefused::Busy(_)) => Staged::Busy,
            Err(mlx_paged_attn::EnqueueRefused::Gone(_)) => Staged::Refused,
        }
    }

    /// Stage `id`'s RAM anchor into the reusable host buffer (or enqueue an off-thread
    /// `LabelPromote` rewrite on the writer thread) and submit its SSD write.
    pub fn stage_entry(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
        room: MakeRoom,
        keep_ram: bool,
    ) -> bool {
        let Some(entry) = self.store.get(id) else {
            return false;
        };
        let pending_kind = self.pending_disk_upgrades.get(&id).copied();
        let has_ram = entry.ram().is_some();
        let is_label_promote =
            matches!(pending_kind, Some(PendingDiskUpgrade::LabelPromote { .. }));
        if is_label_promote {
            let persistent_writable = self
                .disk
                .as_ref()
                .is_some_and(|d| d.tier.persistent && d.writable());
            if !persistent_writable || entry.checkpoint() || entry.disk().is_none() {
                self.pending_disk_upgrades.remove(&id);
                return false;
            }
        }
        let upgrade_old_copy = match pending_kind {
            Some(PendingDiskUpgrade::InPlace { .. } | PendingDiskUpgrade::LabelPromote { .. }) => {
                entry.disk().copied()
            }
            Some(PendingDiskUpgrade::Repair { .. }) | None => None,
        };
        let (writable, writing) = match self.disk.as_ref() {
            Some(disk) => (disk.writable(), disk.writing()),
            None => return false,
        };
        if !writable || writing {
            return false;
        }
        // For `LabelPromote`, wait cleanly until the initial state blob AND its owed Global KV
        // chain have landed on SSD before reading/relabeling the blob (never treat an in-flight
        // or `chain_owed` initial write as stale or place it in backoff).
        if is_label_promote && upgrade_old_copy.is_some_and(|c| !c.landed || c.chain_owed) {
            return false;
        }
        // Acquire a `ColdKeyHold` pinning `old_copy.key` and its entire Global KV chain BEFORE
        // checking presence so a competing writer job cannot evict the SSD fallback after our
        // pre-check passes. The hold is dropped automatically on any early return / refusal and
        // moved onto `PendingRelabel` (for `LabelPromote`) or `StateDiskEngine`'s pending
        // replacement slot (for `InPlace`) once staging starts so `clear_ram_and_checkpoints()`
        // never releases the hold while the replacement write is in flight.
        let mut upgrade_in_place: Option<(DiskCopy, InFlightDiskUpgradeKind)> = None;
        let mut upgrade_hold: Option<ColdKeyHold> = None;
        let mut stale_upgrade_copy: Option<DiskCopy> = None;
        if let Some(old_copy) = upgrade_old_copy
            && old_copy.landed
            && let Some(disk) = self.disk.as_ref()
        {
            let mut hold_keys = disk.engine.kv_chain_keys(entry);
            hold_keys.push(old_copy.key);
            let hold = disk.tier.manager.hold_keys(hold_keys);
            let intact = disk
                .tier
                .manager
                .contains_in(&old_copy.key, ColdGroup::DFlash2State)
                && disk.engine.chain_on_disk(entry);
            if intact {
                let in_flight_kind = match pending_kind {
                    Some(PendingDiskUpgrade::InPlace { promote_label, .. }) => {
                        InFlightDiskUpgradeKind::InPlace { promote_label }
                    }
                    _ => InFlightDiskUpgradeKind::LabelPromote,
                };
                upgrade_in_place = Some((old_copy, in_flight_kind));
                upgrade_hold = Some(hold);
            } else {
                drop(hold);
                stale_upgrade_copy = Some(old_copy);
            }
        }
        let mut transitioned_to_repair = false;
        if matches!(pending_kind, Some(PendingDiskUpgrade::InPlace { .. }))
            && upgrade_old_copy.is_none()
        {
            self.pending_disk_upgrades.insert(
                id,
                PendingDiskUpgrade::Repair {
                    retry_after: Instant::now(),
                },
            );
            transitioned_to_repair = true;
        }
        if let Some(old_copy) = stale_upgrade_copy {
            if !has_ram {
                // SSD-only `LabelPromote` whose old blob or Global KV chain was already evicted:
                // no RAM copy exists to repair it. Clean up the dead entry and drop tracking.
                if let Some(disk) = self.disk.as_mut() {
                    if disk.chain.as_ref().is_some_and(|c| c.id == id) {
                        disk.chain = None;
                    }
                    disk.tier.manager.remove(&old_copy.key);
                }
                self.seq_checkpoints.retain(|_, v| *v != id);
                self.clear_window_tracking(id);
                self.clear_upgrade_tracking(id);
                self.prompt_heads.remove(&id);
                self.store.remove(id);
                self.sync_marks(coordinator);
                self.sync_host_budget();
                return false;
            }
            // The old SSD blob's Global KV chain (or blob itself) was already evicted from SSD,
            // so the old SSD copy is no longer restorable. Remove the dead old SSD blob, transition
            // upgrade tracking to `Repair` (never drop it!), and fall through to the normal
            // fresh-write path (`chain_owed = true`) so both the upgraded blob AND its missing
            // Global KV chain are repaired before the upgrade is marked complete.
            if let Some(disk) = self.disk.as_mut() {
                if disk.chain.as_ref().is_some_and(|c| c.id == id) {
                    disk.chain = None;
                }
                disk.tier.manager.remove(&old_copy.key);
            }
            self.store.set_disk(id, None);
            self.pending_disk_upgrades.insert(
                id,
                PendingDiskUpgrade::Repair {
                    retry_after: Instant::now(),
                },
            );
            self.recent_failed_upgrades.remove(&id);
            transitioned_to_repair = true;
        }
        let Some(entry) = self.store.get(id) else {
            return false;
        };
        let can_stage = self.disk.as_ref().is_some_and(|disk| {
            if let Some((old_copy, _)) = upgrade_in_place.as_ref() {
                // An in-place upgrade or label relabel of an already-landed state blob whose KV
                // chain is already on disk only charges the net delta `(new_state - old_copy.bytes)`
                // against the logical quota, so it fits whenever the post-overwrite total stays
                // within `tier.limit` and the volume has `new_state` bytes free above reserve for
                // the replacement `.tmp` file. Never fall back to `point_fits(entry, room)`: under
                // `MakeRoom::Evict`, `point_fits` can return `true` when `free < new_state` and
                // cause `ColdCacheManager::persist_with` to evict live KV blocks (including this
                // anchor's own Global KV chain) while chasing volume headroom.
                old_copy.landed
                    && disk.engine.chain_on_disk(entry)
                    && disk
                        .engine
                        .layout(entry.depth())
                        .and_then(|layout| {
                            let new_state = mlx_paged_attn::state_object_bytes(
                                &layout,
                                &crate::disk_tier::state_disk::label_of(entry),
                            );
                            let free = disk.tier.manager.room_above_reserve()?;
                            let taken = disk.tier.manager.total_bytes();
                            let projected = taken
                                .saturating_sub(old_copy.bytes)
                                .saturating_add(new_state);
                            Some(projected <= disk.tier.limit && new_state <= free)
                        })
                        .unwrap_or(false)
            } else {
                entry.ram().is_some() && entry.disk().is_none() && disk.point_fits(entry, room)
            }
        });
        if !can_stage {
            if transitioned_to_repair {
                self.sync_marks(coordinator);
            }
            if self.disk.as_ref().is_none_or(|d| !d.writing())
                && let Some(pending) = self.pending_disk_upgrades.get_mut(&id)
            {
                pending.set_retry_after(upgrade_retry_after());
            }
            return false;
        }
        let is_pending_upgrade = self.pending_disk_upgrades.contains_key(&id);
        let label_promote_copy = upgrade_in_place.and_then(|(old_copy, kind)| {
            (kind == InFlightDiskUpgradeKind::LabelPromote).then_some(old_copy)
        });
        let staged = if let Some(old_copy) = label_promote_copy {
            let Some(fallback_hold) = upgrade_hold.take() else {
                return false;
            };
            self.stage_state_relabel(id, old_copy, fallback_hold)
        } else if let Some((old_copy, _)) = upgrade_in_place {
            let Some(fallback_hold) = upgrade_hold.take() else {
                return false;
            };
            self.store.set_disk(id, None);
            // Always enqueue in-place SSD upgrades with `MakeRoom::Refuse`: even if volume
            // headroom or quota changes between this model-thread pre-check and async writer
            // execution, the writer must NEVER evict any object (including the old blob's Global
            // KV chain) — it cleanly refuses, rolls back `old_copy`, and preserves the old durable
            // SSD hit.
            let effective_keep_ram = keep_ram || is_pending_upgrade;
            let Some(disk) = self.disk.as_mut() else {
                self.store.set_disk(id, Some(old_copy));
                return false;
            };
            disk.engine.stage_replacement(
                &mut self.store,
                id,
                MakeRoom::Refuse,
                effective_keep_ram,
                (),
                fallback_hold,
            )
        } else {
            let effective_keep_ram = keep_ram || is_pending_upgrade;
            let Some(disk) = self.disk.as_mut() else {
                return false;
            };
            disk.engine
                .stage(&mut self.store, id, room, effective_keep_ram, ())
        };
        match staged {
            Staged::Started => {
                self.spill_backoff.remove(&id);
                self.recent_failed_spills.remove(&id);
                if let Some((old_copy, in_flight_kind)) = upgrade_in_place {
                    self.pending_disk_upgrades.remove(&id);
                    self.recent_failed_upgrades.remove(&id);
                    self.in_flight_disk_upgrade = Some(InFlightDiskUpgrade {
                        id,
                        kind: in_flight_kind,
                        old_copy,
                    });
                    if in_flight_kind != InFlightDiskUpgradeKind::LabelPromote
                        && let Some(disk) = self.disk.as_mut()
                    {
                        disk.preserve_entry_on_state_failure = Some(id);
                    }
                } else if is_pending_upgrade {
                    // Keep `PendingDiskUpgrade::Repair` tracked until BOTH the replacement state
                    // blob AND its complete Global KV chain land!
                    self.recent_failed_upgrades.remove(&id);
                }
                self.sync_marks(coordinator);
                self.sync_host_budget();
                true
            }
            Staged::Busy => {
                if let Some((old_copy, _)) = upgrade_in_place {
                    if label_promote_copy.is_none() {
                        self.store.set_disk(id, Some(old_copy));
                    }
                } else if transitioned_to_repair {
                    self.sync_marks(coordinator);
                }
                if let Some(pending) = self.pending_disk_upgrades.get_mut(&id) {
                    pending.set_retry_after(upgrade_retry_after());
                }
                false
            }
            Staged::Refused => {
                let retry = upgrade_retry_after();
                let old_still_indexed = upgrade_in_place.is_some_and(|(old_copy, _)| {
                    self.disk.as_ref().is_some_and(|d| {
                        d.tier
                            .manager
                            .contains_in(&old_copy.key, ColdGroup::DFlash2State)
                    })
                });
                if let Some((old_copy, _)) = upgrade_in_place {
                    if old_still_indexed {
                        if label_promote_copy.is_none() {
                            self.store.set_disk(id, Some(old_copy));
                        }
                    } else if !has_ram {
                        self.seq_checkpoints.retain(|_, v| *v != id);
                        self.clear_window_tracking(id);
                        self.clear_upgrade_tracking(id);
                        self.prompt_heads.remove(&id);
                        self.store.remove(id);
                        self.sync_marks(coordinator);
                        self.sync_host_budget();
                        if let Some(disk) = self.disk.as_mut() {
                            disk.counters.offload_failures += 1;
                        }
                        return false;
                    } else {
                        self.store.set_disk(id, None);
                        self.pending_disk_upgrades
                            .insert(id, PendingDiskUpgrade::Repair { retry_after: retry });
                        self.sync_marks(coordinator);
                    }
                } else if transitioned_to_repair {
                    self.sync_marks(coordinator);
                }
                if let Some(pending) = self.pending_disk_upgrades.get_mut(&id) {
                    pending.set_retry_after(retry);
                    self.recent_failed_upgrades.insert(id);
                } else if self.store.get(id).is_some_and(|e| e.ram().is_some()) {
                    self.recent_failed_spills.insert(id);
                }
                if self.store.get(id).is_some() {
                    self.spill_backoff.insert(id, retry);
                }
                if let Some(disk) = self.disk.as_mut() {
                    disk.counters.offload_failures += 1;
                }
                false
            }
        }
    }

    fn erase_reclaimed_entry(&mut self, coordinator: &Inkling2KVCacheCoordinator, id: EntryId) {
        self.seq_checkpoints.retain(|_, v| *v != id);
        self.clear_window_tracking(id);
        self.clear_upgrade_tracking(id);
        self.prompt_heads.remove(&id);
        if let Some(disk) = self.disk.as_mut() {
            if disk.chain.as_ref().is_some_and(|c| c.id == id) {
                disk.chain = None;
            }
            disk.engine.erase(&mut self.store, id);
        } else {
            self.store.remove(id);
        }
        self.sync_marks(coordinator);
        self.sync_host_budget();
    }

    /// Reclaim RAM for `id` under governor pressure (patient default: `allow_wait = true`).
    pub fn reclaim_entry(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
    ) -> ReclaimOutcome {
        self.reclaim_entry_with_options(coordinator, id, true, false)
    }

    /// Reclaim RAM for `id` under governor pressure (`need_pages = false` convenience wrapper).
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn reclaim_entry_with_wait(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
        allow_wait: bool,
    ) -> ReclaimOutcome {
        self.reclaim_entry_with_options(coordinator, id, allow_wait, false)
    }

    /// Reclaim RAM (and, when `need_pages == true`, Global KV pages) for `id` under governor
    /// pressure:
    /// - If `id` is protected by an in-flight direct-to-SSD publication (`pending_direct_publishes`
    ///   replacement or rollback predecessor `retire_prev_cp`), returns `ReclaimOutcome::Protected`
    ///   without mutating or dropping RAM.
    /// - When `allow_wait == true` (patient claim):
    ///   - If it has a landed disk copy whose Global KV chain is still owed, return `Pending`
    ///     without dropping RAM until the chain lands (if the chain fails, RAM stays intact).
    ///   - If it already has a landed, restorable disk copy, drop RAM immediately.
    ///   - If SSD is writable and not busy, spill it to SSD (`MakeRoom::Evict`) and drop RAM.
    ///   - If a write is already in flight, return `Pending` so the ledger tries another victim.
    ///   - If no SSD tier or point doesn't fit, remove the entry.
    /// - When `allow_wait == false` (urgent/immediate claim):
    ///   - If it already has a landed, restorable disk copy (`!chain_owed`), drop RAM immediately.
    ///   - If an in-place SSD upgrade is in flight (`in_flight_disk_upgrade`) and either
    ///     `!need_pages` or `!chain_owed`, drop RAM immediately while keeping the entry indexed so
    ///     the upgrade or fallback `old_copy` survives.
    ///   - If it has no disk copy yet, SSD can stage immediately without waiting, AND either
    ///     `!need_pages` or the entry's complete Global KV chain is already on SSD with no chain
    ///     cursor in flight (so `stage` leaves `chain_owed == false` and immediately unmarks KV
    ///     pages), spill and drop RAM immediately.
    ///   - Otherwise (incomplete `chain_owed` SSD copy, fresh RAM anchor whose spill would owe a
    ///     KV chain under `need_pages`, in-flight write, busy staging buffer, or unfit point),
    ///     discard any incomplete cache copy and erase `id` immediately to free RAM & KV pages.
    pub fn reclaim_entry_with_options(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
        allow_wait: bool,
        need_pages: bool,
    ) -> ReclaimOutcome {
        if self.is_protected_by_pending_direct_publish(id) {
            return ReclaimOutcome::Protected;
        }
        let has_dw_span = self
            .resolve_geometry()
            .is_some_and(|g| g.draft_window_span_bytes > 0);
        if self.disk.is_none() {
            if self.store.get(id).is_some_and(|e| e.ram().is_some()) {
                self.erase_reclaimed_entry(coordinator, id);
            }
            return ReclaimOutcome::Erased;
        }

        if self.retire_unwritable_incomplete_disk_copies() {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }

        let (disk_writable, has_ram, disk_copy, disk_restorable) =
            match (self.disk.as_ref(), self.store.get(id)) {
                (Some(disk), Some(entry)) => (
                    disk.writable(),
                    entry.ram().is_some(),
                    entry.disk().copied(),
                    disk.entry_disk_restorable(entry),
                ),
                _ => (false, false, None, false),
            };

        if !allow_wait {
            if !has_ram {
                return ReclaimOutcome::Erased;
            }
            if disk_copy.is_some_and(|c| c.landed && !c.chain_owed) && disk_restorable {
                match self.pending_disk_upgrades.remove(&id) {
                    Some(PendingDiskUpgrade::InPlace { promote_label, .. }) => {
                        if has_dw_span {
                            self.entries_missing_draft_window.insert(id);
                        }
                        if promote_label
                            && self
                                .disk
                                .as_ref()
                                .is_some_and(|d| d.tier.persistent && d.writable())
                            && self.store.get(id).is_some_and(|e| !e.checkpoint())
                        {
                            self.pending_disk_upgrades.insert(
                                id,
                                PendingDiskUpgrade::LabelPromote {
                                    retry_after: Instant::now(),
                                },
                            );
                        }
                    }
                    Some(PendingDiskUpgrade::LabelPromote { retry_after }) => {
                        self.pending_disk_upgrades
                            .insert(id, PendingDiskUpgrade::LabelPromote { retry_after });
                    }
                    Some(PendingDiskUpgrade::Repair { .. }) | None => {}
                }
                self.recent_failed_upgrades.remove(&id);
                self.recent_failed_spills.remove(&id);
                self.spill_backoff.remove(&id);
                self.demote_ram_on_durable.remove(&id);
                self.store.drop_ram(id);
                self.sync_marks(coordinator);
                self.sync_host_budget();
                return ReclaimOutcome::RamDropped;
            }
            if let Some(in_flight) = self.in_flight_disk_upgrade.as_ref().filter(|u| u.id == id)
                && (!need_pages || !disk_copy.is_some_and(|c| c.chain_owed))
                && self.disk.as_ref().is_some_and(|d| {
                    d.tier
                        .manager
                        .contains_in(&in_flight.old_copy.key, ColdGroup::DFlash2State)
                        && self
                            .store
                            .get(id)
                            .is_some_and(|e| d.engine.chain_on_disk(e))
                })
            {
                // An in-place upgrade write is in flight over a pinned, already-durable SSD prefix
                // (`old_copy` + its Global KV chain held by `_fallback_hold`): drop ONLY RAM
                // immediately while keeping the store entry indexed and `in_flight_disk_upgrade`
                // intact so `poll_offload` / `tick` keeps the upgraded blob on success or restores
                // `old_copy` on failure. When `need_pages` is true, this path only runs when
                // `!chain_owed` so dropping RAM immediately unmarks the entry's Global KV pages too.
                self.recent_failed_upgrades.remove(&id);
                self.recent_failed_spills.remove(&id);
                self.spill_backoff.remove(&id);
                self.demote_ram_on_durable.remove(&id);
                self.store.drop_ram(id);
                self.sync_marks(coordinator);
                self.sync_host_budget();
                return ReclaimOutcome::RamDropped;
            }
            let can_immediate_spill = disk_copy.is_none()
                && self.disk.as_ref().is_some_and(|d| {
                    !d.writing()
                        && !d.has_read_waiters()
                        && d.engine.reclaim_writes(&self.store, id)
                        && (!need_pages
                            || (d.chain.is_none()
                                && self
                                    .store
                                    .get(id)
                                    .is_some_and(|e| d.engine.chain_on_disk(e))))
                });
            if can_immediate_spill && let Some(disk) = self.disk.as_mut() {
                match disk
                    .engine
                    .stage(&mut self.store, id, MakeRoom::Evict, false, ())
                {
                    Staged::Started => {
                        self.clear_upgrade_tracking(id);
                        self.sync_marks(coordinator);
                        self.sync_host_budget();
                        return ReclaimOutcome::Spilled;
                    }
                    Staged::Busy => {}
                    Staged::Refused => {
                        disk.counters.offload_failures += 1;
                    }
                }
            }
            if let Some(in_flight) = self.in_flight_disk_upgrade.take_if(|u| u.id == id)
                && in_flight.old_copy.landed
                && let Some(disk) = self.disk.as_ref()
            {
                let tier = Arc::clone(&disk.tier);
                let key = in_flight.old_copy.key;
                let _ = tier.while_held(|| {
                    tier.manager.remove(&key);
                });
            }
            if let Some(disk) = self.disk.as_mut() {
                disk.engine.cancel_pending_replacement(id);
                if disk.chain.as_ref().is_some_and(|c| c.id == id) {
                    disk.chain = None;
                }
                if let Some(copy) = disk_copy
                    && copy.landed
                {
                    let tier = Arc::clone(&disk.tier);
                    let key = copy.key;
                    let _ = tier.while_held(|| {
                        tier.manager.remove(&key);
                    });
                }
            }
            self.seq_checkpoints.retain(|_, v| *v != id);
            self.clear_window_tracking(id);
            self.clear_upgrade_tracking(id);
            self.prompt_heads.remove(&id);
            self.store.remove(id);
            self.sync_marks(coordinator);
            self.sync_host_budget();
            return ReclaimOutcome::Erased;
        }

        if has_ram && let Some(copy) = disk_copy {
            if copy.landed && copy.chain_owed {
                if disk_writable {
                    self.demote_ram_on_durable.insert(id);
                    return ReclaimOutcome::Pending;
                }
                if let Some(disk) = self.disk.as_mut() {
                    if disk.chain.as_ref().is_some_and(|c| c.id == id) {
                        disk.chain = None;
                    }
                    disk.tier.manager.remove(&copy.key);
                }
                self.store.set_disk(id, None);
                self.pending_disk_upgrades.remove(&id);
                self.recent_failed_upgrades.remove(&id);
            } else if copy.landed && !copy.chain_owed && !disk_restorable {
                if let Some(disk) = self.disk.as_ref() {
                    disk.tier.manager.remove(&copy.key);
                }
                self.store.set_disk(id, None);
                match self.pending_disk_upgrades.get(&id) {
                    Some(PendingDiskUpgrade::InPlace { .. }) => {
                        if disk_writable {
                            self.pending_disk_upgrades.insert(
                                id,
                                PendingDiskUpgrade::Repair {
                                    retry_after: Instant::now(),
                                },
                            );
                        } else {
                            self.pending_disk_upgrades.remove(&id);
                        }
                    }
                    Some(PendingDiskUpgrade::LabelPromote { .. }) => {
                        // Old SSD copy was gone; drop `LabelPromote` so patient reclaim spills
                        // fresh from RAM with `checkpoint: false` below.
                        self.pending_disk_upgrades.remove(&id);
                    }
                    Some(PendingDiskUpgrade::Repair { .. }) | None => {}
                }
                self.recent_failed_upgrades.remove(&id);
            }
        }

        // Under patient reclaim, only return `Pending` when concrete I/O is actually in flight
        // (an active writer job, parked restore holding the staging buffer, or a newly started
        // `stage_entry` write). Backed-off entries or refused repairs with `!disk.writing()` must
        // NOT stall Governor claims waiting on a 10-second backoff timer — erase them immediately.
        let disk_writing = self.disk.as_ref().is_some_and(|d| d.writing());
        if has_ram
            && disk_writable
            && !disk_writing
            && self.store.get(id).is_some_and(|e| e.disk().is_none())
        {
            let now = Instant::now();
            let backed_off = self
                .spill_backoff
                .get(&id)
                .is_some_and(|&retry_after| now < retry_after)
                || self
                    .pending_disk_upgrades
                    .get(&id)
                    .is_some_and(|pending| now < pending.retry_after());
            if backed_off {
                self.erase_reclaimed_entry(coordinator, id);
                return ReclaimOutcome::Erased;
            }
            if matches!(
                self.pending_disk_upgrades.get(&id),
                Some(PendingDiskUpgrade::Repair { .. })
            ) {
                if self.disk.as_ref().is_some_and(|d| d.has_read_waiters()) {
                    return ReclaimOutcome::Pending;
                }
                if self.stage_entry(coordinator, id, MakeRoom::Evict, true) {
                    self.demote_ram_on_durable.insert(id);
                    return ReclaimOutcome::Pending;
                }
                self.erase_reclaimed_entry(coordinator, id);
                return ReclaimOutcome::Erased;
            }
        }

        if disk_writing
            && has_ram
            && self.store.get(id).is_some_and(|e| e.disk().is_none())
            && self
                .disk
                .as_ref()
                .is_some_and(|d| d.engine.reclaim_writes(&self.store, id))
        {
            return ReclaimOutcome::Pending;
        }

        let step = {
            let Some(disk) = self.disk.as_mut() else {
                return ReclaimOutcome::Erased;
            };
            let step = disk.engine.reclaim(&mut self.store, id, ());
            if step.encode_or_enqueue_failed {
                disk.counters.offload_failures += 1;
            }
            step
        };
        if step.outcome == Reclaimed::RamDropped {
            self.demote_ram_on_durable.remove(&id);
            match self.pending_disk_upgrades.remove(&id) {
                Some(PendingDiskUpgrade::InPlace { promote_label, .. }) => {
                    self.recent_failed_upgrades.remove(&id);
                    if has_dw_span {
                        self.entries_missing_draft_window.insert(id);
                    }
                    if promote_label
                        && self
                            .disk
                            .as_ref()
                            .is_some_and(|d| d.tier.persistent && d.writable())
                        && self.store.get(id).is_some_and(|e| !e.checkpoint())
                    {
                        self.pending_disk_upgrades.insert(
                            id,
                            PendingDiskUpgrade::LabelPromote {
                                retry_after: Instant::now(),
                            },
                        );
                    }
                }
                Some(PendingDiskUpgrade::LabelPromote { retry_after }) => {
                    self.pending_disk_upgrades
                        .insert(id, PendingDiskUpgrade::LabelPromote { retry_after });
                }
                Some(PendingDiskUpgrade::Repair { .. }) | None => {}
            }
        }
        if step.outcome == Reclaimed::Written {
            self.clear_upgrade_tracking(id);
        }
        if self.store.get(id).is_none() {
            self.seq_checkpoints.retain(|_, v| *v != id);
            self.clear_window_tracking(id);
            self.clear_upgrade_tracking(id);
            self.prompt_heads.remove(&id);
        }
        if step.resync {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
        self.sync_host_budget();
        match step.outcome {
            Reclaimed::Written => ReclaimOutcome::Spilled,
            Reclaimed::RamDropped => ReclaimOutcome::RamDropped,
            Reclaimed::Pending => ReclaimOutcome::Pending,
            Reclaimed::Erased | Reclaimed::Nothing => ReclaimOutcome::Erased,
        }
    }

    /// Persist `id`'s RAM copy and Global KV chain via shared [`StateDiskEngine::persist`].
    /// When `head == true`, persists even after deeper ordinary turns supersede `id`.
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn persist_entry(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
        head: bool,
    ) -> PersistStatus {
        self.persist_entry_inner(coordinator, id, head, false, &mut None)
    }

    /// Persist `id`'s RAM copy and Global KV chain while drawing from a shared
    /// per-tick KV block capture budget (`chain_budget`).
    pub fn persist_entry_with_chain_cap(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
        head: bool,
        chain_budget: &mut Option<usize>,
    ) -> PersistStatus {
        self.persist_entry_inner(coordinator, id, head, false, chain_budget)
    }

    fn persist_entry_inner(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
        head: bool,
        force: bool,
        chain_budget: &mut Option<usize>,
    ) -> PersistStatus {
        // Queued or in-flight SSD upgrades/repairs are owned by `drive_pending_disk_upgrades_inner`
        // (which holds `ColdKeyHold` + rollback fallbacks via `stage_entry`).
        if self.pending_disk_upgrades.contains_key(&id)
            || self
                .in_flight_disk_upgrade
                .as_ref()
                .is_some_and(|u| u.id == id)
        {
            return PersistStatus::Unneeded;
        }
        if !force
            && self
                .spill_backoff
                .get(&id)
                .is_some_and(|&retry_after| Instant::now() < retry_after)
        {
            return PersistStatus::Busy;
        }
        if self
            .disk
            .as_ref()
            .is_some_and(|d| d.pending_relabel.is_some())
            && self.store.get(id).is_some_and(|e| e.disk().is_none())
        {
            let needed = if head {
                self.store.get(id).is_some_and(|e| !e.checkpoint())
            } else {
                crate::disk_tier::state_disk::newest_point(&self.store, id)
            };
            let fits = needed
                && self.disk.as_ref().is_some_and(|d| {
                    d.writable()
                        && self
                            .store
                            .get(id)
                            .is_some_and(|e| d.engine.point_fits(e, d.engine.persist_room()))
                });
            if fits {
                return PersistStatus::Busy;
            }
        }
        let kv = KvPoolHandle::from_adapter(coordinator.full_adapter());
        let step = {
            let Some(disk) = self.disk.as_mut() else {
                return PersistStatus::Refused;
            };
            let step = disk.engine.persist_with_chain_cap(
                &mut self.store,
                Some(&kv),
                id,
                head,
                (),
                *chain_budget,
            );
            if let Some(remaining) = chain_budget.as_mut() {
                *remaining = remaining.saturating_sub(step.chain_enqueued);
            }
            disk.counters.invalidations += step.invalidations;
            disk.counters.offload_failures += step.offload_failures;
            step
        };
        let direct_reconciled = self.reconcile_pending_direct_publishes();
        if step.staged {
            self.spill_backoff.remove(&id);
            self.recent_failed_spills.remove(&id);
        }
        if step.resync || direct_reconciled {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
        if step.status == PersistStatus::Refused
            && self
                .store
                .get(id)
                .is_some_and(|e| !e.checkpoint() && e.ram().is_some() && e.disk().is_none())
        {
            let retryable = self.is_retryable_ordinary_wb(coordinator, id);
            if retryable {
                self.spill_backoff.insert(id, upgrade_retry_after());
                self.recent_failed_spills.insert(id);
                if !force {
                    // Transient headroom refusal on background `WriteBehind::step`: keep the
                    // point queued in `WriteBehind` behind `spill_backoff` instead of dropping it.
                    return PersistStatus::Busy;
                }
            } else if self.disk.as_ref().is_some_and(|d| {
                self.store
                    .get(id)
                    .is_some_and(|e| d.entry_fits_tier_limit(e))
            }) {
                // Entry fits the tier limit but cannot persist (e.g. lost KV chain or unwritable
                // disk): record as failed so `flush_to_disk` surfaces `false`.
                self.recent_failed_spills.insert(id);
            }
        }
        step.status
    }

    /// Reconcile deferred direct-to-SSD publications (`capture_boundary_to_disk`) once BOTH their
    /// state blob AND their entire Global KV chain are verified durable (or once they fail / are
    /// upgraded to RAM):
    /// - **Case A (Entry gone — blob write failed, KV `chain_step` failed / invalidated, evicted
    ///   while `chain_owed`, or retired as unwritable)**: do NOT increment publication counters,
    ///   preserve `retire_prev_cp` intact (restoring `seq_checkpoints[seq_id]` to it if still
    ///   pointing at the failed `id`, and handing `retire_prev_cp` forward if a newer pending
    ///   direct publish referenced `id`), increment `self.publication_refusals`, and drop `pending`.
    /// - **Case B (Durable — `disk.landed && !disk.chain_owed`, OR upgraded to RAM)**:
    ///   increment `disk_state_publications` when `disk_durable`, increment `checkpoints_published`
    ///   / `ordinary_published` when `!has_ram` (avoiding double-counting when RAM upgrade already
    ///   counted it), safely retire `retire_prev_cp` if still an unpinned, non-in-flight
    ///   `Checkpoint` not referenced by any remaining pending direct publish, and drop `pending`.
    /// - **Case C (Still `!landed || chain_owed` and disk-only)**: keep `pending` tracked and
    ///   keep `retire_prev_cp` alive!
    fn reconcile_pending_direct_publishes(&mut self) -> bool {
        let Some(pending_list) = self
            .disk
            .as_mut()
            .filter(|d| !d.pending_direct_publishes.is_empty())
            .map(|d| std::mem::take(&mut d.pending_direct_publishes))
        else {
            return false;
        };

        let mut pending_queue = VecDeque::from(pending_list);
        let mut remaining: Vec<PendingDirectPublish> = Vec::with_capacity(pending_queue.len());
        let mut to_retire: Vec<EntryId> = Vec::new();
        let mut lost_disk_ids: Vec<EntryId> = Vec::new();
        let mut verified_holds: Vec<ColdKeyHold> = Vec::new();
        let mut changed = false;

        while let Some(mut pending) = pending_queue.pop_front() {
            let (entry_missing_or_empty, has_ram, claimed_disk_durable) =
                match self.store.get(pending.id) {
                    None => (true, false, false),
                    Some(entry) => {
                        let has_ram = entry.ram().is_some();
                        let disk_copy = entry.disk().copied();
                        let claimed_disk_durable =
                            disk_copy.is_some_and(|c| c.landed && !c.chain_owed);
                        (
                            !has_ram && disk_copy.is_none(),
                            has_ram,
                            claimed_disk_durable,
                        )
                    }
                };
            // Verify claimed-landed SSD durability (`landed && !chain_owed`) under a
            // `ColdKeyHold` before treating the publish as Case B durable or retiring `prev_cp`.
            // If a disk-only entry already lost its blob or a KV block on SSD, route it to Case A
            // (preserving `prev_cp`, rolling back `seq_checkpoints`, never trapping it in Case C).
            let verified_hold = if claimed_disk_durable {
                self.disk
                    .as_ref()
                    .and_then(|d| hold_and_verify_disk_entry_durable(&self.store, d, pending.id))
            } else {
                None
            };
            let disk_durable = verified_hold.is_some();
            let stale_disk_only = !has_ram && claimed_disk_durable && !disk_durable;
            let failed_or_lost = entry_missing_or_empty || stale_disk_only;

            if failed_or_lost {
                // Case A: failed or lost SSD backing before becoming verified durable.
                changed = true;
                if stale_disk_only && !lost_disk_ids.contains(&pending.id) {
                    lost_disk_ids.push(pending.id);
                }
                if pending.count_publication {
                    self.publication_refusals = self.publication_refusals.saturating_add(1);
                    self.unreported_direct_failures
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if self.seq_checkpoints.get(&pending.seq_id) == Some(&pending.id) {
                    if let Some(prev_cp) = pending.retire_prev_cp
                        && self.store.get(prev_cp).is_some_and(Entry::checkpoint)
                    {
                        self.seq_checkpoints.insert(pending.seq_id, prev_cp);
                    } else {
                        self.seq_checkpoints.remove(&pending.seq_id);
                    }
                }
                let other_seqs_for_id: Vec<SeqId> = remaining
                    .iter()
                    .chain(pending_queue.iter())
                    .filter(|p| p.id == pending.id)
                    .map(|p| p.seq_id)
                    .collect();
                let more_pending_with_protect = pending_queue
                    .iter()
                    .any(|p| p.id == pending.id && p.protect_prev_cp.is_some());
                let mut forwarded_hold = pending._prev_hold.take();
                for other in remaining.iter_mut().chain(pending_queue.iter_mut()) {
                    if other.seq_id == pending.seq_id {
                        if other.retire_prev_cp == Some(pending.id) {
                            other.retire_prev_cp =
                                pending.retire_prev_cp.filter(|&p| p != other.id);
                        }
                        if other.protect_prev_cp == Some(pending.id) {
                            let forwarded_protect =
                                pending.protect_prev_cp.filter(|&p| p != other.id);
                            other.protect_prev_cp = forwarded_protect;
                            other._prev_hold = match forwarded_protect {
                                Some(prev_id) => forwarded_hold.take().or_else(|| {
                                    self.disk
                                        .as_ref()
                                        .and_then(|d| hold_disk_entry_keys(&self.store, d, prev_id))
                                }),
                                None => None,
                            };
                        }
                    } else if other.retire_prev_cp != Some(pending.id)
                        && other.protect_prev_cp == Some(pending.id)
                        && !other_seqs_for_id.contains(&other.seq_id)
                        && (pending.protect_prev_cp.is_some() || !more_pending_with_protect)
                    {
                        let forwarded_protect = pending.protect_prev_cp.filter(|&p| p != other.id);
                        other.protect_prev_cp = forwarded_protect;
                        other._prev_hold = match forwarded_protect {
                            Some(prev_id) => forwarded_hold.take().or_else(|| {
                                self.disk
                                    .as_ref()
                                    .and_then(|d| hold_disk_entry_keys(&self.store, d, prev_id))
                            }),
                            None => None,
                        };
                    }
                }
                drop(forwarded_hold);
            } else if disk_durable || has_ram {
                // Case B: verified durably backed on SSD (both state blob AND full KV chain under
                // `ColdKeyHold`) or upgraded to RAM.
                changed = true;
                if let Some(hold) = verified_hold {
                    verified_holds.push(hold);
                }
                if pending.count_publication {
                    if disk_durable && let Some(disk) = self.disk.as_mut() {
                        disk.counters.disk_state_publications += 1;
                    }
                    if !has_ram {
                        if pending.is_checkpoint {
                            self.checkpoints_published += 1;
                        } else {
                            self.ordinary_published += 1;
                        }
                    }
                }
                if let Some(prev_cp) = pending.retire_prev_cp
                    && prev_cp != pending.id
                {
                    if self.seq_checkpoints.get(&pending.seq_id) == Some(&prev_cp) {
                        self.seq_checkpoints.remove(&pending.seq_id);
                    }
                    to_retire.push(prev_cp);
                }
                // Release `_prev_hold` before `self.retire_entry(prev_cp)` unlinks `prev_cp`'s blob
                // (or simply unpin `protect_prev_cp` when `keep_prev_checkpoint: true`).
                drop(pending._prev_hold.take());
            } else {
                // Case C: still `!landed || chain_owed` -> keep waiting and preserve
                // `protect_prev_cp` / `retire_prev_cp` along with `_prev_hold`.
                remaining.push(pending);
            }
        }

        if let Some(disk) = self.disk.as_mut() {
            disk.pending_direct_publishes = remaining;
        }

        for prev_cp in to_retire {
            let can_retire = !self.is_protected_by_pending_direct_publish(prev_cp)
                && self
                    .store
                    .get(prev_cp)
                    .is_some_and(|e| e.checkpoint() && !self.store.in_use(e.mark()))
                && self
                    .disk
                    .as_ref()
                    .is_none_or(|d| d.pending_write_id() != Some(prev_cp));
            if can_retire {
                self.retire_entry(prev_cp);
            }
        }
        drop(verified_holds);
        for lost_id in lost_disk_ids {
            self.invalidate_stale_disk_only_entry(lost_id);
        }

        changed
    }

    /// Poll completed SSD writes & LRU evictions from `ColdCacheManager`.
    pub fn poll_offload(&mut self, coordinator: &Inkling2KVCacheCoordinator) -> bool {
        let (pending_before, chain_before) = self.disk.as_ref().map_or((None, None), |d| {
            (d.pending_write_id(), d.chain.as_ref().map(|c| c.id))
        });
        let repairs_with_disk_before: Vec<EntryId> = self
            .pending_disk_upgrades
            .iter()
            .filter_map(|(&id, kind)| {
                (kind.is_repair() && self.store.get(id).is_some_and(|e| e.disk().is_some()))
                    .then_some(id)
            })
            .collect();
        let ordinary_owed_before = self.ordinary_chain_owed_ids();
        let (out, relabel_out) = {
            let Some(disk) = self.disk.as_mut() else {
                return false;
            };
            let out = disk.engine.poll_offload(&mut self.store);
            let relabel_out = disk.poll_relabel(&mut self.store);
            disk.counters.offloads += out.state_landed_ok + relabel_out.landed_ok;
            disk.counters.offload_failures += out.offload_failures + relabel_out.failures;
            (out, relabel_out)
        };
        let state_failed_id = out.state_failed_id.or(relabel_out.failed_id);
        let direct_reconciled = self.reconcile_pending_direct_publishes();
        let mut failed_ids = self.reconcile_spill_outcome(
            coordinator,
            pending_before,
            chain_before,
            state_failed_id,
            &[out.chain_failed_id],
            &ordinary_owed_before,
        );
        let failed_upgrade = self.reconcile_in_flight_disk_upgrade(state_failed_id);
        if let Some(uid) = failed_upgrade
            && !failed_ids.contains(&uid)
        {
            failed_ids.push(uid);
        }
        self.reconcile_completed_disk_repairs();
        let retry = upgrade_retry_after();
        for id in repairs_with_disk_before {
            if !failed_ids.contains(&id)
                && matches!(
                    self.pending_disk_upgrades.get(&id),
                    Some(PendingDiskUpgrade::Repair { .. })
                )
                && self.store.get(id).is_some_and(|e| e.disk().is_none())
            {
                self.mark_repair_failed(id, retry);
                failed_ids.push(id);
            }
        }
        let retired = self.retire_unwritable_incomplete_disk_copies();
        if retired {
            self.reconcile_completed_disk_repairs();
        }
        let demoted = self.demote_requested_ram();
        let any_landed = out.landed || relabel_out.landed;
        let any_resync = out.resync || relabel_out.resync;
        let progressed = any_landed
            || any_resync
            || direct_reconciled
            || failed_upgrade.is_some()
            || retired
            || demoted;
        if progressed {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
        if any_landed {
            self.trim_ram_to_cap_inner(coordinator, None, &failed_ids);
        }
        self.sync_host_budget();
        progressed
    }

    /// Advance persistence of 8-layer Global KV blocks owed by disk-backed states.
    pub fn chain_step(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        deadline: Instant,
    ) -> bool {
        if self.disk.as_ref().is_some_and(|d| d.tier.is_closed()) {
            let retired = self.retire_unwritable_incomplete_disk_copies();
            let direct_reconciled = self.reconcile_pending_direct_publishes();
            if retired || direct_reconciled {
                self.prune_entry_tracking();
                self.sync_marks(coordinator);
                return true;
            }
            return false;
        }
        let chain_before = self
            .disk
            .as_ref()
            .and_then(|d| d.chain.as_ref().map(|c| c.id));
        let out = {
            let Some(disk) = self.disk.as_mut() else {
                return false;
            };
            let kv = KvPoolHandle::from_adapter(coordinator.full_adapter());
            let out = disk.engine.chain_step(&mut self.store, &kv, deadline);
            disk.counters.invalidations += out.invalidations;
            disk.counters.offload_failures += out.offload_failures;
            out
        };
        let direct_reconciled = self.reconcile_pending_direct_publishes();
        let failed_ids = if out.step.failed {
            self.reconcile_spill_outcome(
                coordinator,
                None,
                chain_before,
                None,
                &[out.failed_id],
                &[],
            )
        } else {
            Vec::new()
        };
        let retired = self.retire_unwritable_incomplete_disk_copies();
        let mut demoted = false;
        if out.step.landed_all || retired {
            self.reconcile_completed_disk_repairs();
            demoted = self.demote_requested_ram();
        }
        if out.step.failed || out.step.landed_all || direct_reconciled || retired || demoted {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
        }
        if out.step.landed_all || retired {
            self.trim_ram_to_cap_inner(coordinator, None, &failed_ids);
        }
        self.sync_host_budget();
        out.step.enqueued > 0
            || out.step.landed_all
            || out.step.failed
            || direct_reconciled
            || retired
            || demoted
    }

    /// Whether `id` is currently waiting out a recent transient spill backoff.
    pub fn is_spill_backed_off(&self, id: EntryId, now: Instant) -> bool {
        self.spill_backoff
            .get(&id)
            .is_some_and(|&retry_after| now < retry_after)
    }

    /// Whether `drive_pending_disk_upgrades_inner` has at least one eligible upgrade/repair/promote
    /// ready to start right now (respecting `retry_after` and `spill_backoff`).
    pub fn has_ready_pending_disk_upgrade(&self, now: Instant) -> bool {
        let Some(d) = self.disk.as_ref() else {
            return false;
        };
        if !d.writable()
            || d.writing()
            || d.has_read_waiters()
            || self.pending_disk_upgrades.is_empty()
        {
            return false;
        }
        let persistent = d.tier.persistent;
        self.pending_disk_upgrades.iter().any(|(&id, &kind)| {
            let Some(entry) = self.store.get(id) else {
                return false;
            };
            match kind {
                PendingDiskUpgrade::InPlace { .. } => {
                    if entry.ram().is_none() {
                        return false;
                    }
                }
                PendingDiskUpgrade::Repair { .. } => {
                    if entry.ram().is_none() || entry.disk().is_some() {
                        return false;
                    }
                }
                PendingDiskUpgrade::LabelPromote { .. } => {
                    if !persistent || entry.checkpoint() {
                        return false;
                    }
                    let Some(copy) = entry.disk() else {
                        return false;
                    };
                    if !copy.landed || copy.chain_owed {
                        return false;
                    }
                }
            }
            now >= kind.retry_after() && !self.is_spill_backed_off(id, now)
        })
    }

    /// Drive queued SSD upgrades/repairs (`PendingDiskUpgrade::InPlace` and `Repair`) whose
    /// backoff has elapsed (or unconditionally when `force == true`).
    ///
    /// Unlike ordinary `WriteBehind` (driven by the governor-clocked `scheduler.rs` loop via
    /// `WriteBehind::step`), upgrades and repairs run even on temporary tiers below `ram_cap`
    /// without triggering ordinary copy-ahead, and use `stage_entry`'s `ColdKeyHold` + rollback
    /// machinery to preserve durable SSD fallbacks.
    fn drive_pending_disk_upgrades_inner(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        force: bool,
        skip: Option<&mut HashSet<EntryId>>,
    ) -> bool {
        let (writable, writing, persistent, has_waiters) = match self.disk.as_ref() {
            Some(d) => (
                d.writable(),
                d.writing(),
                d.tier.persistent,
                d.has_read_waiters(),
            ),
            None => return false,
        };
        if !writable || writing || (!force && has_waiters) || self.pending_disk_upgrades.is_empty()
        {
            return false;
        }
        let now = Instant::now();
        let skip_ref = skip.as_deref();
        let candidate = self
            .pending_disk_upgrades
            .iter()
            .filter_map(|(&id, &kind)| {
                let entry = self.store.get(id)?;
                match kind {
                    PendingDiskUpgrade::InPlace { .. } => {
                        entry.ram()?;
                    }
                    PendingDiskUpgrade::Repair { .. } => {
                        entry.ram()?;
                        if entry.disk().is_some() {
                            return None;
                        }
                    }
                    PendingDiskUpgrade::LabelPromote { .. } => {
                        if !persistent || entry.checkpoint() {
                            return None;
                        }
                        let copy = entry.disk()?;
                        if !copy.landed || copy.chain_owed {
                            return None;
                        }
                    }
                }
                if !force {
                    if now < kind.retry_after() {
                        return None;
                    }
                    if self
                        .spill_backoff
                        .get(&id)
                        .is_some_and(|&retry_after| now < retry_after)
                    {
                        return None;
                    }
                }
                if skip_ref.is_some_and(|s| s.contains(&id)) {
                    return None;
                }
                Some((entry.last_used(), id))
            })
            .min()
            .map(|(_, id)| id);
        let Some(id) = candidate else {
            return false;
        };
        let room = if persistent {
            MakeRoom::Evict
        } else {
            MakeRoom::Refuse
        };
        // Always keep RAM warm until both the state blob AND its complete Global KV chain
        // have landed on SSD; `trim_ram_to_cap` drops RAM once `entry_disk_restorable` is true.
        let staged = self.stage_entry(coordinator, id, room, true);
        if !staged
            && self.pending_disk_upgrades.contains_key(&id)
            && let Some(s) = skip
        {
            s.insert(id);
        }
        staged
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn drive_pending_disk_upgrades(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        force: bool,
    ) -> bool {
        self.drive_pending_disk_upgrades_inner(coordinator, force, None)
    }

    /// One engine tick of the StateDisk tier (polls landings, advances owed chains, reconciles
    /// upgrades/repairs, requested RAM demotions & unwritable copies, drives queued SSD upgrades,
    /// and enforces `ram_cap`).
    ///
    /// Governor-clocked `WriteBehind::step`, `monitor::set_next_wakeup`, `publish_landing_pages`,
    /// and `signal_progress` are driven by [`super::model::Inkling2Inner::tick_state_disk`].
    pub fn tick(&mut self, coordinator: &Inkling2KVCacheCoordinator, tick: Tick) -> bool {
        self.tick_with_chain_cap(coordinator, tick, &mut None)
    }

    pub fn tick_with_chain_cap(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        tick: Tick,
        chain_budget: &mut Option<usize>,
    ) -> bool {
        let kv = KvPoolHandle::from_adapter(coordinator.full_adapter());
        let (pending_before, chain_before) = self.disk.as_ref().map_or((None, None), |d| {
            (d.pending_write_id(), d.chain.as_ref().map(|c| c.id))
        });
        let repairs_with_disk_before: Vec<EntryId> = self
            .pending_disk_upgrades
            .iter()
            .filter_map(|(&id, kind)| {
                (kind.is_repair() && self.store.get(id).is_some_and(|e| e.disk().is_some()))
                    .then_some(id)
            })
            .collect();
        let ordinary_owed_before = self.ordinary_chain_owed_ids();
        let (out, relabel_out) = {
            let Some(disk) = self.disk.as_mut() else {
                return false;
            };
            let kv_ref = (!disk.tier.is_closed()).then_some(&kv);
            let out = disk
                .engine
                .tick_with_chain_cap(&mut self.store, kv_ref, tick, *chain_budget);
            if let Some(remaining) = chain_budget.as_mut() {
                *remaining = remaining.saturating_sub(out.chain_enqueued);
            }
            let relabel_out = disk.poll_relabel(&mut self.store);
            disk.counters.offloads += out.state_landed_ok + relabel_out.landed_ok;
            disk.counters.invalidations += out.invalidations;
            disk.counters.offload_failures += out.offload_failures + relabel_out.failures;
            (out, relabel_out)
        };
        let state_failed_id = out.state_failed_id.or(relabel_out.failed_id);
        let direct_reconciled = self.reconcile_pending_direct_publishes();
        let mut failed_ids = self.reconcile_spill_outcome(
            coordinator,
            pending_before,
            chain_before,
            state_failed_id,
            &out.chain_failed_ids,
            &ordinary_owed_before,
        );
        let failed_upgrade = self.reconcile_in_flight_disk_upgrade(state_failed_id);
        if let Some(uid) = failed_upgrade
            && !failed_ids.contains(&uid)
        {
            failed_ids.push(uid);
        }
        self.reconcile_completed_disk_repairs();
        let retry = upgrade_retry_after();
        for id in repairs_with_disk_before {
            if !failed_ids.contains(&id)
                && matches!(
                    self.pending_disk_upgrades.get(&id),
                    Some(PendingDiskUpgrade::Repair { .. })
                )
                && self.store.get(id).is_some_and(|e| e.disk().is_none())
            {
                self.mark_repair_failed(id, retry);
                failed_ids.push(id);
            }
        }
        let retired = self.retire_unwritable_incomplete_disk_copies();
        if retired {
            self.reconcile_completed_disk_repairs();
        }
        let demoted = self.demote_requested_ram();
        let any_progressed = out.progressed || relabel_out.landed;
        let any_resync = out.resync || relabel_out.resync;
        let state_landed_ok = out.state_landed_ok + relabel_out.landed_ok;
        let mut progressed = any_progressed
            || any_resync
            || direct_reconciled
            || failed_upgrade.is_some()
            || retired
            || demoted;
        if any_resync || direct_reconciled || failed_upgrade.is_some() || retired || demoted {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
        if state_landed_ok > 0 || any_progressed || self.ram_len() > self.ram_cap {
            self.trim_ram_to_cap_inner(coordinator, None, &failed_ids);
        }
        if matches!(tick, Tick::Full { .. }) {
            let mut tick_skip: HashSet<EntryId> = failed_ids.into_iter().collect();
            let skip_opt = (!tick_skip.is_empty()).then_some(&mut tick_skip);
            progressed |= self.drive_pending_disk_upgrades_inner(coordinator, false, skip_opt);
            progressed |= self.poll_offload(coordinator);
        }
        self.sync_host_budget();
        progressed
    }

    /// Synchronously flush all waiting `WriteBehind` points, pending SSD upgrades/repairs, & owed
    /// Global KV chains to SSD until `deadline` (used by `close_cache`, `Drop`, and restart tests).
    pub fn flush_to_disk(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        deadline: Instant,
    ) -> bool {
        self.reconcile_completed_disk_repairs();

        let has_pending_upgrades = |this: &Self, skipped: &HashSet<EntryId>| {
            let persistent_writable = this
                .disk
                .as_ref()
                .is_some_and(|d| d.tier.persistent && d.writable());
            this.pending_disk_upgrades.iter().any(|(&id, kind)| {
                !skipped.contains(&id)
                    && this.store.get(id).is_some_and(|e| match kind {
                        PendingDiskUpgrade::InPlace { .. } => e.ram().is_some(),
                        PendingDiskUpgrade::Repair { .. } => {
                            e.ram().is_some() && e.disk().is_none()
                        }
                        PendingDiskUpgrade::LabelPromote { .. } => {
                            persistent_writable
                                && !e.checkpoint()
                                && e.disk().is_some_and(|c| c.landed && !c.chain_owed)
                        }
                    })
            })
        };
        let has_work = |this: &Self, skipped: &HashSet<EntryId>| {
            let has_pending_write = this.disk.as_ref().is_some_and(|d| d.writing());
            let has_pending_discard = this
                .disk
                .as_ref()
                .is_some_and(|d| d.engine.has_pending_discard_cleanups());
            let has_owed_chain = this
                .store
                .entries()
                .any(|e| e.disk().is_some_and(|c| c.chain_owed));
            let has_waiting_wb = this
                .disk
                .as_ref()
                .is_some_and(|d| d.writable() && d.write_behind.snapshot().waiting > 0);
            has_pending_write
                || has_pending_discard
                || has_owed_chain
                || has_waiting_wb
                || has_pending_upgrades(this, skipped)
        };
        let finalize_and_check =
            |this: &mut Self, failed: &HashSet<EntryId>, retryable_wb: &[(EntryId, u32, bool)]| {
                if !retryable_wb.is_empty()
                    && let Some(disk) = this.disk.as_mut()
                {
                    let writable = disk.writable();
                    let persistent = disk.tier.persistent;
                    for &(id, depth, head) in retryable_wb {
                        disk.write_behind.record_published(
                            &this.store,
                            writable,
                            persistent,
                            id,
                            depth,
                            0.0,
                            head,
                        );
                    }
                }
                let has_pending_write = this.disk.as_ref().is_some_and(|d| d.writing());
                let has_pending_discard = this
                    .disk
                    .as_ref()
                    .is_some_and(|d| d.engine.has_pending_discard_cleanups());
                let has_exhausted_discard = this
                    .disk
                    .as_ref()
                    .is_some_and(|d| d.engine.has_exhausted_discard_cleanups());
                let has_owed_chain = this
                    .store
                    .entries()
                    .any(|e| e.disk().is_some_and(|c| c.chain_owed));
                let has_waiting_wb = this
                    .disk
                    .as_ref()
                    .is_some_and(|d| d.write_behind.snapshot().waiting > 0);
                let disk_writable = this.disk.as_ref().is_none_or(|d| d.writable());
                disk_writable
                    && failed.is_empty()
                    && !has_pending_write
                    && !has_pending_discard
                    && !has_exhausted_discard
                    && !has_owed_chain
                    && !has_waiting_wb
                    && this.pending_disk_upgrades.is_empty()
                    && this.in_flight_disk_upgrade.is_none()
            };

        // Clear stale failure markers from earlier passes so retryable entries get a fresh
        // attempt once space has recovered, while preserving unrecoverable invalidations in
        // `failed_entries` so `flush_to_disk` never falsely returns `true`.
        self.recent_failed_upgrades.clear();
        self.recent_failed_spills.clear();
        self.poll_offload(coordinator);
        self.recent_failed_upgrades.clear();
        let mut failed_entries: HashSet<EntryId> = HashSet::new();
        let recent_spills: Vec<EntryId> = self.recent_failed_spills.drain().collect();
        for id in recent_spills {
            if !self.is_retryable_ordinary_wb(coordinator, id) {
                failed_entries.insert(id);
            }
        }
        let mut skipped_upgrades: HashSet<EntryId> = failed_entries.clone();
        let mut retryable_wb_refusals: Vec<(EntryId, u32, bool)> = Vec::new();
        loop {
            self.poll_offload(coordinator);
            for id in self
                .recent_failed_upgrades
                .drain()
                .chain(self.recent_failed_spills.drain())
            {
                failed_entries.insert(id);
                skipped_upgrades.insert(id);
            }
            if !has_work(self, &skipped_upgrades) {
                return finalize_and_check(self, &failed_entries, &retryable_wb_refusals);
            }
            if Instant::now() >= deadline {
                return finalize_and_check(self, &failed_entries, &retryable_wb_refusals);
            }
            let (writable, writing, has_pending_discard) =
                self.disk.as_ref().map_or((false, false, false), |d| {
                    (
                        d.writable(),
                        d.writing(),
                        d.engine.has_pending_discard_cleanups(),
                    )
                });
            if !writable && !writing && !has_pending_discard {
                return finalize_and_check(self, &failed_entries, &retryable_wb_refusals);
            }
            let wb_waiting_before = self
                .disk
                .as_ref()
                .map_or(0, |d| d.write_behind.snapshot().waiting);
            let skipped_before = skipped_upgrades.len();
            let offloads_before = self.disk.as_ref().map_or(0, |d| d.counters.offloads);
            let staged_upgrade = self.drive_pending_disk_upgrades_inner(
                coordinator,
                true,
                Some(&mut skipped_upgrades),
            );
            if let Some(disk) = self.disk.as_mut()
                && disk.writable()
            {
                let mut behind = std::mem::take(&mut disk.write_behind);
                let _ = behind.flush(self, |store, id, head| {
                    let effective_head = head || store.is_prompt_head(id);
                    if failed_entries.contains(&id) {
                        if store.is_retryable_ordinary_wb(coordinator, id)
                            && let Some(depth) = store
                                .store
                                .get(id)
                                .and_then(|e| u32::try_from(e.depth()).ok())
                        {
                            retryable_wb_refusals.push((id, depth, effective_head));
                        }
                        return PersistStatus::Refused;
                    }
                    let status =
                        store.persist_entry_inner(coordinator, id, effective_head, true, &mut None);
                    if status == PersistStatus::Refused
                        && store.is_retryable_ordinary_wb(coordinator, id)
                        && let Some(depth) = store
                            .store
                            .get(id)
                            .and_then(|e| u32::try_from(e.depth()).ok())
                    {
                        failed_entries.insert(id);
                        retryable_wb_refusals.push((id, depth, effective_head));
                    }
                    status
                });
                if let Some(disk) = self.disk.as_mut() {
                    disk.write_behind = behind;
                }
            }
            let chained = self.chain_step(coordinator, deadline);
            let polled = self.poll_offload(coordinator);
            for id in self
                .recent_failed_upgrades
                .drain()
                .chain(self.recent_failed_spills.drain())
            {
                failed_entries.insert(id);
                skipped_upgrades.insert(id);
            }
            let offloads_after = self.disk.as_ref().map_or(0, |d| d.counters.offloads);
            if chained || offloads_after > offloads_before {
                skipped_upgrades.retain(|id| failed_entries.contains(id));
            }
            let wb_waiting_after = self
                .disk
                .as_ref()
                .map_or(0, |d| d.write_behind.snapshot().waiting);
            let wb_progressed = staged_upgrade
                || wb_waiting_after < wb_waiting_before
                || skipped_upgrades.len() > skipped_before;

            if !has_work(self, &skipped_upgrades) {
                return finalize_and_check(self, &failed_entries, &retryable_wb_refusals);
            }
            if Instant::now() >= deadline {
                return finalize_and_check(self, &failed_entries, &retryable_wb_refusals);
            }
            if polled || chained || wb_progressed {
                continue;
            }
            let Some(disk) = self.disk.as_ref() else {
                return finalize_and_check(self, &failed_entries, &retryable_wb_refusals);
            };
            if !disk.writable() && !disk.writing() && !disk.engine.has_pending_discard_cleanups() {
                return finalize_and_check(self, &failed_entries, &retryable_wb_refusals);
            }
            if !disk.await_landing(deadline) {
                return finalize_and_check(self, &failed_entries, &retryable_wb_refusals);
            }
        }
    }

    /// Flush waiting ordinary states (if persistent) and close the underlying `DiskTier`.
    pub fn close_cache(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        deadline: Instant,
    ) -> bool {
        let persistent = self.disk.as_ref().is_some_and(|d| d.tier.persistent);
        let mut all_flushed = true;
        if persistent {
            all_flushed = self.flush_to_disk(coordinator, deadline);
            if let Some(disk) = self.disk.as_mut() {
                disk.engine.note_abandoned_discard_cleanups();
            }
        }
        if let Some(disk) = self.disk.as_ref() {
            all_flushed &= disk.tier.close(deadline);
        }
        let _ = self.poll_offload(coordinator);
        if !persistent {
            if let Some(disk) = self.disk.as_mut() {
                disk.engine.strip_disk_copies(&mut self.store);
                disk.preserve_entry_on_state_failure = None;
                disk.pending_relabel = None;
            }
            let _ = self.reconcile_pending_direct_publishes();
            if let Some(disk) = self.disk.as_mut() {
                disk.pending_direct_publishes.clear();
            }
            self.pending_disk_upgrades.clear();
            self.in_flight_disk_upgrade = None;
            self.recent_failed_upgrades.clear();
            self.recent_failed_spills.clear();
            self.spill_backoff.clear();
            self.demote_ram_on_durable.clear();
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
        } else {
            let _ = self.reconcile_pending_direct_publishes();
            if let Some(disk) = self.disk.as_mut()
                && disk.engine.pending.is_none()
            {
                disk.pending_direct_publishes.clear();
            }
        }
        self.sync_host_budget();
        let cleanups_ok = self
            .disk
            .as_ref()
            .is_none_or(|d| !d.engine.has_exhausted_discard_cleanups());
        all_flushed && cleanups_ok
    }

    /// Load an entry's [`Inkling2StateAnchor`] — either from RAM (instant clone) or by reading
    /// its 1 content-keyed state blob from SSD into the single reusable host staging buffer.
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn load_anchor(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
    ) -> Option<(Inkling2StateAnchor, bool)> {
        self.load_anchor_with_guard(coordinator, id, || false)
    }

    /// Like [`Self::load_anchor`], but checks `should_abort_ssd_decode` on the SSD decode path:
    /// 1. RAM fast-path returns immediately with zero decode allocation.
    /// 2. Before waiting on the reusable staging buffer.
    /// 3. Inside the staging wait loop right after `poll_offload`.
    /// 4. Inside `read_into_staging` immediately before `decode_from` allocates host RAM (~85 MiB),
    ///    so even if Governor pressure escalates to `Critical` during staging wait or SSD I/O,
    ///    zero decode allocation occurs and the staging buffer is cleanly returned.
    pub fn load_anchor_with_guard(
        &mut self,
        coordinator: &Inkling2KVCacheCoordinator,
        id: EntryId,
        should_abort_ssd_decode: impl Fn() -> bool,
    ) -> Option<(Inkling2StateAnchor, bool)> {
        if let Some(ram) = self.store.get(id).and_then(Entry::ram).cloned() {
            self.demote_ram_on_durable.remove(&id);
            self.ram_hits += 1;
            if let Some(disk) = self.disk.as_ref() {
                disk.engine.touch_entry(&self.store, id);
            }
            return Some((ram, false));
        }
        if should_abort_ssd_decode() {
            return None;
        }
        // Register a `ReadWait` guard before polling/waiting so any `poll_offload` ->
        // `trim_ram_to_cap` or background spill yields the reusable staging buffer to this
        // synchronous SSD restore (reads before writes).
        let _read_wait = self.disk.as_ref()?.engine.acquire_read_wait();
        // Wait for an in-flight state write to hand back the staging buffer.
        let deadline = Instant::now()
            + Duration::from_secs_f64(crate::engine::governor::wait::RESOURCE_WAIT_SECONDS);
        loop {
            let disk = self.disk.as_ref()?;
            if disk.staging_free() {
                break;
            }
            if !disk.writing() || crate::engine::governor::governor::cancelled() {
                return None;
            }
            if !disk.engine.await_landing(deadline) {
                return None;
            }
            self.poll_offload(coordinator);
            if should_abort_ssd_decode() {
                return None;
            }
        }
        let has_dw_span = self
            .resolve_geometry()
            .is_some_and(|g| g.draft_window_span_bytes > 0);
        let decoded = {
            let disk = self.disk.as_mut()?;
            disk.engine.read_into_staging(
                &self.store,
                id,
                |codec, _spans, entry, _copy, staging| {
                    if should_abort_ssd_decode() {
                        return None;
                    }
                    let depth = u32::try_from(entry.depth()).ok()?;
                    codec.geometry.decode_from(depth, staging).ok()
                },
            )
        };
        if let Some(anchor) = decoded {
            if let Some(dw) = anchor.draft_window.as_ref() {
                dw.attach_to(&self.host_budget);
            }
            if let Some(disk) = self.disk.as_mut() {
                disk.counters.ssd_hits += 1;
            }
            if has_dw_span {
                self.adopted_unverified_window.remove(&id);
                if anchor.draft_window.is_none() {
                    self.entries_missing_draft_window.insert(id);
                } else {
                    self.entries_missing_draft_window.remove(&id);
                }
            }
            Some((anchor, true))
        } else {
            None
        }
    }

    /// Adopt complete `(state blob + 8-layer Global KV chain)` entries from a persistent tier
    /// on startup using the shared [`StateDiskEngine::adopt_all`].
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn adopt_all(&mut self) -> u64 {
        self.adopt_all_with_tokenizer(None)
    }

    /// Adopt complete `(state blob + 8-layer Global KV chain)` entries from a persistent tier
    /// on startup and seed `tokenizer`'s `TurnTokenHistory` with non-checkpoint lineages.
    pub fn adopt_all_with_tokenizer(
        &mut self,
        tokenizer: Option<&crate::tokenizer::Qwen3Tokenizer>,
    ) -> u64 {
        let has_dw_span = self
            .resolve_geometry()
            .is_some_and(|g| g.draft_window_span_bytes > 0);
        let existing: HashSet<EntryId> = self.store.entries().map(Entry::id).collect();
        let adopted = {
            let Some(disk) = self.disk.as_mut() else {
                return 0;
            };
            let count = disk.engine.adopt_all(&mut self.store, false);
            disk.counters.adopted += count;
            count
        };
        if adopted > 0 {
            let newly_adopted: Vec<(EntryId, bool)> = self
                .store
                .entries()
                .filter(|entry| !existing.contains(&entry.id()))
                .map(|entry| (entry.id(), entry.checkpoint()))
                .collect();
            for (id, is_checkpoint) in newly_adopted {
                if has_dw_span {
                    self.adopted_unverified_window.insert(id);
                }
                if !is_checkpoint {
                    self.mark_prompt_head(id);
                }
            }
            if let Some(tokenizer) = tokenizer {
                crate::disk_tier::state_disk::seed_adopted_history(&self.store, tokenizer, true);
            }
        }
        self.sync_host_budget();
        adopted
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimOutcome {
    RamDropped,
    Spilled,
    Pending,
    Erased,
    Protected,
}

/// Async SSD restore ticket for `HybridSchedulerBackend::RestoreTicket` (`TurnStatus::WaitingForSsd`).
pub struct Inkling2Restore {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) phase: Inkling2RestorePhase,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub phase: Inkling2RestorePhase,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) cache_salt: u64,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub cache_salt: u64,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) is_preemption_replay: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub is_preemption_replay: bool,
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) retried: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub retried: bool,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) parked_at: Instant,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub parked_at: Instant,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) read_wait: Option<ReadWait>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub read_wait: Option<ReadWait>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) read_wait_since: Option<f64>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub read_wait_since: Option<f64>,
}

pub enum Inkling2RestorePhase {
    Reading(ChainPrefetch),
    Landed(ChainPrefetch),
    /// Global KV chain is hot, but the anchor is disk-only while the single StateDisk staging
    /// buffer is held by an in-flight SSD write. Stays parked in `WaitingForSsd` with a
    /// `ReadWait` guard so unrelated active lanes never block inside `load_anchor`.
    WaitingForStaging,
    /// Staging buffer became free (or disk wait is no longer needed); ready for
    /// `land_parked_restore_impl` to install the anchor or fall back cleanly.
    StagingReady,
    Lost,
    Cold,
}

impl Inkling2Restore {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn lands(&self) -> bool {
        self.lands_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn lands(&self) -> bool {
        self.lands_inner()
    }

    fn lands_inner(&self) -> bool {
        !matches!(
            self.phase,
            Inkling2RestorePhase::Reading(_) | Inkling2RestorePhase::WaitingForStaging
        )
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn held_blocks(&self) -> u32 {
        self.held_blocks_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn held_blocks(&self) -> u32 {
        self.held_blocks_inner()
    }

    fn held_blocks_inner(&self) -> u32 {
        match &self.phase {
            Inkling2RestorePhase::Reading(p) | Inkling2RestorePhase::Landed(p) => p.held_blocks(),
            Inkling2RestorePhase::WaitingForStaging
            | Inkling2RestorePhase::StagingReady
            | Inkling2RestorePhase::Lost
            | Inkling2RestorePhase::Cold => 0,
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reading(prefetch: ChainPrefetch, cache_salt: u64) -> Self {
        Self::reading_inner(prefetch, cache_salt)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reading(prefetch: ChainPrefetch, cache_salt: u64) -> Self {
        Self::reading_inner(prefetch, cache_salt)
    }

    fn reading_inner(prefetch: ChainPrefetch, cache_salt: u64) -> Self {
        Self {
            phase: Inkling2RestorePhase::Reading(prefetch),
            cache_salt,
            is_preemption_replay: false,
            retried: false,
            parked_at: Instant::now(),
            read_wait: None,
            read_wait_since: None,
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn waiting_for_staging(
        cache_salt: u64,
        read_wait: Option<ReadWait>,
        read_wait_since: f64,
        is_preemption_replay: bool,
    ) -> Self {
        Self::waiting_for_staging_inner(
            cache_salt,
            read_wait,
            read_wait_since,
            is_preemption_replay,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn waiting_for_staging(
        cache_salt: u64,
        read_wait: Option<ReadWait>,
        read_wait_since: f64,
        is_preemption_replay: bool,
    ) -> Self {
        Self::waiting_for_staging_inner(
            cache_salt,
            read_wait,
            read_wait_since,
            is_preemption_replay,
        )
    }

    fn waiting_for_staging_inner(
        cache_salt: u64,
        read_wait: Option<ReadWait>,
        read_wait_since: f64,
        is_preemption_replay: bool,
    ) -> Self {
        Self {
            phase: Inkling2RestorePhase::WaitingForStaging,
            cache_salt,
            is_preemption_replay,
            retried: false,
            parked_at: Instant::now(),
            read_wait,
            read_wait_since: Some(read_wait_since),
        }
    }
}

/// Forward arithmetic epoch for Inkling-2-Mini SSD prefix fingerprints.
///
/// Bump whenever fused Metal kernels or projection/norm rounding order change so cached SSD
/// prefixes produced by an older build are never adopted and extended under different arithmetic.
///
/// - `v6`: Metal BF16 `LoopController` auto-compaction under `MLX_INKLING2_LOOP_BF16=auto`
///   plus threadgroup-SRAM INT8 prefill attention kernels.
/// - `v7`: Metal INT8×INT8 `q8q` query path enabled on SWA prefill and chunk-0 `direct_r21`
///   prefill, plus fused ShortConv+AttnRes / LoopCtrl+RMSNorm and NAX MoE kernels.
pub const INKLING2_FORWARD_ARITH_VERSION: &str = "v7";

/// CUDA-specific forward arithmetic epoch appended inside `ForwardArithmeticSettings::tag()`
/// only when `cuda_active == true` so macOS Metal `v7` SSD caches are never invalidated.
///
/// - pre-PR (empty suffix): original CUDA scalar paged-attention and generic GEMM/norm paths.
/// - `c2`: CUDA SM80+ Tensor Core varlen paged attention, M<=32 `bf16_gemm_few` /
///   `affine_q4_few` / `affine_q8_few` / `ink2_small_bf16_proj_cuda`, `LoopCtrlNorm` T<=32,
///   and batched `BlockAttnRes` Q=48.
pub const INKLING2_CUDA_ARITH_VERSION: &str = "c2";

pub fn query_precision_tag(int8_query_from: Option<u32>) -> String {
    match int8_query_from {
        Some(from) => format!("int8@{from}"),
        None => "bf16".to_string(),
    }
}

/// Snapshot of runtime Metal/CUDA/precision toggles resolved once and shared between forward
/// dispatch and SSD prefix fingerprinting so changing any toggle isolates the SSD namespace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForwardArithmeticSettings {
    pub nax: u8,
    pub gpu_cores: u32,
    pub loop_bf16: &'static str,
    pub lctrl_min: i64,
    pub lctrl_max: i64,
    pub rtr_min: i64,
    pub rtr_max: i64,
    pub moe_fused: u8,
    pub attn_res_vec4_max_t: u32,
    pub moe_mode: u32,
    pub moe_max_rows: u32,
    pub moe_col_cutoff_override: i32,
    pub cuda_active: bool,
    pub cuda_arith: &'static str,
    pub cuda_sm: Option<(i32, i32)>,
    pub cuda_sm_count: u32,
    pub bf16_proj_q8_cuda: bool,
    pub cuda_fast: bool,
}

impl ForwardArithmeticSettings {
    pub fn current() -> Self {
        let nax = {
            #[cfg(target_os = "macos")]
            {
                u8::from(unsafe { mlx_sys::mlx_metal_is_nax_available() })
            }
            #[cfg(not(target_os = "macos"))]
            {
                0u8
            }
        };
        // `inkling2_use_int8_queries` / verify split count depends on GPU core count
        // (e.g. 10-core vs 40-core M-series selects different splits -> pages_per_split ->
        // INT8 vs BF16 verify queries), so include `gpu_cores` in the persistent identity.
        let gpu_cores = {
            #[cfg(target_os = "macos")]
            {
                // SAFETY: pure read-only process-cached FFI getter returning GPU core count.
                unsafe { mlx_sys::mlx_gpu_core_count() }.max(0) as u32
            }
            #[cfg(not(target_os = "macos"))]
            {
                0u32
            }
        };
        let cuda_active = crate::accelerator::cuda_ops_available();
        let (cuda_arith, cuda_sm, cuda_sm_count, bf16_proj_q8_cuda, cuda_fast) = if cuda_active {
            let mut major = 0i32;
            let mut minor = 0i32;
            // SAFETY: probe writes two i32 scalars through valid pointers.
            let sm = if unsafe { mlx_sys::mlx_cuda_compute_capability(&mut major, &mut minor) }
                && major > 0
            {
                Some((major, minor))
            } else {
                None
            };
            // SAFETY: pure read-only FFI getter returning active CUDA device SM count (or 0).
            let sm_count = unsafe { mlx_sys::mlx_cuda_sm_count() }.max(0) as u32;
            (
                INKLING2_CUDA_ARITH_VERSION,
                sm,
                sm_count,
                super::persistence::bf16_proj_q8_cuda_enabled(),
                super::cuda_forward::cuda_fast_enabled(),
            )
        } else {
            ("", None, 0u32, false, false)
        };
        let (lctrl_min, lctrl_max) = super::attn_res::fused_loop_ctrl_range();
        let (rtr_min, rtr_max) = super::moe::moe_router_proj_range();
        let moe_fused = u8::from(super::moe::moe_fused_enabled());
        // SAFETY: pure read-only process-cached FFI getters returning scalar integers.
        let (attn_res_vec4_max_t, moe_mode, moe_max_rows, moe_col_cutoff_override) = unsafe {
            (
                mlx_sys::mlx_inkling2_attn_res_vec4_max_t(),
                mlx_sys::mlx_inkling2_moe_mode(),
                mlx_sys::mlx_inkling2_moe_max_rows(),
                mlx_sys::mlx_inkling2_moe_col_cutoff_override(),
            )
        };
        Self {
            nax,
            gpu_cores,
            loop_bf16: super::attn_res::loop_bf16_override_tag(),
            lctrl_min,
            lctrl_max,
            rtr_min,
            rtr_max,
            moe_fused,
            attn_res_vec4_max_t,
            moe_mode,
            moe_max_rows,
            moe_col_cutoff_override,
            cuda_active,
            cuda_arith,
            cuda_sm,
            cuda_sm_count,
            bf16_proj_q8_cuda,
            cuda_fast,
        }
    }

    pub fn tag(&self) -> String {
        let mut tag = format!(
            "{INKLING2_FORWARD_ARITH_VERSION}:nax={}:cores={}:lbf16={}:lctrl={}-{}:rtr={}-{}:moef={}:arvec4={}:moem={}:moer={}:moec={}",
            self.nax,
            self.gpu_cores,
            self.loop_bf16,
            self.lctrl_min,
            self.lctrl_max,
            self.rtr_min,
            self.rtr_max,
            self.moe_fused,
            self.attn_res_vec4_max_t,
            self.moe_mode,
            self.moe_max_rows,
            self.moe_col_cutoff_override,
        );
        if self.cuda_active {
            use std::fmt::Write as _;
            match self.cuda_sm {
                Some((maj, min)) => {
                    let _ = write!(&mut tag, ":cuda=sm{maj}{min}");
                }
                None => tag.push_str(":cuda=unknown"),
            }
            if !self.cuda_arith.is_empty() {
                let _ = write!(&mut tag, ":{}", self.cuda_arith);
            }
            if self.cuda_sm_count > 0 {
                let _ = write!(&mut tag, ":sms={}", self.cuda_sm_count);
            } else if !self.cuda_arith.is_empty() {
                tag.push_str(":sms=0");
            }
            if self.bf16_proj_q8_cuda {
                tag.push_str(":projq8=1");
            }
            if !self.cuda_fast {
                tag.push_str(":lcfast=0");
            }
        }
        tag
    }
}

/// Deterministic tag capturing the forward arithmetic epoch + runtime Metal/precision toggles that
/// can alter cached KV or ShortConv values.
pub fn forward_arithmetic_tag() -> String {
    ForwardArithmeticSettings::current().tag()
}

/// Compute deterministic `PersistentIdentity` for an Inkling-2-Mini checkpoint + KV/state geometry
/// + resolved prefill query precision policy (`activations`) + forward arithmetic epoch
/// + optional DFlash2 draft directory identity.
#[allow(clippy::too_many_arguments)]
pub fn compute_persistent_identity(
    config: &Inkling2Config,
    coordinator: &Inkling2KVCacheCoordinator,
    geometry: &Inkling2StateGeometry,
    activations: crate::transformer::Activations,
    files: CheckpointFiles<'_>,
    weights: &WeightsResident,
    guard: &CheckpointLoadGuard<'_>,
    draft_identity: Option<&[u8]>,
) -> Option<PersistentIdentity> {
    let config_json = serde_json::to_vec(config).ok()?;
    let global_layers = u64::try_from(global_visit_count(config)).ok()?;
    let kv_heads = u64::try_from(config.num_key_value_heads).ok()?;
    let head_dim = u64::try_from(config.head_dim).ok()?;
    let block_size = u64::from(coordinator.block_size());
    let layout_tag = if coordinator
        .full_adapter()
        .layer_kv_pool()
        .layout()
        .keys_token_major
    {
        "ktm"
    } else {
        "vllm"
    };
    let q_tag = query_precision_tag(super::paged_forward::resolved_int8_query_from(
        coordinator.kv_format(),
        activations,
    ));
    let arith_tag = forward_arithmetic_tag();
    let tier_geo = ColdTierGeometry {
        block_size,
        num_layers: global_layers,
        num_kv_heads: kv_heads,
        head_size: head_dim,
        cache_dtype: format!(
            "{}:{layout_tag}:q={q_tag}:arith={arith_tag}",
            coordinator.kv_format().as_str()
        ),
    };
    let kv_fp = build_model_fingerprint("inkling2", files, Some(&config_json), &tier_geo, weights)?;
    if !guard.stable_after_fingerprint() {
        return None;
    }
    let state_desc = geometry.geometry_string();
    let state_fp = if let Some(draft_id) = draft_identity {
        ColdCacheFingerprint::from_components([
            b"inkling2-state-fp:v2".as_slice(),
            kv_fp.as_bytes().as_slice(),
            state_desc.as_bytes(),
            b"dflash2-draft:v1".as_slice(),
            draft_id,
        ])
    } else {
        ColdCacheFingerprint::from_components([
            b"inkling2-state-fp:v2".as_slice(),
            kv_fp.as_bytes().as_slice(),
            state_desc.as_bytes(),
        ])
    };
    let namespace = state_fp.to_hex().get(..32)?.to_string();
    Some(PersistentIdentity {
        namespace,
        state: state_fp,
        kv: kv_fp,
    })
}

/// Compute a deterministic test/path-based `PersistentIdentity` (for direct `load_from_dir` or
/// unit tests without a `CheckpointLoadGuard`).
#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
pub fn compute_path_identity(
    model_dir: &Path,
    config: &Inkling2Config,
    coordinator: &Inkling2KVCacheCoordinator,
    geometry: &Inkling2StateGeometry,
    int8_query_from: Option<u32>,
    draft_identity: Option<&[u8]>,
) -> Option<PersistentIdentity> {
    compute_path_identity_with_arith(
        model_dir,
        config,
        coordinator,
        geometry,
        int8_query_from,
        ForwardArithmeticSettings::current(),
        draft_identity,
    )
}

#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
pub fn compute_path_identity_with_arith(
    model_dir: &Path,
    config: &Inkling2Config,
    coordinator: &Inkling2KVCacheCoordinator,
    geometry: &Inkling2StateGeometry,
    int8_query_from: Option<u32>,
    arith: ForwardArithmeticSettings,
    draft_identity: Option<&[u8]>,
) -> Option<PersistentIdentity> {
    let config_json = serde_json::to_vec(config).ok()?;
    let canon = model_dir
        .canonicalize()
        .unwrap_or_else(|_| model_dir.to_path_buf());
    let q_tag = query_precision_tag(int8_query_from);
    let arith_tag = arith.tag();
    let kv_fp = ColdCacheFingerprint::from_components([
        b"inkling2-path-kv:v2".as_slice(),
        canon.to_string_lossy().as_bytes(),
        config_json.as_slice(),
        coordinator.kv_format().as_str().as_bytes(),
        q_tag.as_bytes(),
        arith_tag.as_bytes(),
        &coordinator.block_size().to_le_bytes(),
    ]);
    let state_desc = geometry.geometry_string();
    let state_fp = if let Some(draft_id) = draft_identity {
        ColdCacheFingerprint::from_components([
            b"inkling2-path-state:v2".as_slice(),
            kv_fp.as_bytes().as_slice(),
            state_desc.as_bytes(),
            b"dflash2-draft:v1".as_slice(),
            draft_id,
        ])
    } else {
        ColdCacheFingerprint::from_components([
            b"inkling2-path-state:v2".as_slice(),
            kv_fp.as_bytes().as_slice(),
            state_desc.as_bytes(),
        ])
    };
    let namespace = state_fp.to_hex().get(..32)?.to_string();
    Some(PersistentIdentity {
        namespace,
        state: state_fp,
        kv: kv_fp,
    })
}

/// Open Inkling-2-Mini's StateDisk tier, attach `ColdContextBacking::StateOnly` to Group 0,
/// and return `(ColdTierContext, Inkling2StateDisk)`.
pub fn open_inkling2_state_disk(
    config: &Inkling2Config,
    coordinator: &Inkling2KVCacheCoordinator,
    dflash2: Option<&DFlash2Config>,
    options: &DiskTierOptions,
    identity: impl FnOnce() -> Option<PersistentIdentity>,
    model_id: u64,
) -> Option<(ColdTierContext, Inkling2StateDisk)> {
    let geometry =
        Inkling2StateGeometry::from_coordinator_with_draft(config, coordinator, dflash2).ok()?;
    let state_bytes = geometry.payload_bytes();
    if state_bytes == 0 {
        return None;
    }
    /// Inkling2 INT8 Global KV blocks are ~542 KiB, so 32 writer queue slots
    /// take only ~17 MiB of host staging while giving the background writer
    /// ample pipelining slack across turn-close ticks.
    const INKLING2_COLD_QUEUE_DEPTH: usize = 32;
    let tier = open_disk_tier_with_queue_depth(
        options,
        identity,
        state_bytes,
        Some(INKLING2_COLD_QUEUE_DEPTH),
    )?;
    let global_block_bytes = block_object_bytes(coordinator.full_adapter().layer_kv_pool());
    let disk = Inkling2StateDisk::new(Arc::clone(&tier), geometry, global_block_bytes).ok()?;
    disk.wake_model_on_landing(model_id);
    let context = state_context(&tier);
    Some((context, disk))
}

/// Compute rolling prefill checkpoint boundaries in `(cached_prefix, prompt_tokens)` aligned to
/// `block_size`.
pub fn planned_rolling_checkpoints(
    prompt_tokens: u32,
    cached_prefix: u32,
    block_size: u32,
) -> Vec<u32> {
    let interval = checkpoint_interval_tokens();
    let bs = block_size.max(1);
    if interval == 0 || prompt_tokens <= cached_prefix {
        return Vec::new();
    }
    let step = interval.next_multiple_of(bs);
    let mut out = Vec::new();
    let mut boundary = (cached_prefix / step)
        .saturating_add(1)
        .saturating_mul(step);
    while boundary < prompt_tokens {
        out.push(boundary);
        match boundary.checked_add(step) {
            Some(next) => boundary = next,
            None => break,
        }
    }
    out
}

pub fn eval_conv_state_arrays(state: &Inkling2ShortConvState) -> Result<()> {
    let mut arrays: Vec<&MxArray> = Vec::with_capacity(state.visits.len() * 4);
    for v in &state.visits {
        arrays.push(&v.k);
        arrays.push(&v.v);
        arrays.push(&v.attn_post);
        arrays.push(&v.mlp_post);
    }
    MxArray::eval_arrays(&arrays)
}

/// Helper: restore a flat [`Inkling2StateAnchor`] onto `seq_id` across Group 1 (SWA raw blocks)
/// and `conv_states` (48-visit ShortConv state). Caller has already restored Group 0 (Global KV)
/// at `boundary`.
pub fn install_anchor_swa_and_conv(
    coordinator: &mut Inkling2KVCacheCoordinator,
    conv_states: &mut HashMap<SeqId, Inkling2ShortConvState>,
    geometry: &Inkling2StateGeometry,
    seq_id: SeqId,
    prompt_tokens: &[u32],
    boundary: u32,
    anchor: &Inkling2StateAnchor,
) -> Result<()> {
    if coordinator.sliding_adapter().is_some() {
        coordinator
            .restore_sliding_raw_blocks_flat_for(seq_id, prompt_tokens, boundary, &anchor.swa_data)
            .map_err(Error::from_reason)?;
    }
    let conv = unpack_short_conv_state(geometry, &anchor.conv_data).map_err(Error::from_reason)?;
    conv_states.insert(seq_id, conv);
    Ok(())
}

/// Helper: check whether `adapter` has a hot or restorable chain for `tokens` using `begin_chain_prefetch`.
pub fn start_global_chain_prefetch(
    adapter: &mut PagedKVCacheAdapter,
    tokens: &[u32],
    depth: usize,
    cache_salt: u64,
    state_key: Option<ColdCacheKey>,
) -> Option<ChainPrefetchStart> {
    start_global_chain_prefetch_with_extra_keys(adapter, tokens, &[], depth, cache_salt, state_key)
}

/// Per-block `extra_keys`-aware variant of [`start_global_chain_prefetch`].
pub fn start_global_chain_prefetch_with_extra_keys(
    adapter: &mut PagedKVCacheAdapter,
    tokens: &[u32],
    extra_keys: &[Vec<u64>],
    depth: usize,
    cache_salt: u64,
    state_key: Option<ColdCacheKey>,
) -> Option<ChainPrefetchStart> {
    let cap = u32::try_from(tokens.len()).ok()?.saturating_sub(1);
    let bs = adapter.block_size().max(1) as usize;
    let num_blocks = tokens.len().div_ceil(bs);
    let owned_keys;
    let keys: &[Vec<u64>] = if extra_keys.len() >= num_blocks {
        &extra_keys[..num_blocks]
    } else {
        owned_keys = (0..num_blocks)
            .map(|b| extra_keys.get(b).cloned().unwrap_or_default())
            .collect::<Vec<_>>();
        &owned_keys
    };
    Some(adapter.begin_chain_prefetch(
        tokens,
        cap,
        depth,
        mlx_paged_attn::PrefixKeys::PerBlock(keys),
        cache_salt,
        state_key,
    ))
}

/// Poll a `ChainPrefetch` inside an [`Inkling2Restore`] within the pass's upload budget.
pub fn poll_restore_ticket(
    adapter: &PagedKVCacheAdapter,
    restore: &mut Inkling2Restore,
    uploads: &mut RestoreUploadBudget,
) {
    let Inkling2RestorePhase::Reading(prefetch) = &mut restore.phase else {
        return;
    };
    let polled = adapter.poll_chain_prefetch(prefetch, uploads);
    if polled == crate::transformer::paged_kv_cache_adapter::ChainPrefetchPoll::Pending {
        return;
    }
    let Inkling2RestorePhase::Reading(prefetch) =
        std::mem::replace(&mut restore.phase, Inkling2RestorePhase::Cold)
    else {
        return;
    };
    if matches!(
        polled,
        crate::transformer::paged_kv_cache_adapter::ChainPrefetchPoll::Landed { .. }
    ) {
        restore.phase = Inkling2RestorePhase::Landed(prefetch);
    } else {
        drop(prefetch);
        restore.phase = Inkling2RestorePhase::Lost;
    }
}
