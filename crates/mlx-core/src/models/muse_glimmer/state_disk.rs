//! Gen-2 **StateDisk SSD Cache** (`13 Global KV chains + 1 State Blob`) for Muse-Glimmer.
//!
//! Architecture:
//! - **Group 0 (13 Full NoPE KV layers)** persist as content-addressed chained `ColdGroup::Kv`
//!   blocks via `ColdContextBacking::StateOnly` on `coordinator.full_adapter()`.
//! - **Group 1 (39 SWA-2048 layers' raw physical BF16 blocks, ~78.0 MiB at `block_size=16`)**
//!   and optional **Span 1 (DFlash2 4-bit `DraftContextWindow`, 8 B header + ~7.31 MiB at
//!   `width=6656, slots=2048`)** pack into **1 content-keyed state blob** stored via
//!   `ColdCacheManager`'s prioritized state lane (`ColdGroup::DFlash2State`).
//! - Muse-Glimmer has **no ShortConv/GDN recurrent state**, so its hybrid boundary state is
//!   strictly `[Span 0: SWA raw blocks] + [optional Span 1: DraftContextWindow]`.
//! - Captured at turn end (`StateClass::Ordinary`) and at rolling 4,096-token checkpoints up to
//!   1M context (`StateClass::Checkpoint`, disposable first under memory pressure).
//! - **Separate `kv_fp` and `state_fp`**: swapping DFlash2 draft weights changes `state_fp` and
//!   `namespace` without invalidating the 13-layer Global KV chains keyed by `kv_fp`.
//! - **Async restore (`TurnStatus::WaitingForSsd`)**: restores cold prompts from SSD via
//!   `ChainPrefetch` on `ColdCacheManager`'s reader thread without stalling active decode lanes.

#![cfg_attr(not(feature = "test-hooks"), allow(dead_code))]

use std::collections::{HashMap, HashSet};
use std::ops::{Deref, DerefMut};
#[cfg(any(test, feature = "test-hooks"))]
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use mlx_paged_attn::metal::MetalDtype;
use mlx_paged_attn::{
    CacheRecency, ColdCacheFingerprint, ColdCacheKey, ColdGroup, ColdKeyHold, ColdStateLabel,
    ColdStateLayout, MakeRoom, block_object_bytes, state_object_bytes,
};
use napi::bindgen_prelude::{Error, Result};

use crate::array::memory::WeightsResident;
use crate::cold_tier::{
    CheckpointFiles, CheckpointLoadGuard, ColdTierGeometry, build_model_fingerprint,
};
use crate::disk_tier::state_disk::{
    KvPoolHandle, PersistStatus, Reclaimed, Staged, StateDiskCodec, StateDiskEngine, Tick,
    WriteBehind, label_of, point_in_use, state_context,
};
use crate::disk_tier::store::{
    Entry, EntryId, HybridStateStore, Lineage, StateBytes, StateClass, StoreHit,
};
use crate::disk_tier::{
    DiskTier, DiskTierOptions, PersistentIdentity, TierHandle, open_disk_tier_with_queue_depth,
};
use crate::engine::governor::governor::{
    DFlash2DiskStatus, DFlash2StateStatus, DiskMode, Governor,
};
use crate::models::qwen3_5::dflash2::DFlash2Config;
use crate::models::qwen3_5::draft_context::DraftContextWindow;
use crate::transformer::paged_kv_cache_adapter::{
    ChainPrefetch, ChainPrefetchPoll, ChainPrefetchStart, ColdTierContext, RestoreUploadBudget,
    SeqId,
};
use crate::transformer::{Activations, HybridKVCacheCoordinator, KvFormat};

use super::config::{LayerKind, MuseGlimmerConfig};

#[cfg(not(feature = "test-hooks"))]
pub(crate) use crate::disk_tier::state_disk::ReadWait;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use crate::disk_tier::state_disk::ReadWait;

/// Fixed little-endian header prefix of Span 1 (`DraftContextWindow`) in a StateDisk blob:
/// `[valid_flag: u32, window_begin: u32]`.
pub const DRAFT_WINDOW_HEADER_BYTES: u64 = 8;

/// Default rolling prefill checkpoint spacing (tokens).
pub const MUSE_CHECKPOINT_INTERVAL: u32 = 4096;

/// Maximum prompt context length covered by rolling checkpoints (1M tokens).
pub const MUSE_MAX_ROLLING_CONTEXT: usize = 1_048_576;

/// Default minimum prefix depth (tokens) for eager write-behind persistence.
pub const MUSE_WRITE_BEHIND_MIN_TOKENS: usize = 2048;

/// Default host-RAM byte ceiling for anchors retained in [`MuseStateStore`] (1 GiB).
pub const MUSE_DEFAULT_RAM_CAP_BYTES: u64 = 1024 * 1024 * 1024;

/// Cold-writer block queue depth for Muse-Glimmer's 13-layer Global KV blocks.
pub const MUSE_COLD_QUEUE_DEPTH: usize = 32;

/// Forward arithmetic epoch for Muse-Glimmer StateDisk fingerprints.
///
/// Bump whenever Metal/CUDA kernels or projection/norm rounding order change so
/// cached SSD prefixes produced by an older build are never adopted under
/// different arithmetic.
pub const MUSE_FORWARD_ARITH_VERSION: &str = "v1";

/// Forward-arithmetic epoch for CUDA (`q4ku`, `M=17..32` `KQuantFew`, fused
/// `gate_up` SwiGLU, `muse_qkv_prep_d128`, TC `D=128` paged attention, and
/// Round 4 Blackwell NVFP4 dispatch: exact W4A16 for `M=2..16`, `cand_d1_bk512`
/// W4A4 FP4-act for `M=17..32`, and `fp4tc<128,128>` for `M>=64`).
/// Isolated from `"v1"` / `"v2"` / `"v3"` so older CUDA SSD prefixes are
/// never mixed with the new arithmetic while macOS Metal `"v1"` caches stay warm.
pub const MUSE_CUDA_FORWARD_ARITH_VERSION: &str = "v4";

/// Deterministic tag describing the effective CUDA NVFP4 math mode for a given
/// compute capability major version, `MLX_HY4_NVFP4_PREFILL_MODE`, and
/// `MLX_HY4_NVFP4_FP4_ACT` enable flag.
///
/// Mirrors `Hy4Nvfp4FewCuda`, `Hy4Nvfp4PrefillCuda`, and `Hy4Nvfp4SwiGluCuda`
/// in `crates/mlx-sys/src/cuda/hy4/nvfp4.cpp`:
/// - `fp4_act` activates on Blackwell (`cc_major >= 12`) when
///   `MLX_HY4_NVFP4_FP4_ACT != "0"` and `mode != Bf16Tc`.
/// - `cublas_fp4` requires `cc_major >= 10` (`Auto` or `CublasFp4`).
pub fn cuda_nvfp4_math_mode_tag(
    cc_major: i32,
    mode: crate::kernels::hy4::Nvfp4PrefillMode,
    fp4_act_env_enabled: bool,
) -> &'static str {
    use crate::kernels::hy4::Nvfp4PrefillMode;
    let fp4_act = cc_major >= 12 && fp4_act_env_enabled && mode != Nvfp4PrefillMode::Bf16Tc;
    match (mode, cc_major >= 10, fp4_act) {
        (Nvfp4PrefillMode::Bf16Tc, _, _) | (_, false, false) => "bf16tc",
        (Nvfp4PrefillMode::Auto, true, true) => "auto-fp4act",
        (Nvfp4PrefillMode::Auto, true, false) => "auto-bf16act",
        (Nvfp4PrefillMode::CublasFp4, true, true) => "cublas-fp4act",
        (Nvfp4PrefillMode::CublasFp4, true, false) => "cublas-bf16act",
        (_, false, true) => "fp4act",
    }
}

/// Resolve the effective CUDA NVFP4 math mode tag on the active CUDA device.
pub fn resolved_cuda_nvfp4_math_mode_tag() -> &'static str {
    let mut major = 0i32;
    let mut minor = 0i32;
    // SAFETY: probe writes two scalar i32s through valid pointers.
    let cc_major =
        if unsafe { mlx_sys::mlx_cuda_compute_capability(&mut major, &mut minor) } && major > 0 {
            major
        } else {
            0
        };
    cuda_nvfp4_math_mode_tag(
        cc_major,
        crate::models::quantized_linear::cuda_nvfp4_prefill_mode(),
        crate::models::quantized_linear::cuda_nvfp4_fp4_act_env_enabled(),
    )
}

/// Resolve the effective CUDA Q4_K uniform-compaction mode tag (`"on"` or `"off"`).
pub fn resolved_cuda_q4ku_mode_tag() -> &'static str {
    if std::env::var_os("MLX_KQUANT_Q4K_UNIFORM")
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
    {
        "off"
    } else {
        "on"
    }
}

/// Format the CUDA forward-arithmetic epoch string for explicit NVFP4 and Q4_K compaction tags.
pub fn cuda_forward_arith_version_with_modes(nvfp4_mode_tag: &str, q4ku_mode_tag: &str) -> String {
    format!("{MUSE_CUDA_FORWARD_ARITH_VERSION}:nvfp4={nvfp4_mode_tag}:q4ku={q4ku_mode_tag}")
}

/// Format the CUDA forward-arithmetic epoch string for an explicit NVFP4 math mode tag
/// (using the active Q4_K compaction tag).
pub fn cuda_forward_arith_version_with_nvfp4_mode(nvfp4_mode_tag: &str) -> String {
    cuda_forward_arith_version_with_modes(nvfp4_mode_tag, resolved_cuda_q4ku_mode_tag())
}

#[inline]
pub fn resolved_forward_arith_version() -> String {
    if crate::accelerator::cuda_ops_available() {
        cuda_forward_arith_version_with_modes(
            resolved_cuda_nvfp4_math_mode_tag(),
            resolved_cuda_q4ku_mode_tag(),
        )
    } else {
        MUSE_FORWARD_ARITH_VERSION.to_string()
    }
}

/// Default backoff delay (seconds) after a failed/refused SSD spill before retrying.
const MUSE_SPILL_BACKOFF_SECS: f64 = 10.0;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    pub static CHECKPOINT_INTERVAL_OVERRIDE: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
    pub static WRITE_BEHIND_MIN_TOKENS_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    pub static WRITE_BEHIND_DELAY_OVERRIDE: std::cell::Cell<Option<f64>> =
        const { std::cell::Cell::new(None) };
}

pub fn checkpoint_interval_tokens() -> u32 {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = CHECKPOINT_INTERVAL_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    MUSE_CHECKPOINT_INTERVAL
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
        MUSE_WRITE_BEHIND_MIN_TOKENS
    }
}

fn spill_backoff_secs() -> f64 {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = WRITE_BEHIND_DELAY_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    MUSE_SPILL_BACKOFF_SECS
}

fn spill_retry_after() -> Instant {
    Instant::now() + Duration::from_secs_f64(spill_backoff_secs().max(0.0))
}

fn kv_format_from_coordinator(coordinator: &HybridKVCacheCoordinator) -> KvFormat {
    match coordinator.full_adapter().cache_dtype() {
        mlx_paged_attn::metal::MetalDtype::Int8 => KvFormat::Int8,
        mlx_paged_attn::metal::MetalDtype::Nvfp4 => KvFormat::Nvfp4,
        _ => KvFormat::Bf16,
    }
}

fn swa_layer_count(config: &MuseGlimmerConfig) -> usize {
    config
        .text_config
        .layer_kinds
        .iter()
        .filter(|kind| **kind == LayerKind::Sliding)
        .count()
}

fn full_layer_count(config: &MuseGlimmerConfig) -> usize {
    config
        .text_config
        .layer_kinds
        .iter()
        .filter(|kind| **kind == LayerKind::Full)
        .count()
}

// ---------------------------------------------------------------------------
// Host-RAM budget accounting & packed 4-bit DraftContextWindow snapshots
// ---------------------------------------------------------------------------

enum HostBudgetTarget {
    Global,
    #[cfg(any(test, feature = "test-hooks"))]
    Local(Arc<crate::cache_limit::CacheLimitCoordinator>),
}

/// Maximum number of SWA-blocked parked restores allowed to retain a decoded
/// [`MuseStateAnchor`] concurrently (~78–85 MiB on Muse-Glimmer-30B), matching
/// the single `state_staging_bytes` slot reserved in [`super::memory::MuseGlimmerPoolPlan`].
pub const MAX_RETAINED_SWA_WAIT_BLOBS: usize = 1;

struct HostBudgetAccountInner {
    target: Option<HostBudgetTarget>,
    guard: Option<crate::cache_limit::HostPoolCacheLimitGuard>,
    store_non_dw_bytes: u64,
    packed_dw_bytes: u64,
    retained_restore_swa_bytes: u64,
    retained_restore_total_bytes: u64,
    swa_wait_retained_slots: usize,
    reported_bytes: u64,
}

/// Shared host-budget accounting owner charging [`MuseStateStore`]'s host-RAM
/// buffers (lineage + SWA anchors + live [`TrackedPackedBytes`] draft windows +
/// retained parked-restore anchors) into [`crate::cache_limit::CacheLimitCoordinator`].
pub struct HostBudgetAccount {
    inner: Mutex<HostBudgetAccountInner>,
}

impl HostBudgetAccount {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(HostBudgetAccountInner {
                target: None,
                guard: None,
                store_non_dw_bytes: 0,
                packed_dw_bytes: 0,
                retained_restore_swa_bytes: 0,
                retained_restore_total_bytes: 0,
                swa_wait_retained_slots: 0,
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
            .saturating_add(inner.packed_dw_bytes)
            .saturating_add(inner.retained_restore_swa_bytes);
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
                #[cfg(any(test, feature = "test-hooks"))]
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

    pub fn attach_global(&self) {
        self.set_target(HostBudgetTarget::Global);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn attach_local(&self, coord: Arc<crate::cache_limit::CacheLimitCoordinator>) {
        self.set_target(HostBudgetTarget::Local(coord));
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

    fn add_retained_restore_bytes(&self, swa_bytes: u64, total_bytes: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.retained_restore_swa_bytes =
            inner.retained_restore_swa_bytes.saturating_add(swa_bytes);
        inner.retained_restore_total_bytes = inner
            .retained_restore_total_bytes
            .saturating_add(total_bytes);
        Self::sync_locked(&mut inner);
    }

    fn sub_retained_restore_bytes(&self, swa_bytes: u64, total_bytes: u64, release_swa_slot: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.retained_restore_swa_bytes =
            inner.retained_restore_swa_bytes.saturating_sub(swa_bytes);
        inner.retained_restore_total_bytes = inner
            .retained_restore_total_bytes
            .saturating_sub(total_bytes);
        if release_swa_slot {
            inner.swa_wait_retained_slots = inner.swa_wait_retained_slots.saturating_sub(1);
        }
        Self::sync_locked(&mut inner);
    }

    fn try_acquire_swa_wait_slot(&self) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.swa_wait_retained_slots >= MAX_RETAINED_SWA_WAIT_BLOBS {
            return false;
        }
        inner.swa_wait_retained_slots += 1;
        true
    }

    pub fn packed_dw_bytes(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .packed_dw_bytes
    }

    pub fn retained_restore_swa_bytes(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retained_restore_swa_bytes
    }

    pub fn retained_restore_total_bytes(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retained_restore_total_bytes
    }

    pub fn swa_wait_retained_slots(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .swa_wait_retained_slots
    }

    pub fn total_bytes(&self) -> u64 {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .store_non_dw_bytes
            .saturating_add(inner.packed_dw_bytes)
            .saturating_add(inner.retained_restore_swa_bytes)
    }
}

/// RAII host-budget charge (and optional bounded SWA-wait retention slot permit)
/// for a decoded [`MuseStateAnchor`] held inside [`MuseBlobRestore::Ready`].
///
/// Dropping the lease automatically subtracts its `swa_data` charge from
/// [`HostBudgetAccount`] / [`crate::cache_limit::CacheLimitCoordinator`] and
/// releases any claimed SWA-wait retention slot.
pub struct RetainedRestoreLease {
    account: Arc<HostBudgetAccount>,
    swa_bytes: u64,
    total_bytes: u64,
    swa_wait_slot: bool,
}

impl RetainedRestoreLease {
    pub(crate) fn acquire(account: Arc<HostBudgetAccount>, anchor: &MuseStateAnchor) -> Self {
        if let Some(dw) = anchor.draft_window.as_ref() {
            dw.attach_to(&account);
        }
        let swa_bytes = anchor.swa_data.len() as u64;
        let total_bytes = anchor.state_bytes();
        account.add_retained_restore_bytes(swa_bytes, total_bytes);
        Self {
            account,
            swa_bytes,
            total_bytes,
            swa_wait_slot: false,
        }
    }

    /// Claim the single bounded SWA-wait retention slot (idempotent if already held).
    pub(crate) fn try_claim_swa_wait_slot(&mut self) -> bool {
        if self.swa_wait_slot {
            return true;
        }
        if self.account.try_acquire_swa_wait_slot() {
            self.swa_wait_slot = true;
            true
        } else {
            false
        }
    }
}

impl Drop for RetainedRestoreLease {
    fn drop(&mut self) {
        self.account.sub_retained_restore_bytes(
            self.swa_bytes,
            self.total_bytes,
            self.swa_wait_slot,
        );
    }
}

/// Shared host-heap payload for one [`PackedDraftWindow`].
///
/// Once attached to a [`HostBudgetAccount`], its byte charge stays deduplicated
/// across both [`MuseStateStore`] and any live sequence clones, releasing
/// automatically when the final `Arc<TrackedPackedBytes>` drops.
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
            .map_err(|_| Error::from_reason("Muse-Glimmer draft window size overflows usize"))?;
        let buf = window.host_bytes()?;
        if buf.len() != nbytes {
            return Err(Error::from_reason(
                "Muse-Glimmer PackedDraftWindow::from_window failed to serialize window bytes",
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

    /// Wrap validated raw 4-bit ring bytes into a [`PackedDraftWindow`].
    pub fn from_raw(bytes: Vec<u8>, width: u32, slots: u32, begin: u32, end: u32) -> Result<Self> {
        let expected = DraftContextWindow::bytes(width, slots);
        if width == 0
            || slots == 0
            || begin > end
            || end - begin > slots
            || bytes.len() as u64 != expected
        {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer PackedDraftWindow::from_raw invalid bounds/size: {}x{} [{begin}, {end}) len={} expected={expected}",
                width,
                slots,
                bytes.len()
            )));
        }
        Ok(Self {
            bytes: Arc::new(TrackedPackedBytes::new(bytes)),
            width,
            slots,
            begin,
            end,
        })
    }

    /// Number of valid rows `[begin, end)` captured in the ring buffer.
    pub fn valid_len(&self) -> u32 {
        self.end.saturating_sub(self.begin)
    }

    /// First logical token row stored in the ring buffer.
    pub fn window_begin(&self) -> u32 {
        self.begin
    }

    /// Exclusive logical end token row stored in the ring buffer.
    pub fn window_end(&self) -> u32 {
        self.end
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
    pub fn to_window(&self) -> Result<DraftContextWindow> {
        let mut window = DraftContextWindow::new(self.width, self.slots)?;
        if !window.read_bytes(&self.bytes, self.begin, self.end)? {
            return Err(Error::from_reason(
                "Muse-Glimmer PackedDraftWindow::to_window failed to restore window bytes",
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

/// Storage payload backing a [`BoundaryDraftWindow`]:
/// - [`DraftWindowPayload::Device`] holds a detached MLX GPU buffer so crossing
///   16-token boundaries during prefill/decode never stalls on host readback
///   unless a checkpoint or turn-end state is actually published.
/// - [`DraftWindowPayload::Packed`] shares a host-resident [`PackedDraftWindow`]
///   from a restored anchor without re-uploading to GPU.
pub enum DraftWindowPayload {
    Device(DraftContextWindow),
    Packed(PackedDraftWindow),
}

/// Block-boundary DFlash2 context window snapshot anchored at `boundary` tokens.
pub struct BoundaryDraftWindow {
    pub boundary: u32,
    pub payload: DraftWindowPayload,
}

impl BoundaryDraftWindow {
    pub fn from_packed(boundary: u32, packed: PackedDraftWindow) -> Self {
        Self {
            boundary,
            payload: DraftWindowPayload::Packed(packed),
        }
    }

    pub fn from_device(boundary: u32, window: DraftContextWindow) -> Self {
        Self {
            boundary,
            payload: DraftWindowPayload::Device(window),
        }
    }

    pub fn as_packed(&self) -> Option<&PackedDraftWindow> {
        match &self.payload {
            DraftWindowPayload::Packed(dw) => Some(dw),
            DraftWindowPayload::Device(_) => None,
        }
    }

    pub fn as_device(&self) -> Option<&DraftContextWindow> {
        match &self.payload {
            DraftWindowPayload::Device(dw) => Some(dw),
            DraftWindowPayload::Packed(_) => None,
        }
    }

    pub fn device_bytes(&self) -> u64 {
        match &self.payload {
            DraftWindowPayload::Device(dw) => dw.nbytes(),
            DraftWindowPayload::Packed(_) => 0,
        }
    }

    pub fn to_packed(&self) -> Result<PackedDraftWindow> {
        match &self.payload {
            DraftWindowPayload::Packed(dw) => Ok(dw.clone()),
            DraftWindowPayload::Device(dw) => PackedDraftWindow::from_window(dw),
        }
    }

    pub fn matches_geometry_for(&self, geom: &MuseStateGeometry, boundary: u32) -> bool {
        if self.boundary != boundary
            || geom.draft_window_span_bytes == 0
            || geom.draft_window_width == 0
            || geom.draft_window_slots == 0
        {
            return false;
        }
        let Ok(expected_width) = u32::try_from(geom.draft_window_width) else {
            return false;
        };
        let Ok(expected_slots) = u32::try_from(geom.draft_window_slots) else {
            return false;
        };
        match &self.payload {
            DraftWindowPayload::Packed(dw) => {
                dw.width == expected_width
                    && dw.slots == expected_slots
                    && dw.is_complete_for(boundary)
            }
            DraftWindowPayload::Device(dw) => {
                device_window_matches_geometry(dw, expected_width, expected_slots, boundary)
            }
        }
    }

    pub fn to_packed_for(
        &self,
        geom: &MuseStateGeometry,
        boundary: u32,
    ) -> Result<Option<PackedDraftWindow>> {
        if !self.matches_geometry_for(geom, boundary) {
            return Ok(None);
        }
        let Ok(expected_slots) = u32::try_from(geom.draft_window_slots) else {
            return Ok(None);
        };
        let packed = match &self.payload {
            DraftWindowPayload::Packed(dw) => dw.clone(),
            DraftWindowPayload::Device(dw) => {
                pack_device_window_for_boundary(dw, expected_slots, boundary)?
            }
        };
        Ok(packed.is_complete_for(boundary).then_some(packed))
    }
}

#[cfg(test)]
pub(crate) static DEVICE_DRAFT_WINDOW_READBACK_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn device_window_matches_geometry(
    dw: &DraftContextWindow,
    expected_width: u32,
    expected_slots: u32,
    boundary: u32,
) -> bool {
    let needed_begin = boundary.saturating_sub(expected_slots);
    dw.width() == expected_width
        && dw.slots() >= expected_slots
        && dw.end() >= boundary
        && dw.begin() <= needed_begin
}

fn pack_device_window_for_boundary(
    dw: &DraftContextWindow,
    expected_slots: u32,
    boundary: u32,
) -> Result<PackedDraftWindow> {
    #[cfg(test)]
    DEVICE_DRAFT_WINDOW_READBACK_COUNT.fetch_add(1, Ordering::Relaxed);
    if dw.slots() == expected_slots && dw.end() == boundary {
        return PackedDraftWindow::from_window(dw);
    }
    let needed_begin = boundary.saturating_sub(expected_slots);
    let raw = dw.repack_range_bytes(needed_begin, boundary, expected_slots)?;
    PackedDraftWindow::from_raw(raw, dw.width(), expected_slots, needed_begin, boundary)
}

/// Borrowed draft-window source for [`MuseStateStore::capture_boundary_with_source`].
///
/// Defers any device-to-host readback and guard-slot repacking until after the
/// store confirms no reusable RAM or disk entry already covers the lineage.
pub(crate) enum DraftWindowSource<'a> {
    Boundary(&'a BoundaryDraftWindow),
    LiveDevice(&'a DraftContextWindow),
}

impl DraftWindowSource<'_> {
    fn matches_geometry_for(&self, geom: &MuseStateGeometry, boundary: u32) -> bool {
        match self {
            Self::Boundary(w) => w.matches_geometry_for(geom, boundary),
            Self::LiveDevice(dw) => {
                if geom.draft_window_span_bytes == 0
                    || geom.draft_window_width == 0
                    || geom.draft_window_slots == 0
                {
                    return false;
                }
                let Ok(expected_width) = u32::try_from(geom.draft_window_width) else {
                    return false;
                };
                let Ok(expected_slots) = u32::try_from(geom.draft_window_slots) else {
                    return false;
                };
                device_window_matches_geometry(dw, expected_width, expected_slots, boundary)
            }
        }
    }

    fn to_packed_for(
        &self,
        geom: &MuseStateGeometry,
        boundary: u32,
    ) -> Result<Option<PackedDraftWindow>> {
        match self {
            Self::Boundary(w) => w.to_packed_for(geom, boundary),
            Self::LiveDevice(dw) => {
                if !self.matches_geometry_for(geom, boundary) {
                    return Ok(None);
                }
                let Ok(expected_slots) = u32::try_from(geom.draft_window_slots) else {
                    return Ok(None);
                };
                let packed = pack_device_window_for_boundary(dw, expected_slots, boundary)?;
                Ok(packed.is_complete_for(boundary).then_some(packed))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// State Blob Geometry & Anchor
// ---------------------------------------------------------------------------

/// Exact geometry of Muse-Glimmer's 1 content-keyed state blob:
/// - **Span 0**: `max_swa_blocks` raw physical blocks across all `swa_layers` (`39`) SWA-2048
///   layers (zero-padded when `boundary < sliding_window`).
/// - **Span 1** (optional, when DFlash2 is attached): `[valid_flag: u32, window_begin: u32]`
///   header (8 B) followed by the 4-bit [`DraftContextWindow`] ring buffer (`width=6656,
///   slots=2048`, ~7.31 MiB).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseStateGeometry {
    pub swa_layers: usize,
    pub max_swa_blocks: usize,
    pub swa_key_blob_bytes: usize,
    pub swa_value_blob_bytes: usize,
    pub swa_span_bytes: u64,
    pub draft_window_width: usize,
    pub draft_window_slots: usize,
    pub draft_window_span_bytes: u64,
    pub block_size: u32,
    pub sliding_window: u32,
    pub kv_format: KvFormat,
    /// Size in bytes of one persisted Group 0 (Full attention) KV block object on disk.
    pub global_block_bytes: u64,
}

impl MuseStateGeometry {
    pub fn from_coordinator(
        config: &MuseGlimmerConfig,
        coordinator: &HybridKVCacheCoordinator,
    ) -> Result<Self> {
        Self::from_coordinator_and_draft(config, coordinator, None)
    }

    pub fn from_coordinator_and_draft(
        config: &MuseGlimmerConfig,
        coordinator: &HybridKVCacheCoordinator,
        dflash2: Option<&DFlash2Config>,
    ) -> Result<Self> {
        let block_size = coordinator.full_adapter().block_size();
        if block_size == 0 {
            return Err(Error::from_reason(
                "Muse-Glimmer StateDisk: full adapter block_size is 0",
            ));
        }
        let sliding_window = u32::try_from(config.text_config.sliding_window)
            .map_err(|_| Error::from_reason("Muse-Glimmer sliding_window overflows u32"))?;
        let swa_layers = swa_layer_count(config);
        // Matches `PagedKVCacheAdapter::read_sliding_raw_blocks_flat_for` /
        // `restore_sliding_raw_blocks_flat_for`:
        // `first_live = boundary.saturating_sub(sw) / bs`, `live = boundary / bs - first_live`,
        // whose maximum over all block-aligned boundaries `k * bs` is `sw.div_ceil(bs)`.
        let max_swa_blocks = if swa_layers > 0 && sliding_window > 0 {
            sliding_window.div_ceil(block_size) as usize
        } else {
            0
        };
        let (swa_key_blob_bytes, swa_value_blob_bytes) = if swa_layers > 0 {
            let swa_adapter = coordinator.sliding_adapter().ok_or_else(|| {
                Error::from_reason("Muse-Glimmer StateDisk: missing sliding KV adapter")
            })?;
            let actual_layers = swa_adapter.layer_kv_pool().num_layers();
            if actual_layers != swa_layers {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer StateDisk: sliding adapter has {actual_layers} layers, config expects {swa_layers}"
                )));
            }
            if swa_adapter.block_size() != block_size {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer StateDisk: sliding block_size {} != full block_size {block_size}",
                    swa_adapter.block_size()
                )));
            }
            if swa_adapter.sliding_window() != sliding_window {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer StateDisk: sliding adapter window {} != config sliding_window {sliding_window}",
                    swa_adapter.sliding_window()
                )));
            }
            let (k_bytes, v_bytes) = coordinator
                .sliding_block_blob_bytes()
                .map_err(Error::from_reason)?
                .ok_or_else(|| {
                    Error::from_reason("Muse-Glimmer StateDisk: missing sliding adapter blob sizes")
                })?;
            let k_usize = usize::try_from(k_bytes).map_err(|_| {
                Error::from_reason("Muse-Glimmer StateDisk: swa_key_blob_bytes overflows usize")
            })?;
            let v_usize = usize::try_from(v_bytes).map_err(|_| {
                Error::from_reason("Muse-Glimmer StateDisk: swa_value_blob_bytes overflows usize")
            })?;
            (k_usize, v_usize)
        } else {
            (0, 0)
        };
        let per_layer_bytes = (swa_key_blob_bytes as u64)
            .checked_add(swa_value_blob_bytes as u64)
            .ok_or_else(|| {
                Error::from_reason("Muse-Glimmer StateDisk: SWA per-layer bytes overflow")
            })?;
        let per_swa_block = (swa_layers as u64)
            .checked_mul(per_layer_bytes)
            .ok_or_else(|| {
                Error::from_reason("Muse-Glimmer StateDisk: SWA block bytes overflow")
            })?;
        let swa_span_bytes = (max_swa_blocks as u64)
            .checked_mul(per_swa_block)
            .ok_or_else(|| Error::from_reason("Muse-Glimmer StateDisk: SWA span bytes overflow"))?;

        let (draft_window_width, draft_window_slots, draft_window_span_bytes) = match dflash2 {
            Some(cfg) => {
                let width_u32 = cfg.context_width();
                let slots_u32 = u32::try_from(cfg.sliding_window).map_err(|_| {
                    Error::from_reason("Muse-Glimmer DFlash2 sliding_window overflows u32")
                })?;
                let raw_bytes = DraftContextWindow::bytes(width_u32, slots_u32);
                let span = DRAFT_WINDOW_HEADER_BYTES
                    .checked_add(raw_bytes)
                    .ok_or_else(|| {
                        Error::from_reason(
                            "Muse-Glimmer StateDisk: draft window span bytes overflow",
                        )
                    })?;
                (width_u32 as usize, cfg.sliding_window, span)
            }
            None => (0, 0, 0),
        };

        let global_block_bytes = block_object_bytes(coordinator.full_adapter().layer_kv_pool());

        Ok(Self {
            swa_layers,
            max_swa_blocks,
            swa_key_blob_bytes,
            swa_value_blob_bytes,
            swa_span_bytes,
            draft_window_width,
            draft_window_slots,
            draft_window_span_bytes,
            block_size,
            sliding_window,
            kv_format: kv_format_from_coordinator(coordinator),
            global_block_bytes,
        })
    }

    pub fn spans(&self) -> Vec<u64> {
        let mut s = Vec::with_capacity(2);
        if self.swa_span_bytes > 0 {
            s.push(self.swa_span_bytes);
        }
        if self.draft_window_span_bytes > 0 {
            s.push(self.draft_window_span_bytes);
        }
        s
    }

    pub fn payload_bytes(&self) -> u64 {
        self.swa_span_bytes
            .saturating_add(self.draft_window_span_bytes)
    }

    pub fn geometry_string(&self) -> String {
        if self.draft_window_span_bytes > 0 {
            format!(
                "muse-state:v2 swa={}:{}:{}:{}:{} bs={} fmt={} dw={}:{}",
                self.swa_layers,
                self.max_swa_blocks,
                self.swa_key_blob_bytes,
                self.swa_value_blob_bytes,
                self.sliding_window,
                self.block_size,
                self.kv_format.as_str(),
                self.draft_window_width,
                self.draft_window_slots,
            )
        } else {
            format!(
                "muse-state:v1 swa={}:{}:{}:{}:{} bs={} fmt={}",
                self.swa_layers,
                self.max_swa_blocks,
                self.swa_key_blob_bytes,
                self.swa_value_blob_bytes,
                self.sliding_window,
                self.block_size,
                self.kv_format.as_str(),
            )
        }
    }

    /// Number of live SWA physical blocks at block-aligned `boundary_tokens`.
    pub fn live_swa_blocks(&self, boundary_tokens: u32) -> u32 {
        if self.swa_layers == 0 || boundary_tokens == 0 || self.block_size == 0 {
            return 0;
        }
        let first_live = boundary_tokens.saturating_sub(self.sliding_window) / self.block_size;
        let total = boundary_tokens / self.block_size;
        total.saturating_sub(first_live)
    }

    /// Exact flat SWA byte length for the live blocks at block-aligned `boundary_tokens`.
    pub fn live_swa_bytes(&self, boundary_tokens: u32) -> Result<usize> {
        if self.swa_span_bytes == 0 {
            return Ok(0);
        }
        if self.block_size == 0
            || boundary_tokens == 0
            || !boundary_tokens.is_multiple_of(self.block_size)
        {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer SWA boundary {boundary_tokens} must be a positive multiple of block_size {}",
                self.block_size
            )));
        }
        let live_blocks = self.live_swa_blocks(boundary_tokens) as usize;
        if live_blocks > self.max_swa_blocks {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer SWA live_blocks {live_blocks} exceeds max {}",
                self.max_swa_blocks
            )));
        }
        let per_layer = (self.swa_key_blob_bytes as u64)
            .checked_add(self.swa_value_blob_bytes as u64)
            .ok_or_else(|| Error::from_reason("Muse-Glimmer SWA per-layer bytes overflow"))?;
        let per_block = (self.swa_layers as u64)
            .checked_mul(per_layer)
            .ok_or_else(|| Error::from_reason("Muse-Glimmer SWA per-block bytes overflow"))?;
        let live_bytes = (live_blocks as u64)
            .checked_mul(per_block)
            .ok_or_else(|| Error::from_reason("Muse-Glimmer SWA live bytes overflow"))?;
        usize::try_from(live_bytes)
            .map_err(|_| Error::from_reason("Muse-Glimmer SWA live bytes overflow usize"))
    }

    /// Encode a flat [`MuseStateAnchor`] at `boundary_tokens` into the fixed-size `out` staging
    /// buffer (zero-padding Span 0 when `boundary_tokens < sliding_window`).
    pub fn encode_into(
        &self,
        boundary_tokens: u32,
        anchor: &MuseStateAnchor,
        out: &mut [u8],
    ) -> Result<()> {
        let total_len = usize::try_from(self.payload_bytes())
            .map_err(|_| Error::from_reason("Muse-Glimmer state payload overflows usize"))?;
        if out.len() != total_len {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer state staging size mismatch: {} != {total_len}",
                out.len()
            )));
        }
        let swa_len = usize::try_from(self.swa_span_bytes)
            .map_err(|_| Error::from_reason("Muse-Glimmer SWA span overflows usize"))?;
        let (swa_buf, dw_buf) = out.split_at_mut(swa_len);

        // Span 0: flat SWA trailing window raw blocks (zero-padded to fixed span length).
        if swa_len > 0 {
            let expected_live_bytes = self.live_swa_bytes(boundary_tokens)?;
            if anchor.swa_data.len() != expected_live_bytes || expected_live_bytes > swa_len {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer SWA flat byte length {} != expected {expected_live_bytes} (span {swa_len})",
                    anchor.swa_data.len()
                )));
            }
            swa_buf[..expected_live_bytes].copy_from_slice(&anchor.swa_data);
            if expected_live_bytes < swa_len {
                swa_buf[expected_live_bytes..].fill(0);
            }
        } else if !anchor.swa_data.is_empty() {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer SWA flat bytes non-empty ({}) for zero-SWA geometry",
                anchor.swa_data.len()
            )));
        }

        // Span 1: optional DFlash2 DraftContextWindow `[valid_flag: u32, window_begin: u32, raw_4bit_bytes]`.
        if self.draft_window_span_bytes > 0 {
            let header_len = DRAFT_WINDOW_HEADER_BYTES as usize;
            let raw_len = dw_buf.len().checked_sub(header_len).ok_or_else(|| {
                Error::from_reason("Muse-Glimmer draft window span smaller than header")
            })?;
            if let Some(dw) = anchor.draft_window.as_ref() {
                if dw.width as usize != self.draft_window_width
                    || dw.slots as usize != self.draft_window_slots
                    || dw.bytes.len() != raw_len
                    || dw.end != boundary_tokens
                    || dw.begin > dw.end
                    || dw.end - dw.begin > dw.slots
                {
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer draft window mismatch: got {}x{} [{}, {}) ({} B) for boundary \
                         {boundary_tokens} (expected {}x{}, {raw_len} B)",
                        dw.width,
                        dw.slots,
                        dw.begin,
                        dw.end,
                        dw.bytes.len(),
                        self.draft_window_width,
                        self.draft_window_slots
                    )));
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

    /// Decode a flat [`MuseStateAnchor`] at `boundary_tokens` from a validated state blob payload.
    pub fn decode_from(&self, boundary_tokens: u32, bytes: &[u8]) -> Result<MuseStateAnchor> {
        let total_len = usize::try_from(self.payload_bytes())
            .map_err(|_| Error::from_reason("Muse-Glimmer state payload overflows usize"))?;
        if bytes.len() != total_len {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer state payload length {} != {total_len}",
                bytes.len()
            )));
        }
        let swa_len = usize::try_from(self.swa_span_bytes)
            .map_err(|_| Error::from_reason("Muse-Glimmer SWA span overflows usize"))?;
        let (swa_buf, dw_buf) = bytes.split_at(swa_len);

        // Span 0: live flat SWA bytes matching `restore_sliding_raw_blocks_flat_for`.
        let swa_data: Arc<Vec<u8>> = if swa_len > 0 {
            let expected_live_bytes = self.live_swa_bytes(boundary_tokens)?;
            if expected_live_bytes > swa_len {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer SWA live bytes {expected_live_bytes} exceed span {swa_len}"
                )));
            }
            Arc::new(swa_buf[..expected_live_bytes].to_vec())
        } else {
            Arc::new(Vec::new())
        };

        // Span 1: optional DFlash2 DraftContextWindow.
        let draft_window = if self.draft_window_span_bytes > 0 {
            let header_len = DRAFT_WINDOW_HEADER_BYTES as usize;
            if dw_buf.len() < header_len {
                return Err(Error::from_reason(
                    "Muse-Glimmer draft window span truncated",
                ));
            }
            let valid_flag = u32::from_le_bytes([dw_buf[0], dw_buf[1], dw_buf[2], dw_buf[3]]);
            let window_begin = u32::from_le_bytes([dw_buf[4], dw_buf[5], dw_buf[6], dw_buf[7]]);
            let width_u32 = u32::try_from(self.draft_window_width)
                .map_err(|_| Error::from_reason("Muse-Glimmer draft window width overflows u32"))?;
            let slots_u32 = u32::try_from(self.draft_window_slots)
                .map_err(|_| Error::from_reason("Muse-Glimmer draft window slots overflows u32"))?;
            match valid_flag {
                0 => None,
                1 => {
                    let raw = &dw_buf[header_len..];
                    let expected_raw = usize::try_from(DraftContextWindow::bytes(
                        width_u32, slots_u32,
                    ))
                    .map_err(|_| {
                        Error::from_reason("Muse-Glimmer draft window size overflows usize")
                    })?;
                    if raw.len() != expected_raw
                        || window_begin > boundary_tokens
                        || boundary_tokens - window_begin > slots_u32
                    {
                        return Err(Error::from_reason(format!(
                            "Muse-Glimmer draft window decode invalid bounds [{window_begin}, \
                             {boundary_tokens}) for slots={slots_u32} (raw {} != {expected_raw})",
                            raw.len()
                        )));
                    }
                    Some(PackedDraftWindow {
                        bytes: Arc::new(TrackedPackedBytes::new(raw.to_vec())),
                        width: width_u32,
                        slots: slots_u32,
                        begin: window_begin,
                        end: boundary_tokens,
                    })
                }
                other => {
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer draft window invalid valid_flag={other}"
                    )));
                }
            }
        } else {
            None
        };

        let cached_bytes = (swa_data.len() as u64)
            .saturating_add(draft_window.as_ref().map_or(0, |d| d.bytes.len() as u64));
        Ok(MuseStateAnchor {
            swa_data,
            draft_window,
            cached_bytes,
        })
    }
}

/// In-memory hybrid state snapshot at one block-aligned prefix boundary:
/// - `swa_data`: flat raw physical block buffer for Group 1 (39 SWA-2048 layers, `<= 128` blocks).
/// - `draft_window`: optional flat 4-bit DFlash2 [`PackedDraftWindow`] snapshot.
///
/// Holds NO Group 0 (13 Full NoPE layers) KV copy and NO live MLX GPU tensors: Group 0 blocks
/// stay content-addressed in the Full `PagedKVCacheAdapter` and are kept resident via
/// `set_state_marks`.
#[derive(Clone)]
pub struct MuseStateAnchor {
    pub swa_data: Arc<Vec<u8>>,
    pub draft_window: Option<PackedDraftWindow>,
    pub cached_bytes: u64,
}

impl MuseStateAnchor {
    pub fn new(swa_data: Vec<u8>, draft_window: Option<PackedDraftWindow>) -> Self {
        let cached_bytes = (swa_data.len() as u64)
            .saturating_add(draft_window.as_ref().map_or(0, |d| d.bytes.len() as u64));
        Self {
            swa_data: Arc::new(swa_data),
            draft_window,
            cached_bytes,
        }
    }

    /// Host RAM bytes exclusively owned by this anchor (`Arc::strong_count == 1`).
    pub fn exclusive_ram_bytes(&self) -> u64 {
        let swa = if Arc::strong_count(&self.swa_data) == 1 {
            self.swa_data.len() as u64
        } else {
            0
        };
        let dw = self
            .draft_window
            .as_ref()
            .filter(|dw| Arc::strong_count(&dw.bytes) == 1)
            .map_or(0, |dw| dw.bytes.len() as u64);
        swa.saturating_add(dw)
    }
}

impl StateBytes for MuseStateAnchor {
    fn state_bytes(&self) -> u64 {
        self.cached_bytes
    }
}

// ---------------------------------------------------------------------------
// StateDiskCodec & MuseStateDisk
// ---------------------------------------------------------------------------

/// Counters tracking Muse-Glimmer's StateDisk lifecycle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MuseDiskCounters {
    pub ram_hits: u64,
    pub ssd_hits: u64,
    pub async_ssd_restores: u64,
    pub async_blob_reads: u64,
    pub sync_blob_reads: u64,
    pub offloads: u64,
    pub offload_failures: u64,
    pub invalidations: u64,
    pub disk_state_publications: u64,
    pub publication_refusals: u64,
    pub checkpoints_published: u64,
    pub ordinary_published: u64,
    pub adopted: u64,
}

/// Policy flags for [`MuseStateStore::capture_boundary`].
#[derive(Clone, Copy, Debug)]
pub struct CaptureOptions {
    /// When `true` (prompt junction / head / turn end), detach `seq_checkpoints`
    /// without retiring the prior rolling checkpoint so peers sharing the earlier
    /// prefix still hit it.
    pub keep_prev_checkpoint: bool,
    /// When `true` and publishing `StateClass::Ordinary`, enqueue into `WriteBehind`.
    pub enqueue_write_behind: bool,
    /// Persistent prompt head: survives superseding turns on a persistent SSD tier.
    pub is_head: bool,
    /// Governor clock timestamp (`governor.now()`) for `WriteBehind::record_published`.
    pub now: f64,
}

impl Default for CaptureOptions {
    fn default() -> Self {
        Self {
            keep_prev_checkpoint: false,
            enqueue_write_behind: true,
            is_head: false,
            now: 0.0,
        }
    }
}

/// Muse-Glimmer codec for the shared governor-driven [`StateDiskEngine`].
pub struct MuseStateCodec {
    pub geometry: MuseStateGeometry,
}

impl StateDiskCodec for MuseStateCodec {
    type State = MuseStateAnchor;
    type EncodeCtx<'a> = ();

    const STOP_CHAIN_AT_DEADLINE: bool = false;
    const MAX_CHAIN_CAPTURES_PER_TICK: Option<usize> = Some(MUSE_COLD_QUEUE_DEPTH);

    fn encode_into(
        &self,
        _ctx: (),
        _spans: &[u64],
        entry: &Entry<MuseStateAnchor>,
        state: &MuseStateAnchor,
        into: &mut [u8],
    ) -> Option<u32> {
        let depth = u32::try_from(entry.depth()).ok()?;
        if let Err(err) = self.geometry.encode_into(depth, state, into) {
            tracing::warn!(
                "Muse-Glimmer StateDisk encode failed for entry {}: {err}",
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
            let slots = u32::try_from(self.geometry.draft_window_slots).ok()?;
            row.saturating_sub(slots)
        } else {
            row.saturating_sub(self.geometry.sliding_window)
        };
        Some((self.geometry.payload_bytes(), window_begin))
    }
}

/// Result of attempting to start an off-thread SWA + draft state blob read.
pub enum BlobReadStart {
    Started {
        read_id: u64,
        cancel: Arc<AtomicBool>,
    },
    Busy,
    Unavailable,
}

struct BlobReadRequest {
    read_id: u64,
    entry_id: EntryId,
    key: ColdCacheKey,
    state_fingerprint: ColdCacheFingerprint,
    layout: ColdStateLayout,
    extra_keys: Vec<Vec<u64>>,
    depth: u32,
    staging: Vec<u8>,
    cancel: Arc<AtomicBool>,
    governor: Option<&'static Governor>,
    model_id: u64,
}

struct BlobReadDone {
    read_id: u64,
    entry_id: EntryId,
    staging: Vec<u8>,
    anchor: Option<MuseStateAnchor>,
    cancel: Arc<AtomicBool>,
    #[cfg(any(test, feature = "test-hooks"))]
    worker_thread: std::thread::ThreadId,
}

struct CompletedBlobRead {
    entry_id: EntryId,
    anchor: Option<MuseStateAnchor>,
    cancel: Arc<AtomicBool>,
}

struct InFlightBlobRead {
    read_id: u64,
    cancel: Arc<AtomicBool>,
    _read_wait: ReadWait,
    _hold: Option<ColdKeyHold>,
}

struct AsyncBlobReader {
    req_tx: Option<mpsc::Sender<BlobReadRequest>>,
    done_rx: mpsc::Receiver<BlobReadDone>,
    worker: Option<std::thread::JoinHandle<()>>,
    next_read_id: u64,
    in_flight: Option<InFlightBlobRead>,
    completed: HashMap<u64, CompletedBlobRead>,
    #[cfg(any(test, feature = "test-hooks"))]
    last_worker_thread: Option<std::thread::ThreadId>,
    #[cfg(any(test, feature = "test-hooks"))]
    read_gate: Arc<Mutex<Option<Arc<std::sync::Barrier>>>>,
}

impl AsyncBlobReader {
    fn prune_cancelled(&mut self) {
        self.completed
            .retain(|_, entry| !entry.cancel.load(Ordering::Acquire));
    }

    fn record_done(&mut self, done: BlobReadDone) -> Vec<u8> {
        self.in_flight = None;
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.last_worker_thread = Some(done.worker_thread);
        }
        self.prune_cancelled();
        if !done.cancel.load(Ordering::Acquire) {
            self.completed.insert(
                done.read_id,
                CompletedBlobRead {
                    entry_id: done.entry_id,
                    anchor: done.anchor,
                    cancel: done.cancel,
                },
            );
        }
        done.staging
    }

    fn spawn(tier: Arc<DiskTier>, geometry: MuseStateGeometry) -> std::io::Result<Self> {
        let (req_tx, req_rx) = mpsc::channel::<BlobReadRequest>();
        let (done_tx, done_rx) = mpsc::channel::<BlobReadDone>();
        #[cfg(any(test, feature = "test-hooks"))]
        let read_gate: Arc<Mutex<Option<Arc<std::sync::Barrier>>>> = Arc::new(Mutex::new(None));
        #[cfg(any(test, feature = "test-hooks"))]
        let worker_gate = Arc::clone(&read_gate);
        let worker = std::thread::Builder::new()
            .name("muse-swa-reader".to_string())
            .spawn(move || {
                crate::utils::host::set_current_thread_qos_user_initiated();
                while let Ok(mut req) = req_rx.recv() {
                    #[cfg(any(test, feature = "test-hooks"))]
                    {
                        let barrier = worker_gate.lock().ok().and_then(|mut slot| slot.take());
                        if let Some(barrier) = barrier {
                            barrier.wait();
                        }
                    }
                    let should_abort = || {
                        req.cancel.load(Ordering::Acquire)
                            || req.governor.is_some_and(|g| {
                                g.snapshot().pressure
                                    == crate::engine::governor::host::Pressure::Critical
                            })
                    };
                    let mut anchor = None;
                    if !should_abort()
                        && tier
                            .manager
                            .load_state(
                                req.key,
                                req.state_fingerprint,
                                &req.layout,
                                &req.extra_keys,
                                &mut req.staging,
                            )
                            .is_some()
                        && !should_abort()
                        && let Ok(decoded) = geometry.decode_from(req.depth, &req.staging)
                    {
                        anchor = Some(decoded);
                    }
                    let _ = done_tx.send(BlobReadDone {
                        read_id: req.read_id,
                        entry_id: req.entry_id,
                        staging: req.staging,
                        anchor,
                        cancel: req.cancel,
                        #[cfg(any(test, feature = "test-hooks"))]
                        worker_thread: std::thread::current().id(),
                    });
                    if req.model_id != 0 {
                        crate::engine::governor::monitor::wake(req.model_id);
                    }
                }
            })?;
        Ok(Self {
            req_tx: Some(req_tx),
            done_rx,
            worker: Some(worker),
            next_read_id: 1,
            in_flight: None,
            completed: HashMap::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            last_worker_thread: None,
            #[cfg(any(test, feature = "test-hooks"))]
            read_gate,
        })
    }
}

impl Drop for AsyncBlobReader {
    fn drop(&mut self) {
        if let Some(in_flight) = self.in_flight.as_ref() {
            in_flight.cancel.store(true, Ordering::Release);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if let Ok(mut gate) = self.read_gate.lock() {
            *gate = None;
        }
        drop(self.req_tx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        while self.done_rx.try_recv().is_ok() {}
        self.in_flight = None;
        self.completed.clear();
    }
}

/// Model-owned StateDisk tier for Muse-Glimmer backed by [`StateDiskEngine<MuseStateCodec>`]
/// (single reusable host staging buffer, dual-lane `ColdCacheManager` writer, 13-layer Global
/// KV chain cursor, off-thread checkpoint->ordinary relabeling, off-thread SWA blob reader,
/// and shared `WriteBehind`).
pub struct MuseStateDisk {
    pub engine: StateDiskEngine<MuseStateCodec>,
    pub write_behind: WriteBehind,
    /// The landing pages the governor last read from this tier.
    pub published_landing: u32,
    pub counters: MuseDiskCounters,
    blob_reader: Option<AsyncBlobReader>,
    model_id: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    pending_read_gate: Option<Arc<std::sync::Barrier>>,
}

impl Deref for MuseStateDisk {
    type Target = StateDiskEngine<MuseStateCodec>;

    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}

impl DerefMut for MuseStateDisk {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.engine
    }
}

impl MuseStateDisk {
    pub fn new(
        tier: Arc<DiskTier>,
        geometry: MuseStateGeometry,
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
            MuseStateCodec { geometry },
        )
        .ok_or_else(|| Error::from_reason("Muse-Glimmer StateDisk staging size overflows usize"))?;
        Ok(Self {
            engine,
            write_behind,
            published_landing: 0,
            counters: MuseDiskCounters::default(),
            blob_reader: None,
            model_id: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            pending_read_gate: None,
        })
    }

    /// Wake `model_id`'s model thread on every tracked SSD landing so idle models
    /// advance owed KV chains and parked restores without waiting for a request.
    pub fn wake_model_on_landing(&mut self, model_id: u64) {
        self.model_id = model_id;
        self.engine.wake_model_on_landing(model_id);
    }

    /// Close the underlying `DiskTier`, draining persistent queues up to `deadline`.
    pub fn close_within(&self, deadline: Instant) -> bool {
        self.tier.close(deadline)
    }

    /// Whether an off-thread SWA + draft state blob read currently holds the staging buffer.
    pub fn has_in_flight_blob_read(&self) -> bool {
        self.blob_reader
            .as_ref()
            .is_some_and(|r| r.in_flight.is_some())
    }

    /// Non-blocking poll of the off-thread SWA + draft blob reader; returns `staging`
    /// back into `self.engine.staging` as soon as the worker finishes.
    pub fn poll_async_blob_read(&mut self) -> bool {
        let Some(reader) = self.blob_reader.as_mut() else {
            return false;
        };
        reader.prune_cancelled();
        let Ok(done) = reader.done_rx.try_recv() else {
            return false;
        };
        self.engine.staging = Some(reader.record_done(done));
        true
    }

    /// Start an off-thread read + decode of `id`'s SWA + draft state blob using
    /// `StateDiskEngine`'s single reusable host staging buffer (zero extra buffer
    /// outside the memory plan).
    pub fn start_async_blob_read(
        &mut self,
        store: &HybridStateStore<MuseStateAnchor>,
        id: EntryId,
        governor: Option<&'static Governor>,
    ) -> BlobReadStart {
        let _ = self.poll_async_blob_read();
        if self.has_in_flight_blob_read() || !self.engine.staging_free() {
            return BlobReadStart::Busy;
        }
        let Some(entry) = store.get(id) else {
            return BlobReadStart::Unavailable;
        };
        let Some(copy) = entry.disk().copied() else {
            return BlobReadStart::Unavailable;
        };
        if !copy.landed {
            return BlobReadStart::Unavailable;
        }
        let Some(layout) = self.engine.layout(entry.depth()) else {
            return BlobReadStart::Unavailable;
        };
        let Ok(depth) = u32::try_from(entry.depth()) else {
            return BlobReadStart::Unavailable;
        };
        if self.blob_reader.is_none() {
            let tier = Arc::clone(&self.engine.tier);
            let geom = self.engine.codec.geometry.clone();
            match AsyncBlobReader::spawn(tier, geom) {
                Ok(reader) => {
                    #[cfg(any(test, feature = "test-hooks"))]
                    if let Some(barrier) = self.pending_read_gate.take()
                        && let Ok(mut gate) = reader.read_gate.lock()
                    {
                        *gate = Some(barrier);
                    }
                    self.blob_reader = Some(reader);
                }
                Err(err) => {
                    tracing::warn!("Muse-Glimmer failed to spawn SWA blob reader thread: {err}");
                    return BlobReadStart::Unavailable;
                }
            }
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(barrier) = self.pending_read_gate.take()
            && let Some(reader) = self.blob_reader.as_ref()
            && let Ok(mut gate) = reader.read_gate.lock()
        {
            *gate = Some(barrier);
        }
        let mut hold_keys = self.engine.kv_chain_keys(entry);
        hold_keys.push(copy.key);
        let hold = Some(self.engine.tier.manager.hold_keys(hold_keys));
        let Some(staging) = self.engine.staging.take() else {
            return BlobReadStart::Busy;
        };
        let read_wait = self.engine.acquire_read_wait();
        let cancel = Arc::new(AtomicBool::new(false));
        let extra_keys = entry.extra_keys().to_vec();
        let state_fingerprint = self.engine.tier.state_fingerprint;
        let model_id = self.model_id;
        let Some(reader) = self.blob_reader.as_mut() else {
            self.engine.staging = Some(staging);
            return BlobReadStart::Unavailable;
        };
        let read_id = reader.next_read_id;
        reader.next_read_id = reader.next_read_id.wrapping_add(1).max(1);
        let req = BlobReadRequest {
            read_id,
            entry_id: id,
            key: copy.key,
            state_fingerprint,
            layout,
            extra_keys,
            depth,
            staging,
            cancel: Arc::clone(&cancel),
            governor,
            model_id,
        };
        let Some(tx) = reader.req_tx.as_ref() else {
            return BlobReadStart::Unavailable;
        };
        match tx.send(req) {
            Ok(()) => {
                // Retain any uncollected completed results from earlier tickets
                // until their owning tickets consume or cancel them; `decode_from`
                // already copied them out of `staging`.
                reader.in_flight = Some(InFlightBlobRead {
                    read_id,
                    cancel: Arc::clone(&cancel),
                    _read_wait: read_wait,
                    _hold: hold,
                });
                self.counters.async_blob_reads += 1;
                BlobReadStart::Started { read_id, cancel }
            }
            Err(send_err) => {
                self.engine.staging = Some(send_err.0.staging);
                BlobReadStart::Unavailable
            }
        }
    }

    /// Take the completed outcome of `read_id`, or `None` if `read_id` is still running.
    pub fn take_completed_blob_read(&mut self, read_id: u64) -> Option<Option<MuseStateAnchor>> {
        let _ = self.poll_async_blob_read();
        let reader = self.blob_reader.as_mut()?;
        if reader
            .in_flight
            .as_ref()
            .is_some_and(|in_flight| in_flight.read_id == read_id)
        {
            return None;
        }
        if let Some(done) = reader.completed.remove(&read_id) {
            return Some(done.anchor);
        }
        // Read is neither in-flight nor stored as completed (already consumed or cancelled).
        Some(None)
    }

    /// Cancel an in-flight read or drop any uncollected completed anchor for `read_id`.
    pub fn cancel_blob_read(&mut self, read_id: u64) {
        let _ = self.poll_async_blob_read();
        if let Some(reader) = self.blob_reader.as_mut() {
            if let Some(in_flight) = reader.in_flight.as_ref()
                && in_flight.read_id == read_id
            {
                in_flight.cancel.store(true, Ordering::Release);
            }
            reader.completed.remove(&read_id);
            reader.prune_cancelled();
        }
    }

    /// Clone a completed off-thread anchor matching `entry_id` without removing
    /// the owning async ticket's uncollected entry.
    fn clone_completed_blob_read_for_entry(
        &mut self,
        entry_id: EntryId,
    ) -> Option<MuseStateAnchor> {
        let reader = self.blob_reader.as_mut()?;
        reader.prune_cancelled();
        reader.completed.values().find_map(|done| {
            (done.entry_id == entry_id)
                .then(|| done.anchor.as_ref().cloned())
                .flatten()
        })
    }

    /// Wait up to one bounded slice (<= 50ms, never past `deadline`) for an in-flight
    /// off-thread blob read to finish and return `staging`.
    fn wait_blob_read_slice(&mut self, deadline: Instant) -> bool {
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        let Some(reader) = self.blob_reader.as_mut() else {
            return false;
        };
        if reader.in_flight.is_none() {
            return true;
        }
        let timeout = (deadline - now).min(Duration::from_millis(50));
        match reader.done_rx.recv_timeout(timeout) {
            Ok(done) => {
                self.engine.staging = Some(reader.record_done(done));
                true
            }
            Err(mpsc::RecvTimeoutError::Timeout) => true,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                reader.in_flight = None;
                false
            }
        }
    }

    /// Cancel and drain any in-flight off-thread blob read up to `deadline`, and clear
    /// any uncollected completed results so `staging` and decoded anchors are reclaimed
    /// before flushing or closing the tier.
    pub fn cancel_and_drain_blob_read(&mut self, deadline: Instant) -> bool {
        let _ = self.poll_async_blob_read();
        if let Some(reader) = self.blob_reader.as_mut() {
            if let Some(in_flight) = reader.in_flight.as_ref() {
                in_flight.cancel.store(true, Ordering::Release);
            }
            reader.completed.clear();
        }
        while self.has_in_flight_blob_read() {
            if !self.wait_blob_read_slice(deadline) {
                return false;
            }
        }
        if let Some(reader) = self.blob_reader.as_mut() {
            reader.completed.clear();
        }
        true
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn completed_blob_read_count(&self) -> usize {
        self.blob_reader.as_ref().map_or(0, |r| r.completed.len())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn last_async_blob_read_thread_id(&self) -> Option<std::thread::ThreadId> {
        self.blob_reader
            .as_ref()
            .and_then(|reader| reader.last_worker_thread)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_next_async_blob_read_gate(&mut self, barrier: Arc<std::sync::Barrier>) {
        if let Some(reader) = self.blob_reader.as_ref()
            && let Ok(mut gate) = reader.read_gate.lock()
        {
            *gate = Some(barrier);
            return;
        }
        self.pending_read_gate = Some(barrier);
    }

    /// `ColdContextBacking::StateOnly` context to attach to Group 0 (`full_adapter`).
    pub fn cold_tier_context(&self) -> ColdTierContext {
        state_context(&self.tier)
    }

    pub fn tier(&self) -> &Arc<DiskTier> {
        &self.tier
    }

    pub fn tier_handle(&self) -> TierHandle {
        TierHandle::of(Some(&self.tier))
    }

    pub fn mode_label(&self) -> &'static str {
        if !self.tier.is_open() {
            "off"
        } else if self.tier.persistent {
            "persistent"
        } else {
            "temp"
        }
    }

    pub fn open_namespace(&self) -> Option<String> {
        self.tier.open_namespace()
    }

    pub fn writing(&self) -> bool {
        self.engine.writing()
    }

    pub fn entry_disk_restorable(&self, entry: &Entry<MuseStateAnchor>) -> bool {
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

    /// Whether `entry`'s state object plus its complete 13-layer Global KV chain can fit
    /// within `self.tier.limit`.
    pub fn entry_fits_tier_limit(&self, entry: &Entry<MuseStateAnchor>) -> bool {
        let Some(layout) = self.engine.layout(entry.depth()) else {
            return false;
        };
        let state = state_object_bytes(&layout, &label_of(entry));
        let blocks = entry.chain().len() as u64;
        blocks
            .saturating_mul(self.engine.block_bytes)
            .saturating_add(state)
            <= self.tier.limit
    }

    /// Earliest governor-clock wakeup needed for this state tier: minimum of any
    /// waiting `write_behind` due time and any engine retry backoff deadline.
    pub fn next_wakeup_at(
        &self,
        store: &HybridStateStore<MuseStateAnchor>,
        now: f64,
        wall_now: Instant,
    ) -> Option<f64> {
        let wb = self.write_behind.next_wakeup(store, self.tier.persistent);
        let retry = self.engine.next_retry_at(store).map(|retry_after| {
            let remaining = retry_after.saturating_duration_since(wall_now);
            now + remaining.as_secs_f64()
        });
        match (wb, retry) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }
}

// ---------------------------------------------------------------------------
// MuseStateStore
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimOutcome {
    RamDropped,
    Spilled,
    Pending,
    Erased,
}

/// Snapshot of a qualifying Ordinary entry's lineage `(chain, extra_keys, depth)` whose SSD
/// spill was refused or failed and was subsequently erased/removed before `flush_to_disk` could
/// persist a shallower fitting RAM-only ancestor.
#[derive(Clone, Debug, PartialEq, Eq)]
struct FailedSpillLineage {
    chain: Vec<u64>,
    extra_keys: Vec<Vec<u64>>,
    depth: usize,
}

/// Maximum number of erased/failed Ordinary lineages retained across turns until `flush_to_disk`
/// persists a shallower fitting ancestor or confirms none remains.
const MAX_FAILED_SPILL_LINEAGES: usize = 64;

fn extra_keys_prefix_matches(prefix: &[Vec<u64>], full: &[Vec<u64>], prefix_blocks: usize) -> bool {
    (0..prefix_blocks).all(|i| {
        let a = prefix.get(i).map(Vec::as_slice).unwrap_or(&[]);
        let b = full.get(i).map(Vec::as_slice).unwrap_or(&[]);
        a == b
    })
}

/// Complete Muse-Glimmer hybrid prefix state store (in-memory RAM store + optional StateDisk).
pub struct MuseStateStore {
    pub store: HybridStateStore<MuseStateAnchor>,
    pub disk: Option<MuseStateDisk>,
    host_budget: Arc<HostBudgetAccount>,
    /// Hard byte cap on RAM-resident state anchors (`ram_anchor_bytes()`).
    pub ram_cap: u64,
    /// Active state-blob geometry (39 SWA layers + optional DFlash2 draft context window).
    pub geometry: Option<MuseStateGeometry>,
    /// Most recent rolling prefill checkpoint published per active sequence.
    pub seq_checkpoints: HashMap<SeqId, EntryId>,
    /// Entries marked as persistent prompt heads (survive superseding turns in `WriteBehind`
    /// and are evicted last under RAM cap pressure).
    prompt_heads: HashSet<EntryId>,
    /// Active `HybridStateStore::use_state(block)` pin held per sequence for its current turn's
    /// restored state hit, released via [`Self::end_seq_use`] on turn close, reset, or release.
    seq_used_blocks: HashMap<SeqId, u64>,
    /// Entries known to lack a `PackedDraftWindow` under a v2 draft-window geometry.
    pub entries_missing_draft_window: HashSet<EntryId>,
    /// SSD-only entries adopted on startup whose on-disk `valid_flag` has not yet been decoded.
    pub adopted_unverified_window: HashSet<EntryId>,
    /// Backoff deadline per entry whose recent SSD spill failed or was refused.
    spill_backoff: HashMap<EntryId, Instant>,
    /// Bounded, deduplicated lineages of qualifying Ordinary tips whose SSD spill failed or was
    /// refused and that were erased/removed (or left pending fallback across a flush deadline).
    failed_spill_lineages: Vec<FailedSpillLineage>,
    /// Counters tracked even when `disk` is disabled.
    pub ram_hits: u64,
    pub checkpoints_published: u64,
    pub ordinary_published: u64,
    pub publication_refusals: u64,
}

impl Drop for MuseStateStore {
    fn drop(&mut self) {
        self.host_budget.set_store_non_dw_bytes(0);
    }
}

impl MuseStateStore {
    /// Construct a RAM-only [`MuseStateStore`] sharing `recency` with the model's KV caches.
    pub fn new_ram_only(block_size: u32, recency: Arc<CacheRecency>) -> Self {
        let mut store = HybridStateStore::new(block_size);
        store.share_recency(recency);
        Self {
            store,
            disk: None,
            host_budget: HostBudgetAccount::new(),
            ram_cap: MUSE_DEFAULT_RAM_CAP_BYTES,
            geometry: None,
            seq_checkpoints: HashMap::new(),
            prompt_heads: HashSet::new(),
            seq_used_blocks: HashMap::new(),
            entries_missing_draft_window: HashSet::new(),
            adopted_unverified_window: HashSet::new(),
            spill_backoff: HashMap::new(),
            failed_spill_lineages: Vec::new(),
            ram_hits: 0,
            checkpoints_published: 0,
            ordinary_published: 0,
            publication_refusals: 0,
        }
    }

    /// Wire this store to charge its resident host-RAM bytes into the process-wide
    /// [`crate::cache_limit::coordinator()`].
    pub fn attach_host_budget(&mut self) {
        let account = Arc::clone(&self.host_budget);
        account.attach_global();
        self.attach_existing_draft_windows(&account);
        self.sync_host_budget();
    }

    /// Attach a caller-supplied [`HostBudgetAccount`] (e.g., shared with sequence-level
    /// `BoundaryDraftWindow` buffers).
    pub fn attach_host_budget_account(&mut self, account: Arc<HostBudgetAccount>) {
        self.attach_existing_draft_windows(&account);
        self.host_budget = account;
        self.sync_host_budget();
    }

    /// Test-only: wire this store to an isolated [`crate::cache_limit::CacheLimitCoordinator`].
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn attach_host_budget_to(&mut self, coord: Arc<crate::cache_limit::CacheLimitCoordinator>) {
        let account = Arc::clone(&self.host_budget);
        account.attach_local(coord);
        self.attach_existing_draft_windows(&account);
        self.sync_host_budget();
    }

    fn attach_existing_draft_windows(&self, account: &Arc<HostBudgetAccount>) {
        for entry in self.store.entries() {
            if let Some(dw) = entry.ram().and_then(|a| a.draft_window.as_ref()) {
                dw.attach_to(account);
            }
        }
    }

    pub fn host_budget(&self) -> Option<&Arc<HostBudgetAccount>> {
        Some(&self.host_budget)
    }

    /// Charge a decoded parked-restore [`MuseStateAnchor`] into this store's
    /// [`HostBudgetAccount`] (deduplicating its optional draft window) and return
    /// an RAII [`RetainedRestoreLease`] that releases the charge on drop.
    pub(crate) fn track_ready_restore_blob(
        &self,
        anchor: &MuseStateAnchor,
    ) -> RetainedRestoreLease {
        RetainedRestoreLease::acquire(Arc::clone(&self.host_budget), anchor)
    }

    /// Total host-RAM bytes (`swa_data + draft_window`) held by parked
    /// `MuseBlobRestore::Ready` anchors outside `self.store`.
    pub fn retained_restore_bytes(&self) -> u64 {
        self.host_budget.retained_restore_total_bytes()
    }

    /// Number of SWA-blocked parked restores currently holding a retained
    /// `MuseBlobRestore::Ready` anchor slot (bounded by [`MAX_RETAINED_SWA_WAIT_BLOBS`]).
    pub fn swa_wait_retained_slots(&self) -> usize {
        self.host_budget.swa_wait_retained_slots()
    }

    pub fn set_ram_cap(&mut self, cap_bytes: u64) {
        self.ram_cap = cap_bytes;
    }

    pub fn ram_cap(&self) -> u64 {
        self.ram_cap
    }

    pub fn set_geometry(&mut self, geom: MuseStateGeometry) {
        self.geometry = Some(geom);
    }

    pub fn resolve_geometry(&self) -> Option<&MuseStateGeometry> {
        self.geometry
            .as_ref()
            .or_else(|| self.disk.as_ref().map(|d| &d.codec.geometry))
    }

    pub fn attach_disk(&mut self, disk: MuseStateDisk) {
        self.geometry = Some(disk.codec.geometry.clone());
        self.disk = Some(disk);
    }

    pub fn take_disk(&mut self) -> Option<MuseStateDisk> {
        self.failed_spill_lineages.clear();
        self.disk.take()
    }

    pub fn disk(&self) -> Option<&MuseStateDisk> {
        self.disk.as_ref()
    }

    pub fn disk_mut(&mut self) -> Option<&mut MuseStateDisk> {
        self.disk.as_mut()
    }

    pub fn store(&self) -> &HybridStateStore<MuseStateAnchor> {
        &self.store
    }

    pub fn store_mut(&mut self) -> &mut HybridStateStore<MuseStateAnchor> {
        &mut self.store
    }

    pub fn tier_handle(&self) -> TierHandle {
        self.disk
            .as_ref()
            .map_or_else(TierHandle::default, MuseStateDisk::tier_handle)
    }

    /// Active mode of the state disk tier: `"persistent"`, `"temp"`, or `"off"`.
    pub fn mode_label(&self) -> &'static str {
        self.disk.as_ref().map_or("off", MuseStateDisk::mode_label)
    }

    /// Open persistent namespace identifier, or `None` for temporary/off tiers.
    pub fn namespace(&self) -> Option<String> {
        self.disk.as_ref().and_then(MuseStateDisk::open_namespace)
    }

    /// Snapshot matching [`crate::engine::hybrid_scheduler::HybridSchedulerBackend::dflash2_state_status`].
    pub fn status(&self) -> DFlash2StateStatus {
        let mut status = DFlash2StateStatus {
            checkpoint_publications: self.checkpoints_published,
            replay_state_publications: self.ordinary_published,
            ..Default::default()
        };
        if let Some(disk) = self.disk.as_ref() {
            let behind = disk.write_behind.snapshot();
            status.offloads = disk.counters.offloads;
            status.offload_failures = disk.counters.offload_failures;
            status.invalidations = disk.counters.invalidations;
            status.disk_state_publications = disk.counters.disk_state_publications;
            status.disk = DFlash2DiskStatus {
                mode: if !disk.tier.is_open() {
                    DiskMode::Off
                } else if disk.tier.persistent {
                    DiskMode::Persistent
                } else {
                    DiskMode::Temp
                },
                limit_bytes: disk.tier.limit,
                held_bytes: disk.tier.held,
                taken_back: disk.counters.adopted,
                write_behind_waiting: u64::from(behind.waiting),
                write_behind_durable: behind.durable,
                write_behind_unneeded: behind.unneeded,
                write_behind_refused: behind.refused,
            };
        }
        for entry in self.store.entries() {
            status.entries += 1;
            status.bytes += entry.state_bytes();
            if let Some(copy) = entry.disk() {
                status.disk_entries += 1;
                status.disk_bytes += copy.bytes;
            }
            if entry.checkpoint() {
                status.checkpoint_entries += 1;
                status.checkpoint_bytes += entry.state_bytes();
            }
            if self.store.in_use(entry.mark()) {
                status.in_use += 1;
            }
        }
        status
    }

    /// Exact deduplicated host-heap bytes owned by `self.store` excluding
    /// [`TrackedPackedBytes`] draft windows tracked by `self.host_budget`.
    fn store_non_dw_host_bytes(&self) -> u64 {
        let mut seen_ptrs: HashSet<*const u8> = HashSet::new();
        let mut total = 0u64;
        for entry in self.store.entries() {
            let ram_bytes = entry.ram().map_or(0, StateBytes::state_bytes);
            let lineage = entry.state_bytes().saturating_sub(ram_bytes);
            total = total.saturating_add(lineage);
            if let Some(anchor) = entry.ram()
                && !anchor.swa_data.is_empty()
                && seen_ptrs.insert(anchor.swa_data.as_ptr())
            {
                total = total.saturating_add(anchor.swa_data.len() as u64);
            }
        }
        total
    }

    /// Exact deduplicated host-heap bytes accounted to this state store
    /// (including any parked `MuseBlobRestore::Ready` anchors tracked by `self.host_budget`).
    pub fn host_resident_bytes(&self) -> u64 {
        self.store_non_dw_host_bytes()
            .saturating_add(self.host_budget.packed_dw_bytes())
            .saturating_add(self.host_budget.retained_restore_swa_bytes())
    }

    pub fn sync_host_budget(&mut self) {
        let non_dw = self.store_non_dw_host_bytes();
        self.host_budget.set_store_non_dw_bytes(non_dw);
    }

    /// Number of entries currently holding a host-RAM anchor copy.
    pub fn ram_len(&self) -> usize {
        self.store
            .entries()
            .filter(|entry| entry.ram().is_some())
            .count()
    }

    /// Total host-RAM bytes held by RAM-resident anchors (excluding disk-only lineage vectors).
    pub fn ram_anchor_bytes(&self) -> u64 {
        self.store
            .entries()
            .filter_map(Entry::ram)
            .fold(0u64, |sum, anchor| sum.saturating_add(anchor.state_bytes()))
    }

    pub fn total_ram_bytes(&self) -> u64 {
        self.store.bytes().state_bytes
    }

    pub fn generation(&self) -> u64 {
        self.store.generation()
    }

    pub fn disk_counters(&self) -> MuseDiskCounters {
        let mut c = self
            .disk
            .as_ref()
            .map_or_else(MuseDiskCounters::default, |d| d.counters);
        c.ram_hits = self.ram_hits;
        c.checkpoints_published = self.checkpoints_published;
        c.ordinary_published = self.ordinary_published;
        c.publication_refusals = self.publication_refusals;
        c
    }

    /// Snapshot of store invariants for load-time warm-up verification.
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
            self.ram_hits,
            self.checkpoints_published,
            self.ordinary_published,
        ]
    }

    pub fn per_sequence_entries(&self) -> usize {
        self.seq_checkpoints.len() + self.seq_used_blocks.len()
    }

    /// Snapshot of tier invariants for load-time warm-up verification.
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

    // -----------------------------------------------------------------------
    // State marks, pins, lookup, and hit tracking
    // -----------------------------------------------------------------------

    /// Synchronize Group 0's pinned state marks with all active entries in `self.store`.
    pub fn sync_marks(&self, coordinator: &HybridKVCacheCoordinator) {
        coordinator
            .full_adapter()
            .set_state_marks(self.store.marks());
    }

    /// Whether `id`'s 13-layer Global KV chain is completely hot in Group 0's prefix cache.
    pub fn chain_is_hot(&self, coordinator: &HybridKVCacheCoordinator, id: EntryId) -> bool {
        let Some(entry) = self.store.get(id) else {
            return false;
        };
        let full = coordinator.full_adapter();
        !entry.chain().is_empty() && entry.chain().iter().all(|&h| full.prefix_cached(h))
    }

    /// Whether `id` can currently restore:
    /// - RAM copy with a hot Group 0 Global KV chain, OR
    /// - Disk copy whose state blob is landed (or in flight on the writer) and whose Group 0
    ///   Global KV chain comes back whole (leading `resident` blocks hot in RAM and every
    ///   remaining block present on SSD).
    pub fn is_restorable(&self, coordinator: &HybridKVCacheCoordinator, id: EntryId) -> bool {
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
        coordinator: &HybridKVCacheCoordinator,
        tokens: &[u32],
        cache_salt: u64,
    ) -> Option<StoreHit> {
        self.lookup_deepest_restorable_with_extra_keys(coordinator, tokens, &[], cache_salt)
    }

    /// Deepest restorable state strictly shorter than `tokens.len()`, keyed by per-block
    /// `extra_keys` (empty slice = text-only lineage).
    pub fn lookup_deepest_restorable_with_extra_keys(
        &self,
        coordinator: &HybridKVCacheCoordinator,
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

    pub fn is_prompt_head(&self, id: EntryId) -> bool {
        self.prompt_heads.contains(&id)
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

    pub fn clear_seq_checkpoint(&mut self, seq_id: SeqId) {
        self.seq_checkpoints.remove(&seq_id);
    }

    /// Record a confirmed state-store restore hit for `seq_id` on `id`.
    ///
    /// Releases any prior `use_state` pin held by `seq_id`, touches `id` in RAM and SSD LRU,
    /// pins `id`'s block via `store.use_state(block)` (upgrading `Checkpoint` -> `Ordinary`),
    /// and promotes non-preemption deep checkpoint hits to persistent prompt heads.
    pub fn note_state_hit(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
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
                    if let Some(disk) = self.disk.as_mut() {
                        disk.engine.promote_disk_checkpoint(&self.store, id);
                    }
                } else if has_ram && let Some(disk) = self.disk.as_mut() {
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

    // -----------------------------------------------------------------------
    // Capture, RAM trimming, retirement, and clearing
    // -----------------------------------------------------------------------

    /// Capture Group 1 SWA raw blocks + optional DFlash2 [`BoundaryDraftWindow`] at
    /// block-aligned `boundary` and publish into `self.store` for a text-only lineage.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_boundary(
        &mut self,
        coordinator: &mut HybridKVCacheCoordinator,
        seq_id: SeqId,
        tokens: &[u32],
        boundary: u32,
        cache_salt: u64,
        class: StateClass,
        draft_window: Option<&BoundaryDraftWindow>,
        opts: CaptureOptions,
    ) -> Result<Option<EntryId>> {
        self.capture_boundary_with_extra_keys(
            coordinator,
            seq_id,
            tokens,
            &[],
            boundary,
            cache_salt,
            class,
            draft_window,
            opts,
        )
    }

    /// Capture Group 1 SWA raw blocks + optional DFlash2 [`BoundaryDraftWindow`] at
    /// block-aligned `boundary` and publish into `self.store`, keyed by per-block `extra_keys`.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_boundary_with_extra_keys(
        &mut self,
        coordinator: &mut HybridKVCacheCoordinator,
        seq_id: SeqId,
        tokens: &[u32],
        extra_keys: &[Vec<u64>],
        boundary: u32,
        cache_salt: u64,
        class: StateClass,
        draft_window: Option<&BoundaryDraftWindow>,
        opts: CaptureOptions,
    ) -> Result<Option<EntryId>> {
        self.capture_boundary_with_source(
            coordinator,
            seq_id,
            tokens,
            extra_keys,
            boundary,
            cache_salt,
            class,
            draft_window.map(DraftWindowSource::Boundary),
            opts,
        )
    }

    /// Internal capture path accepting either a block-boundary snapshot or a live
    /// guard-slotted device window so readback/repack is skipped on reuse hits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_boundary_with_source(
        &mut self,
        coordinator: &mut HybridKVCacheCoordinator,
        seq_id: SeqId,
        tokens: &[u32],
        extra_keys: &[Vec<u64>],
        boundary: u32,
        cache_salt: u64,
        class: StateClass,
        draft_window: Option<DraftWindowSource<'_>>,
        opts: CaptureOptions,
    ) -> Result<Option<EntryId>> {
        let bs = coordinator.full_adapter().block_size().max(1);
        if boundary == 0 || !boundary.is_multiple_of(bs) || boundary as usize > tokens.len() {
            return Ok(None);
        }
        let geom = self.resolve_geometry().cloned().ok_or_else(|| {
            Error::from_reason(
                "MuseStateStore::capture_boundary: state geometry is not initialized",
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

        // 1. Early reuse fast-path when `lineage` already has a reusable anchor and
        //    this capture is not upgrading a missing DFlash2 draft window.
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
                .is_some_and(|d| d.engine.pending.as_ref().is_some_and(|p| p.id == old_id));
            let incoming_can_upgrade = existing_missing_dw && incoming_matches_dw && !pending_same;
            let disk_reusable = !existing_has_ram
                && !incoming_can_upgrade
                && existing.disk().is_some_and(|c| c.landed && !c.chain_owed)
                && self
                    .disk
                    .as_ref()
                    .is_some_and(|d| d.entry_disk_restorable(existing));
            if (existing_has_ram || disk_reusable) && !incoming_can_upgrade {
                let was_checkpoint = existing.checkpoint();
                let effective_class = if was_checkpoint {
                    class
                } else {
                    StateClass::Ordinary
                };
                if !self.chain_is_hot(coordinator, old_id) {
                    coordinator
                        .eval_pending_pool_writes_all()
                        .map_err(Error::from_reason)?;
                    register_full_committed_blocks(
                        coordinator,
                        seq_id,
                        boundary,
                        boundary_extra_keys,
                        cache_salt,
                    )?;
                    self.store.mark_changed();
                }
                if let Some(prev_cp) = self.seq_checkpoints.remove(&seq_id)
                    && !opts.keep_prev_checkpoint
                    && prev_cp != old_id
                {
                    self.retire_entry(prev_cp);
                }
                let _ = self
                    .store
                    .reuse(old_id, effective_class == StateClass::Checkpoint);
                if effective_class == StateClass::Checkpoint {
                    self.seq_checkpoints.insert(seq_id, old_id);
                } else {
                    if opts.is_head {
                        self.mark_prompt_head(old_id);
                    }
                    if was_checkpoint {
                        self.seq_checkpoints.retain(|_, v| *v != old_id);
                        if let Some(disk) = self.disk.as_mut() {
                            disk.engine.promote_disk_checkpoint(&self.store, old_id);
                        }
                    }
                    let has_ram = self.store.get(old_id).is_some_and(|e| e.ram().is_some());
                    let has_disk = self.store.get(old_id).is_some_and(|e| e.disk().is_some());
                    let is_head = opts.is_head || self.is_prompt_head(old_id);
                    if opts.enqueue_write_behind
                        && has_ram
                        && !has_disk
                        && let Some(disk) = self.disk.as_mut()
                    {
                        let writable = disk.writable();
                        let persistent = disk.tier.persistent;
                        disk.write_behind.record_published(
                            &self.store,
                            writable,
                            persistent,
                            old_id,
                            boundary,
                            opts.now,
                            is_head,
                        );
                    }
                }
                self.sync_marks(coordinator);
                return Ok(Some(old_id));
            }
        }

        // 2. Register Group 0 Global KV committed blocks and capture Group 1 SWA + optional draft window.
        coordinator
            .eval_pending_pool_writes_all()
            .map_err(Error::from_reason)?;
        register_full_committed_blocks(
            coordinator,
            seq_id,
            boundary,
            boundary_extra_keys,
            cache_salt,
        )?;
        let packed_dw = match draft_window {
            Some(dw) => match dw.to_packed_for(&geom, boundary) {
                Ok(packed) => packed,
                Err(err) => {
                    tracing::warn!(
                        seq_id,
                        boundary,
                        error = %err,
                        "MuseStateStore::capture_boundary: optional draft-window pack failed; publishing SWA anchor without draft window"
                    );
                    None
                }
            },
            None => None,
        };
        let anchor = capture_muse_state_anchor(coordinator, seq_id, boundary, &geom, packed_dw)?;
        if let Some(dw) = anchor.draft_window.as_ref() {
            dw.attach_to(&self.host_budget);
        }

        // Detach any prior rolling checkpoint for `seq_id`; only retire when replacing it.
        if let Some(prev_cp) = self.seq_checkpoints.remove(&seq_id)
            && !opts.keep_prev_checkpoint
            && Some(prev_cp) != existing_id
        {
            self.retire_entry(prev_cp);
        }

        let has_dw = anchor.draft_window.is_some();
        let id = if let Some(old_id) = existing_id
            && self.store.get(old_id).is_some()
        {
            let was_checkpoint = self.store.get(old_id).is_some_and(Entry::checkpoint);
            let old_had_disk = self.store.get(old_id).is_some_and(|e| e.disk().is_some());
            let _ = self.store.replace_ram(old_id, anchor);
            let _ = self.store.reuse(old_id, class == StateClass::Checkpoint);
            if has_dw && old_had_disk {
                // Old disk blob lacked the draft window; discard it if the tier is writable
                // and idle on this entry so write-behind/spill writes the upgraded v2 blob.
                if let Some(disk) = self.disk.as_mut()
                    && disk.writable()
                    && disk.engine.pending.as_ref().is_none_or(|p| p.id != old_id)
                {
                    let _ = disk.engine.discard_state(&mut self.store, old_id);
                }
            } else if was_checkpoint
                && class == StateClass::Ordinary
                && let Some(disk) = self.disk.as_mut()
            {
                disk.engine.promote_disk_checkpoint(&self.store, old_id);
            }
            old_id
        } else {
            let inserted = self.store.insert(lineage, anchor, class)?;
            if inserted.new {
                if class == StateClass::Checkpoint {
                    self.checkpoints_published += 1;
                } else {
                    self.ordinary_published += 1;
                }
            } else if inserted.upgraded {
                self.ordinary_published += 1;
            }
            inserted.id
        };

        if geom.draft_window_span_bytes > 0 {
            self.adopted_unverified_window.remove(&id);
            if has_dw {
                self.entries_missing_draft_window.remove(&id);
            } else {
                self.entries_missing_draft_window.insert(id);
            }
        }

        let is_checkpoint = self.store.get(id).is_some_and(Entry::checkpoint);
        if is_checkpoint {
            self.seq_checkpoints.insert(seq_id, id);
        } else {
            self.seq_checkpoints.retain(|_, v| *v != id);
            if opts.is_head {
                self.mark_prompt_head(id);
            }
            let has_disk = self.store.get(id).is_some_and(|e| e.disk().is_some());
            let is_head = opts.is_head || self.is_prompt_head(id);
            if opts.enqueue_write_behind
                && !has_disk
                && let Some(disk) = self.disk.as_mut()
            {
                let writable = disk.writable();
                let persistent = disk.tier.persistent;
                disk.write_behind.record_published(
                    &self.store,
                    writable,
                    persistent,
                    id,
                    boundary,
                    opts.now,
                    is_head,
                );
            }
        }

        self.sync_marks(coordinator);
        self.sync_host_budget();
        self.trim_ram_to_cap(coordinator, Some(id));
        Ok(Some(id))
    }

    /// Enforce `self.ram_cap` (in host-RAM anchor bytes):
    /// 1. Retire oldest unused `Checkpoint` with RAM copy.
    /// 2. Drop RAM on LRU `Ordinary` entry already durably backed on SSD (`landed && !chain_owed`).
    /// 3. Erase superseded non-head RAM-only `Ordinary` entries covered by a deeper durable descendant.
    /// 4. If SSD is writable and idle (no read waiters), stage LRU `Ordinary` entry to SSD.
    /// 5. Otherwise erase LRU non-in-use `Ordinary` entry (pruning superseded intermediate
    ///    lineage ancestors BEFORE any conversation's newest lineage tip, and prompt heads last
    ///    within each tier).
    pub fn trim_ram_to_cap(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        protect: Option<EntryId>,
    ) {
        self.trim_ram_to_cap_inner(coordinator, protect, &[]);
    }

    fn trim_ram_to_cap_inner(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        protect: Option<EntryId>,
        skip_stage: &[EntryId],
    ) {
        if self.ram_anchor_bytes() <= self.ram_cap {
            return;
        }
        let mut changed = false;

        // Priority 1: oldest Checkpoint with RAM copy -> retire completely.
        // Drain eligible checkpoints first so checkpoint-only trims return without
        // acquiring BlockAllocator / ColdCacheManager locks or building the prefix tree.
        while self.ram_anchor_bytes() > self.ram_cap {
            let pending_id = self
                .disk
                .as_ref()
                .and_then(|d| d.engine.pending.as_ref().map(|p| p.id));
            let chain_id = self
                .disk
                .as_ref()
                .and_then(|d| d.engine.chain.as_ref().map(|c| c.id));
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
                })
                .min_by_key(|entry| (entry.last_used(), entry.id()))
                .map(Entry::id);
            let Some(id) = cp_victim else {
                break;
            };
            self.seq_checkpoints.retain(|_, v| *v != id);
            self.retire_entry(id);
            changed = true;
        }
        if self.ram_anchor_bytes() <= self.ram_cap {
            if changed {
                self.sync_marks(coordinator);
                self.sync_host_budget();
            }
            return;
        }

        // Precompute SSD restorability (`disk_durable_ids`), `durably_backed_ids`,
        // and the compressed strict-prefix tree once, pinned to `ColdCacheManager::removal_epoch`
        // so concurrent cold-cache evictions invalidate and refresh the snapshot before any
        // Priority 2 `drop_ram`, Priority 2b ancestor removal, or Priority 4 tip decision.
        let (mut disk_durable_ids, mut snapshot_epoch, mut prefix_tree) =
            self.build_trim_durability_snapshot(coordinator, true);
        let mut epoch_rebuilds = 0usize;
        const MAX_EPOCH_REBUILDS: usize = 8;

        while self.ram_anchor_bytes() > self.ram_cap {
            if self.trim_durability_snapshot_stale(snapshot_epoch) {
                let use_disk = epoch_rebuilds < MAX_EPOCH_REBUILDS;
                epoch_rebuilds = epoch_rebuilds.saturating_add(1);
                (disk_durable_ids, snapshot_epoch, prefix_tree) =
                    self.build_trim_durability_snapshot(coordinator, use_disk);
                continue;
            }
            let pending_id = self
                .disk
                .as_ref()
                .and_then(|d| d.engine.pending.as_ref().map(|p| p.id));
            let chain_id = self
                .disk
                .as_ref()
                .and_then(|d| d.engine.chain.as_ref().map(|c| c.id));

            // Priority 2: LRU Ordinary with RAM copy AND fully restorable durable SSD copy.
            let landed_victim = self
                .store
                .entries()
                .filter(|entry| {
                    let id = entry.id();
                    !entry.checkpoint()
                        && entry.ram().is_some()
                        && disk_durable_ids.contains(&id)
                        && Some(id) != protect
                        && !self.store.in_use(entry.mark())
                        && pending_id != Some(id)
                })
                .min_by_key(|entry| (entry.last_used(), entry.id()))
                .map(Entry::id);
            if let Some(id) = landed_victim {
                if self.trim_durability_snapshot_stale(snapshot_epoch) {
                    let use_disk = epoch_rebuilds < MAX_EPOCH_REBUILDS;
                    epoch_rebuilds = epoch_rebuilds.saturating_add(1);
                    (disk_durable_ids, snapshot_epoch, prefix_tree) =
                        self.build_trim_durability_snapshot(coordinator, use_disk);
                    continue;
                }
                self.store.drop_ram(id);
                changed = true;
                continue;
            }

            // Priority 2b: superseded RAM-only non-head Ordinary covered by a deeper durable entry
            // (either linear `superseded` continuation or an older >=2-generation intermediate
            // ancestor past a dead `<thinking>` leaf branch).
            let superseded_victim = self
                .store
                .entries()
                .filter(|entry| {
                    let id = entry.id();
                    !entry.checkpoint()
                        && entry.ram().is_some()
                        && entry.disk().is_none()
                        && !entry.chain().is_empty()
                        && Some(id) != protect
                        && !self.store.in_use(entry.mark())
                        && pending_id != Some(id)
                        && !self.is_prompt_head(id)
                        && ((prefix_tree.superseded(id)
                            && prefix_tree.has_deeper_restorable_descendant(id))
                            || prefix_tree.has_two_gen_restorable_descendant(id))
                })
                .min_by_key(|entry| (entry.last_used(), entry.id()))
                .map(Entry::id);
            if let Some(id) = superseded_victim {
                if self.trim_durability_snapshot_stale(snapshot_epoch) {
                    let use_disk = epoch_rebuilds < MAX_EPOCH_REBUILDS;
                    epoch_rebuilds = epoch_rebuilds.saturating_add(1);
                    (disk_durable_ids, snapshot_epoch, prefix_tree) =
                        self.build_trim_durability_snapshot(coordinator, use_disk);
                    continue;
                }
                if let Some(disk) = self.disk.as_mut() {
                    disk.engine.cancel_chain_for(id);
                }
                self.remove_entry_metadata(id);
                self.store.remove(id);
                prefix_tree.remove(id);
                changed = true;
                continue;
            }

            // Priority 3: stage LRU Ordinary with no disk copy to SSD (keeping RAM warm until durable).
            let (disk_writable, disk_writing, has_read_waiters) =
                self.disk.as_ref().map_or((false, false, false), |d| {
                    (d.writable(), d.writing(), d.engine.has_read_waiters())
                });
            let inflight_bytes: u64 = self
                .store
                .entries()
                .filter(|entry| {
                    !entry.checkpoint()
                        && !self.store.in_use(entry.mark())
                        && entry.disk().is_some_and(|c| !c.landed || c.chain_owed)
                })
                .filter_map(Entry::ram)
                .fold(0u64, |sum, a| sum.saturating_add(a.state_bytes()));
            if disk_writable
                && !disk_writing
                && !has_read_waiters
                && self.ram_anchor_bytes().saturating_sub(inflight_bytes) > self.ram_cap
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
                                .is_some_and(|&retry| now < retry);
                        !entry.checkpoint()
                            && entry.ram().is_some()
                            && entry.disk().is_none()
                            && !backed_off
                            && Some(id) != protect
                            && !self.store.in_use(entry.mark())
                            && pending_id != Some(id)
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

            // Priority 4: allow bounded slack for in-flight spills when disk is writable;
            // otherwise erase LRU eligible Ordinary entry (prompt heads last).
            let payload_slack = self
                .resolve_geometry()
                .map_or(0, |g| g.payload_bytes().saturating_mul(2));
            if disk_writable
                && inflight_bytes > 0
                && self.ram_anchor_bytes() <= self.ram_cap.saturating_add(payload_slack)
            {
                break;
            }
            if self.trim_durability_snapshot_stale(snapshot_epoch) {
                let use_disk = epoch_rebuilds < MAX_EPOCH_REBUILDS;
                epoch_rebuilds = epoch_rebuilds.saturating_add(1);
                (disk_durable_ids, snapshot_epoch, prefix_tree) =
                    self.build_trim_durability_snapshot(coordinator, use_disk);
                continue;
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
                })
                .min_by_key(|entry| {
                    let id = entry.id();
                    let is_lineage_tip = !prefix_tree.has_deeper_restorable_descendant(id);
                    (
                        is_lineage_tip,
                        self.is_prompt_head(id),
                        entry.disk().is_some_and(|c| c.landed && c.chain_owed),
                        entry.last_used(),
                        id,
                    )
                })
                .map(Entry::id);
            let Some(id) = erase_victim else {
                break;
            };
            if let Some(disk) = self.disk.as_mut() {
                // If the batched durability snapshot fell back conservatively
                // (`snapshot_epoch == None`) during concurrent cold-cache eviction,
                // check the victim live before erasing so we never destroy a
                // still-restorable landed SSD copy when dropping RAM suffices.
                let keep_ssd = self
                    .store
                    .get(id)
                    .and_then(|entry| {
                        let copy = entry.disk()?;
                        (copy.landed && !copy.chain_owed).then(|| disk.entry_disk_restorable(entry))
                    })
                    .unwrap_or(false);
                if keep_ssd {
                    self.store.drop_ram(id);
                    changed = true;
                    continue;
                }
                disk.engine.erase(&mut self.store, id);
            } else {
                self.store.remove(id);
            }
            self.remove_entry_metadata(id);
            prefix_tree.remove(id);
            changed = true;
        }
        if changed {
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
    }

    fn trim_durability_snapshot_stale(&self, snapshot_epoch: Option<u64>) -> bool {
        let Some(expected) = snapshot_epoch else {
            return false;
        };
        let Some(disk) = self.disk.as_ref() else {
            return false;
        };
        disk.tier.manager.removal_epoch() != Some(expected)
    }

    fn build_trim_durability_snapshot(
        &self,
        coordinator: &HybridKVCacheCoordinator,
        include_disk_durability: bool,
    ) -> (HashSet<EntryId>, Option<u64>, TrimPrefixTree) {
        // Precompute SSD restorability for landed, non-owed Ordinary entries in at most
        // 2 ColdCacheManager::index lock acquisitions (1 for state keys, 1 for deduplicated KV keys),
        // requiring identical `removal_epoch` across both queries so concurrent writer evictions
        // can never leave a torn entry marked durable.
        let mut disk_durable_ids: HashSet<EntryId> = HashSet::new();
        let mut snapshot_epoch: Option<u64> = None;
        if include_disk_durability && let Some(disk) = self.disk.as_ref() {
            let landed_candidates: Vec<(&Entry<MuseStateAnchor>, ColdCacheKey)> = self
                .store
                .entries()
                .filter_map(|entry| {
                    if entry.checkpoint() || entry.chain().is_empty() {
                        return None;
                    }
                    let copy = entry.disk()?;
                    (copy.landed && !copy.chain_owed).then_some((entry, copy.key))
                })
                .collect();
            if !landed_candidates.is_empty() {
                let state_keys: Vec<ColdCacheKey> =
                    landed_candidates.iter().map(|(_, key)| *key).collect();
                for attempt in 0..2usize {
                    disk_durable_ids.clear();
                    snapshot_epoch = None;
                    let Some((state_present, state_epoch)) = disk
                        .tier
                        .manager
                        .contains_many_in(ColdGroup::DFlash2State, &state_keys)
                    else {
                        break;
                    };
                    let mut unique_kv_keys: Vec<ColdCacheKey> = Vec::new();
                    let mut kv_key_to_idx: HashMap<ColdCacheKey, usize> = HashMap::new();
                    let mut surviving: Vec<(EntryId, usize, usize)> = Vec::new();
                    let mut kv_indices: Vec<usize> = Vec::new();
                    for ((entry, _), present) in landed_candidates.iter().zip(state_present) {
                        if !present {
                            continue;
                        }
                        let start = kv_indices.len();
                        for key in disk.engine.kv_chain_keys(entry) {
                            let idx = *kv_key_to_idx.entry(key).or_insert_with(|| {
                                let next = unique_kv_keys.len();
                                unique_kv_keys.push(key);
                                next
                            });
                            kv_indices.push(idx);
                        }
                        surviving.push((entry.id(), start, kv_indices.len()));
                    }
                    if surviving.is_empty() {
                        break;
                    }
                    if unique_kv_keys.is_empty() {
                        for (id, _, _) in surviving {
                            disk_durable_ids.insert(id);
                        }
                        snapshot_epoch = Some(state_epoch);
                        break;
                    }
                    if let Some((kv_present, kv_epoch)) = disk
                        .tier
                        .manager
                        .contains_many_in(ColdGroup::Kv, &unique_kv_keys)
                    {
                        if kv_epoch != state_epoch {
                            if attempt == 0 {
                                continue;
                            }
                            // Active concurrent eviction across both attempts: stay conservative
                            // with empty `disk_durable_ids` rather than risking dropping a last copy.
                            break;
                        }
                        for (id, start, end) in surviving {
                            if kv_indices[start..end].iter().all(|&idx| kv_present[idx]) {
                                disk_durable_ids.insert(id);
                            }
                        }
                        if !disk_durable_ids.is_empty() {
                            snapshot_epoch = Some(kv_epoch);
                        }
                        break;
                    }
                    // Index lock poisoned: only empty KV key lists match `missing_keys == 0`,
                    // and `snapshot_epoch` remains `None` (conservative).
                    for (id, start, end) in surviving {
                        if start == end {
                            disk_durable_ids.insert(id);
                        }
                    }
                    break;
                }
            }
        }

        // Precompute `durably_backed` matching `is_durably_backed_for_supersede`:
        // `(has_ram && chain_hot) || (landed && !chain_owed && entry_disk_restorable)`
        // using at most 1 BlockAllocator lock acquisition for all non-disk-durable RAM entries.
        let mut durably_backed_ids: HashSet<EntryId> = disk_durable_ids.clone();
        {
            let ram_hot_candidates: Vec<(EntryId, &[u64])> = self
                .store
                .entries()
                .filter_map(|entry| {
                    let id = entry.id();
                    if !entry.checkpoint()
                        && !entry.chain().is_empty()
                        && entry.ram().is_some()
                        && !disk_durable_ids.contains(&id)
                    {
                        Some((id, entry.chain()))
                    } else {
                        None
                    }
                })
                .collect();
            if !ram_hot_candidates.is_empty() {
                let chains: Vec<&[u64]> = ram_hot_candidates.iter().map(|&(_, c)| c).collect();
                let hot_flags = coordinator.full_adapter().all_prefix_cached_batch(&chains);
                for ((id, _), is_hot) in ram_hot_candidates.into_iter().zip(hot_flags) {
                    if is_hot {
                        durably_backed_ids.insert(id);
                    }
                }
            }
        }

        // Build the compressed strict-prefix tree of non-empty-chain Ordinary entries once
        // and update it incrementally in O(H) when Priority 2b or Priority 4 removes an entry.
        let prefix_tree = TrimPrefixTree::build(self.store.entries().filter_map(|entry| {
            if entry.checkpoint() {
                return None;
            }
            let id = entry.id();
            Some((id, entry.chain(), durably_backed_ids.contains(&id)))
        }));

        (disk_durable_ids, snapshot_epoch, prefix_tree)
    }

    fn remove_entry_metadata(&mut self, id: EntryId) {
        self.seq_checkpoints.retain(|_, v| *v != id);
        self.prompt_heads.remove(&id);
        self.entries_missing_draft_window.remove(&id);
        self.adopted_unverified_window.remove(&id);
        self.spill_backoff.remove(&id);
    }

    fn prune_entry_tracking(&mut self) {
        let store = &self.store;
        self.seq_checkpoints
            .retain(|_, id| store.get(*id).is_some());
        self.prompt_heads.retain(|id| store.get(*id).is_some());
        self.entries_missing_draft_window
            .retain(|id| store.get(*id).is_some());
        self.adopted_unverified_window
            .retain(|id| store.get(*id).is_some());
        self.spill_backoff
            .retain(|id, _| store.get(*id).is_some_and(|e| e.ram().is_some()));
    }

    /// Remove a disposable checkpoint from RAM and SSD if it is not currently in flight
    /// or still referenced by another sequence.
    pub fn retire_entry(&mut self, id: EntryId) {
        let Some(entry) = self.store.get(id) else {
            return;
        };
        if !entry.checkpoint() || self.seq_checkpoints.values().any(|&eid| eid == id) {
            return;
        }
        if self
            .disk
            .as_ref()
            .is_some_and(|d| d.engine.pending.as_ref().is_some_and(|p| p.id == id))
        {
            return;
        }
        if let Some(disk) = self.disk.as_mut() {
            disk.engine.erase(&mut self.store, id);
        } else {
            self.store.remove(id);
        }
        self.remove_entry_metadata(id);
        self.sync_host_budget();
    }

    pub fn clear_ram_and_checkpoints(&mut self) {
        self.seq_checkpoints.clear();
        self.prompt_heads.clear();
        self.entries_missing_draft_window.clear();
        self.adopted_unverified_window.clear();
        self.spill_backoff.clear();
        self.failed_spill_lineages.clear();
        let ids: Vec<EntryId> = self.store.entries().map(Entry::id).collect();
        for id in ids {
            self.store.remove(id);
        }
        self.end_all_seq_uses();
        self.sync_host_budget();
    }

    /// Clear RAM copies of entries that have a durable SSD copy, removing entries without one.
    pub fn drop_all_ram_keeping_disk(&mut self) {
        let ids: Vec<(EntryId, bool)> = self
            .store
            .entries()
            .map(|e| (e.id(), e.disk().is_some_and(|d| d.landed && !d.chain_owed)))
            .collect();
        for (id, has_durable_disk) in ids {
            if has_durable_disk {
                self.store.drop_ram(id);
            } else {
                self.remove_entry_metadata(id);
                self.store.remove(id);
            }
        }
        self.spill_backoff.clear();
        self.failed_spill_lineages.clear();
        self.sync_host_budget();
    }

    fn snapshot_qualifying_lineage(&self, id: EntryId) -> Option<FailedSpillLineage> {
        if !self.disk.as_ref().is_some_and(|d| d.tier.persistent) {
            return None;
        }
        let entry = self.store.get(id)?;
        if entry.checkpoint() || entry.chain().is_empty() {
            return None;
        }
        let qualified = entry.disk().is_some()
            || self.is_prompt_head(id)
            || entry.depth() >= write_behind_min_tokens();
        if !qualified {
            return None;
        }
        Some(FailedSpillLineage {
            chain: entry.chain().to_vec(),
            extra_keys: entry.extra_keys().to_vec(),
            depth: entry.depth(),
        })
    }

    fn snapshot_inflight_disk_only_lineages(
        &self,
        include_owed_chains: bool,
    ) -> HashMap<EntryId, FailedSpillLineage> {
        let Some(disk) = self.disk.as_ref().filter(|d| d.tier.persistent) else {
            return HashMap::new();
        };
        let handed_off_ids = disk.engine.handed_off_chain_ids();
        if !include_owed_chains
            && !disk.writing()
            && disk.engine.chain.is_none()
            && handed_off_ids.is_empty()
        {
            return HashMap::new();
        }
        let mut out = HashMap::new();
        let mut maybe_insert = |id: EntryId| {
            if out.contains_key(&id) {
                return;
            }
            if let Some(entry) = self.store.get(id)
                && !entry.checkpoint()
                && !entry.chain().is_empty()
                && entry.ram().is_none()
                && entry.disk().is_some()
            {
                out.insert(
                    id,
                    FailedSpillLineage {
                        chain: entry.chain().to_vec(),
                        extra_keys: entry.extra_keys().to_vec(),
                        depth: entry.depth(),
                    },
                );
            }
        };
        if let Some(pending) = disk.engine.pending.as_ref() {
            maybe_insert(pending.id);
        }
        if let Some(chain) = disk.engine.chain.as_ref() {
            maybe_insert(chain.id);
        }
        for handed_id in handed_off_ids {
            maybe_insert(handed_id);
        }
        if include_owed_chains || disk.engine.has_pending_relabels() {
            for entry in self.store.entries() {
                let id = entry.id();
                if !entry.checkpoint()
                    && !entry.chain().is_empty()
                    && entry.ram().is_none()
                    && entry.disk().is_some_and(|c| {
                        !c.landed
                            || (include_owed_chains && c.chain_owed)
                            || disk.engine.has_pending_relabel(id)
                    })
                {
                    out.entry(id).or_insert_with(|| FailedSpillLineage {
                        chain: entry.chain().to_vec(),
                        extra_keys: entry.extra_keys().to_vec(),
                        depth: entry.depth(),
                    });
                }
            }
        }
        out
    }

    fn record_failed_spill_lineage(&mut self, lineage: FailedSpillLineage) {
        if lineage.chain.is_empty() {
            return;
        }
        if let Some(pos) = self.failed_spill_lineages.iter().position(|existing| {
            existing.chain == lineage.chain
                && existing.extra_keys == lineage.extra_keys
                && existing.depth == lineage.depth
        }) {
            let item = self.failed_spill_lineages.remove(pos);
            self.failed_spill_lineages.push(item);
            return;
        }
        if self.failed_spill_lineages.len() >= MAX_FAILED_SPILL_LINEAGES {
            self.failed_spill_lineages.remove(0);
        }
        self.failed_spill_lineages.push(lineage);
    }

    // -----------------------------------------------------------------------
    // Disk lifecycle: stage, reclaim, persist, poll, chain_step, tick, flush, close, load, adopt
    // -----------------------------------------------------------------------

    /// Stage `id`'s RAM anchor into the reusable host buffer and submit its SSD write.
    pub fn stage_entry(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        id: EntryId,
        room: MakeRoom,
        keep_ram: bool,
    ) -> bool {
        let staged = {
            let Some(disk) = self.disk.as_mut() else {
                return false;
            };
            if !disk.writable() {
                return false;
            }
            match disk.engine.stage(&mut self.store, id, room, keep_ram, ()) {
                Staged::Started => true,
                Staged::Busy => false,
                Staged::Refused => {
                    disk.counters.offload_failures += 1;
                    self.spill_backoff.insert(id, spill_retry_after());
                    false
                }
            }
        };
        if staged {
            self.spill_backoff.remove(&id);
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
        staged
    }

    /// Reclaim RAM for `id` under memory pressure (patient default: `allow_wait = true`).
    pub fn reclaim_entry(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        id: EntryId,
    ) -> ReclaimOutcome {
        self.reclaim_entry_with_options(coordinator, id, true, false)
    }

    /// Reclaim RAM (and optionally Group 0 KV pages) for `id` under governor pressure.
    pub fn reclaim_entry_with_options(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        id: EntryId,
        allow_wait: bool,
        need_pages: bool,
    ) -> ReclaimOutcome {
        if self.disk.is_none() {
            if self.store.get(id).is_some_and(|e| e.ram().is_some()) {
                self.remove_entry_metadata(id);
                self.store.remove(id);
                self.sync_marks(coordinator);
                self.sync_host_budget();
            }
            return ReclaimOutcome::Erased;
        }
        if !allow_wait {
            let (has_ram, disk_copy, disk_restorable) =
                match (self.disk.as_ref(), self.store.get(id)) {
                    (Some(disk), Some(entry)) => (
                        entry.ram().is_some(),
                        entry.disk().copied(),
                        disk.entry_disk_restorable(entry),
                    ),
                    _ => (false, None, false),
                };
            if !has_ram {
                return ReclaimOutcome::Erased;
            }
            if disk_copy.is_some_and(|c| c.landed && !c.chain_owed) && disk_restorable {
                self.store.drop_ram(id);
                self.sync_marks(coordinator);
                self.sync_host_budget();
                return ReclaimOutcome::RamDropped;
            }
            let can_immediate_spill = disk_copy.is_none()
                && self.disk.as_ref().is_some_and(|d| {
                    !d.writing()
                        && !d.engine.has_read_waiters()
                        && d.engine.reclaim_writes(&self.store, id)
                        && (!need_pages
                            || (d.engine.chain.is_none()
                                && self
                                    .store
                                    .get(id)
                                    .is_some_and(|e| d.engine.chain_on_disk(e))))
                });
            if can_immediate_spill
                && let Some(disk) = self.disk.as_mut()
                && disk
                    .engine
                    .stage(&mut self.store, id, MakeRoom::Evict, false, ())
                    == Staged::Started
            {
                self.spill_backoff.remove(&id);
                self.sync_marks(coordinator);
                self.sync_host_budget();
                return ReclaimOutcome::Spilled;
            }
            let failed_lineage = self.snapshot_qualifying_lineage(id);
            if let Some(disk) = self.disk.as_mut() {
                disk.engine.erase(&mut self.store, id);
            } else {
                self.store.remove(id);
            }
            if let Some(lineage) = failed_lineage {
                self.record_failed_spill_lineage(lineage);
            }
            self.remove_entry_metadata(id);
            self.sync_marks(coordinator);
            self.sync_host_budget();
            return ReclaimOutcome::Erased;
        }

        let failed_lineage = self.snapshot_qualifying_lineage(id);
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
        if self.store.get(id).is_none() {
            if step.outcome == Reclaimed::Erased
                && let Some(lineage) = failed_lineage
            {
                self.record_failed_spill_lineage(lineage);
            }
            self.remove_entry_metadata(id);
        }
        if step.resync {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
        match step.outcome {
            Reclaimed::Written => ReclaimOutcome::Spilled,
            Reclaimed::RamDropped => ReclaimOutcome::RamDropped,
            Reclaimed::Pending => ReclaimOutcome::Pending,
            Reclaimed::Erased | Reclaimed::Nothing => ReclaimOutcome::Erased,
        }
    }

    /// Persist `id`'s RAM copy and 13-layer Global KV chain via [`StateDiskEngine::persist`].
    pub fn persist_entry(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        id: EntryId,
        head: bool,
    ) -> PersistStatus {
        let kv = KvPoolHandle::from_adapter(coordinator.full_adapter());
        let step = {
            let Some(disk) = self.disk.as_mut() else {
                return PersistStatus::Refused;
            };
            let step = disk
                .engine
                .persist(&mut self.store, Some(&kv), id, head, ());
            disk.counters.invalidations += step.invalidations;
            disk.counters.offload_failures += step.offload_failures;
            step
        };
        if step.staged {
            self.spill_backoff.remove(&id);
        }
        if step.resync {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
        step.status
    }

    /// Poll completed SSD writes, off-thread blob reads, off-thread relabels, and LRU evictions.
    pub fn poll_offload(&mut self, coordinator: &HybridKVCacheCoordinator) -> bool {
        let mut disk_only_lineages = self.snapshot_inflight_disk_only_lineages(false);
        let (blob_polled, out) = {
            let Some(disk) = self.disk.as_mut() else {
                return false;
            };
            let blob_polled = disk.poll_async_blob_read();
            let out = disk.engine.poll_offload(&mut self.store);
            disk.counters.offloads += out.state_landed_ok;
            disk.counters.offload_failures += out.offload_failures;
            (blob_polled, out)
        };
        let mut failed_ids = Vec::new();
        if let Some(id) = out.state_failed_id {
            self.spill_backoff.insert(id, spill_retry_after());
            failed_ids.push(id);
        }
        for id in out.chain_failed_ids {
            self.spill_backoff.insert(id, spill_retry_after());
            if !failed_ids.contains(&id) {
                failed_ids.push(id);
            }
        }
        for &id in &failed_ids {
            if self.store.get(id).is_none()
                && let Some(lineage) = disk_only_lineages.remove(&id)
            {
                self.record_failed_spill_lineage(lineage);
            }
        }
        if out.landed || out.resync {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
        if out.landed {
            self.trim_ram_to_cap_inner(coordinator, None, &failed_ids);
        }
        blob_polled || out.landed || out.resync
    }

    /// Whether an already-in-flight disk entry's 13-layer Global KV chain can make
    /// immediate, bounded, non-blocking progress via [`Self::chain_step`] with
    /// `deadline = Instant::now()`, without staging any new state blob or running
    /// `WriteBehind::step`:
    /// - Active [`ChainCursor`]: either all in-flight blocks and the state blob landed
    ///   (ready to verify & finalize), or the writer queue has free room and uncaptured
    ///   blocks remain.
    /// - No active cursor yet, while an already-staged disk entry still owes its KV chain
    ///   (not backed off) and the writer queue has free room.
    pub(crate) fn has_ready_active_chain_write(&self) -> bool {
        let Some(disk) = self.disk.as_ref() else {
            return false;
        };
        if disk.tier.is_closed() {
            return false;
        }
        if let Some(cursor) = disk.engine.chain.as_ref() {
            let Some(entry) = self.store.get(cursor.id) else {
                return false;
            };
            let Some(copy) = entry.disk() else {
                return false;
            };
            if !copy.chain_owed {
                return false;
            }
            if cursor.in_flight.is_empty() && copy.landed {
                return true;
            }
            return disk.writable()
                && disk.tier.manager.has_block_room()
                && cursor.keys.len() > cursor.landed.saturating_add(cursor.in_flight.len());
        }
        disk.writable()
            && disk.tier.manager.has_block_room()
            && disk
                .engine
                .has_ready_chain_work(&self.store, Instant::now())
    }

    /// Advance persistence of 13-layer Global KV blocks owed by disk-backed states.
    pub fn chain_step(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        deadline: Instant,
    ) -> bool {
        self.chain_step_inner(coordinator, deadline, None)
    }

    /// Like [`Self::chain_step`], capping newly captured/enqueued KV blocks at `max_captures`
    /// once `deadline` elapses (used by throttled active-turn ticks so in-flight chains stream
    /// without saturating active decode latency).
    pub(crate) fn chain_step_bounded(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        deadline: Instant,
        max_captures: usize,
    ) -> bool {
        self.chain_step_inner(coordinator, deadline, Some(max_captures))
    }

    fn chain_step_inner(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        deadline: Instant,
        max_captures: Option<usize>,
    ) -> bool {
        if self.disk.as_ref().is_some_and(|d| d.tier.is_closed()) {
            return false;
        }
        let mut disk_only_lineages = self.snapshot_inflight_disk_only_lineages(true);
        let kv = KvPoolHandle::from_adapter(coordinator.full_adapter());
        let out = {
            let Some(disk) = self.disk.as_mut() else {
                return false;
            };
            let out = match max_captures {
                Some(cap) => {
                    disk.engine
                        .chain_step_with_cap(&mut self.store, &kv, deadline, Some(cap))
                }
                None => disk.engine.chain_step(&mut self.store, &kv, deadline),
            };
            disk.counters.invalidations += out.invalidations;
            disk.counters.offload_failures += out.offload_failures;
            out
        };
        let mut failed_ids = Vec::new();
        if let Some(id) = out.failed_id {
            self.spill_backoff.insert(id, spill_retry_after());
            failed_ids.push(id);
            if self.store.get(id).is_none()
                && let Some(lineage) = disk_only_lineages.remove(&id)
            {
                self.record_failed_spill_lineage(lineage);
            }
        }
        if out.step.failed || out.step.landed_all {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
        if out.step.landed_all {
            self.trim_ram_to_cap_inner(coordinator, None, &failed_ids);
        }
        out.step.enqueued > 0 || out.step.landed_all || out.step.failed
    }

    /// Advance one StateDisk tick (landings + owed Global KV chain + RAM cap enforcement).
    pub fn tick(&mut self, coordinator: &HybridKVCacheCoordinator, tick: Tick) -> bool {
        let mut disk_only_lineages =
            self.snapshot_inflight_disk_only_lineages(!matches!(tick, Tick::Poll));
        let kv = KvPoolHandle::from_adapter(coordinator.full_adapter());
        let (blob_polled, out) = {
            let Some(disk) = self.disk.as_mut() else {
                return false;
            };
            let blob_polled = disk.poll_async_blob_read();
            let kv_ref = (!disk.tier.is_closed()).then_some(&kv);
            let out = disk.engine.tick(&mut self.store, kv_ref, tick);
            disk.counters.offloads += out.state_landed_ok;
            disk.counters.invalidations += out.invalidations;
            disk.counters.offload_failures += out.offload_failures;
            (blob_polled, out)
        };
        let mut failed_ids = Vec::new();
        if let Some(id) = out.state_failed_id {
            self.spill_backoff.insert(id, spill_retry_after());
            failed_ids.push(id);
        }
        for id in out.chain_failed_ids {
            self.spill_backoff.insert(id, spill_retry_after());
            if !failed_ids.contains(&id) {
                failed_ids.push(id);
            }
        }
        for &id in &failed_ids {
            if self.store.get(id).is_none()
                && let Some(lineage) = disk_only_lineages.remove(&id)
            {
                self.record_failed_spill_lineage(lineage);
            }
        }
        if out.resync || out.progressed {
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
            self.sync_host_budget();
        }
        if out.state_landed_ok > 0 || out.progressed || self.ram_anchor_bytes() > self.ram_cap {
            self.trim_ram_to_cap_inner(coordinator, None, &failed_ids);
        }
        blob_polled || out.progressed || out.resync
    }

    /// Drive due background `WriteBehind` points with a caller-supplied demand predicate.
    pub fn step_write_behind_with_demand(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        now: f64,
        demand_bytes: u64,
        claim_waiting: bool,
        is_demanded: impl Fn(&Self, u64) -> bool,
    ) -> bool {
        let Some(disk) = self.disk.as_mut() else {
            return false;
        };
        let persistent = disk.tier.persistent;
        let mut behind = std::mem::take(&mut disk.write_behind);
        let settled = behind.step(
            self,
            now,
            demand_bytes,
            claim_waiting,
            persistent,
            |store, id| point_in_use(&store.store, persistent, id),
            is_demanded,
            |store, id, head| {
                let effective_head = head || store.is_prompt_head(id);
                store.persist_entry(coordinator, id, effective_head)
            },
        );
        if let Some(disk) = self.disk.as_mut() {
            disk.write_behind = behind;
        }
        settled
    }

    /// Drive due background `WriteBehind` points using in-flight copy-ahead demand comparison.
    pub fn step_write_behind(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        now: f64,
        demand_bytes: u64,
        claim_waiting: bool,
    ) -> bool {
        self.step_write_behind_with_demand(
            coordinator,
            now,
            demand_bytes,
            claim_waiting,
            |store, demand| {
                store
                    .disk
                    .as_ref()
                    .is_some_and(|d| d.engine.copying_ahead_bytes(&store.store) < demand)
            },
        )
    }

    /// Synchronously flush waiting `WriteBehind` points, pending relabels, and owed Global KV
    /// chains to SSD until `deadline`.
    pub fn flush_to_disk(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        deadline: Instant,
    ) -> bool {
        if let Some(disk) = self.disk.as_mut() {
            let _ = disk.cancel_and_drain_blob_read(deadline);
        }
        let min_tokens = write_behind_min_tokens();
        let entry_is_durable_on_disk = |this: &Self, entry: &Entry<MuseStateAnchor>| -> bool {
            entry.disk().is_some_and(|c| c.landed && !c.chain_owed)
                && this
                    .disk
                    .as_ref()
                    .is_some_and(|d| d.entry_disk_restorable(entry))
        };
        let now = Instant::now();
        let mut tried: HashSet<EntryId> = HashSet::new();
        let mut initially_durable: HashSet<EntryId> = HashSet::new();
        let mut durable_succeeded: HashSet<EntryId> = HashSet::new();
        // Snapshot every Ordinary entry's `(chain, extra_keys, depth)` before polling or
        // advancing writes: if a reclaimed disk-only tip fails its KV write and is removed
        // from `self.store`, `select_lineage_fallbacks` still has its lineage to persist the
        // deepest fitting RAM-only ancestor on its path (even alongside a durable sibling).
        let mut entry_lineages: HashMap<EntryId, FailedSpillLineage> = HashMap::new();
        for entry in self.store.entries() {
            if !entry.checkpoint() && !entry.chain().is_empty() {
                entry_lineages.insert(
                    entry.id(),
                    FailedSpillLineage {
                        chain: entry.chain().to_vec(),
                        extra_keys: entry.extra_keys().to_vec(),
                        depth: entry.depth(),
                    },
                );
            }
            if entry.disk().is_some() {
                if entry_is_durable_on_disk(self, entry) {
                    initially_durable.insert(entry.id());
                    durable_succeeded.insert(entry.id());
                } else {
                    tried.insert(entry.id());
                }
            }
        }

        // Prompt-junction anchors stay RAM-hot (`enqueue_write_behind: false`) during active
        // turns to avoid double-writing both junction and turn-end anchors to SSD. On clean
        // shutdown of a persistent tier, enqueue any unsuperseded RAM-only Ordinary tip (e.g.,
        // prefill-only turns) first; if a deeper tip is refused or fails without becoming
        // durable on SSD (e.g., exceeds the SSD tier limit), fall back to the deepest shallower
        // RAM-only Ordinary junction in that lineage that fits.
        let unqueued_tips: Vec<(EntryId, u32, bool)> = if self
            .disk
            .as_ref()
            .is_some_and(|d| d.writable() && d.tier.persistent)
        {
            self.store
                .entries()
                .filter_map(|entry| {
                    let id = entry.id();
                    if entry.checkpoint() || entry.ram().is_none() || entry.disk().is_some() {
                        return None;
                    }
                    let is_head = self.is_prompt_head(id);
                    if !is_head && self.store.superseded(id) {
                        return None;
                    }
                    let depth = u32::try_from(entry.depth()).ok()?;
                    if !is_head && (depth as usize) < min_tokens {
                        return None;
                    }
                    // Skip tips currently in `spill_backoff` when a shallower ancestor in the
                    // same lineage is already durably persisted (e.g., a second `flush_to_disk`
                    // inside `close_cache` after an earlier flush fell back to the junction),
                    // so retrying the backed-off tip cannot evict the durable fallback.
                    let backed_off = self
                        .spill_backoff
                        .get(&id)
                        .is_some_and(|&retry| now < retry);
                    if backed_off {
                        let chain_len = entry.chain().len();
                        let has_durable_ancestor = self.store.entries().any(|anc| {
                            let anc_len = anc.chain().len();
                            !anc.checkpoint()
                                && anc_len > 0
                                && anc_len < chain_len
                                && entry.chain()[..anc_len] == anc.chain()[..]
                                && initially_durable.contains(&anc.id())
                        });
                        if has_durable_ancestor {
                            return None;
                        }
                    }
                    Some((id, depth, is_head))
                })
                .collect()
        } else {
            Vec::new()
        };
        if !unqueued_tips.is_empty()
            && let Some(disk) = self.disk.as_mut()
        {
            let writable = disk.writable();
            let persistent = disk.tier.persistent;
            for (id, depth, is_head) in unqueued_tips {
                disk.write_behind.record_published(
                    &self.store,
                    writable,
                    persistent,
                    id,
                    depth,
                    0.0,
                    is_head,
                );
            }
        }
        let has_work = |this: &Self| {
            let Some(d) = this.disk.as_ref() else {
                return false;
            };
            let pending_write = d.writing() || d.engine.has_pending_relabels();
            let pending_discard = d.engine.has_pending_discard_cleanups();
            let owed_chain = this
                .store
                .entries()
                .any(|e| e.disk().is_some_and(|c| c.chain_owed));
            let waiting_wb = d.writable() && d.write_behind.snapshot().waiting > 0;
            pending_write || pending_discard || owed_chain || waiting_wb
        };
        let check_clean = |this: &Self| {
            let disk_ok = this.disk.as_ref().is_none_or(|d| {
                d.writable()
                    && !d.writing()
                    && !d.engine.has_pending_relabels()
                    && !d.engine.has_pending_discard_cleanups()
                    && !d.engine.has_exhausted_discard_cleanups()
                    && d.write_behind.snapshot().waiting == 0
            });
            let no_owed = !this
                .store
                .entries()
                .any(|e| e.disk().is_some_and(|c| c.chain_owed));
            disk_ok && no_owed
        };
        let select_lineage_fallbacks = |this: &Self,
                                        tried: &HashSet<EntryId>,
                                        initially_durable: &HashSet<EntryId>,
                                        durable_succeeded: &HashSet<EntryId>,
                                        entry_lineages: &HashMap<EntryId, FailedSpillLineage>|
         -> Vec<(EntryId, u32)> {
            if !this
                .disk
                .as_ref()
                .is_some_and(|d| d.writable() && d.tier.persistent)
            {
                return Vec::new();
            }
            let mut selected: Vec<(EntryId, u32)> = Vec::new();
            let mut selected_ids: HashSet<EntryId> = HashSet::new();
            let mut push_candidate = |id: EntryId, depth: u32| {
                if selected_ids.insert(id) {
                    selected.push((id, depth));
                }
            };

            // 1. Per-failed-tip lineage fallback: for each attempted Ordinary entry that did
            //    not become durable on SSD (including reclaimed disk-only tips removed from
            //    `self.store` upon write failure) AND any pre-flush / prior-flush erased
            //    qualifying lineage recorded in `this.failed_spill_lineages`, inspect
            //    strictly its snapshotted token-chain ancestors. Persist the deepest fitting
            //    untried RAM-only ancestor on *that refused tip's path* deeper than any
            //    ancestor on that same path that is already durable (so a durable divergent
            //    sibling branch never suppresses the shared prompt junction needed by the
            //    refused tip's branch).
            let mut failed_tip_ids: Vec<EntryId> = tried
                .iter()
                .copied()
                .filter(|tip_id| {
                    !durable_succeeded.contains(tip_id)
                        && !this
                            .store
                            .get(*tip_id)
                            .is_some_and(|e| entry_is_durable_on_disk(this, e))
                })
                .collect();
            failed_tip_ids.sort_unstable();
            let mut failed_lineages: Vec<&FailedSpillLineage> = Vec::new();
            for tip_id in failed_tip_ids {
                if let Some(lineage) = entry_lineages.get(&tip_id)
                    && !lineage.chain.is_empty()
                {
                    failed_lineages.push(lineage);
                }
            }
            for lineage in &this.failed_spill_lineages {
                if !lineage.chain.is_empty() {
                    failed_lineages.push(lineage);
                }
            }
            for lineage in failed_lineages {
                let tip_chain = &lineage.chain;
                let tip_extra_keys = &lineage.extra_keys;
                let tip_depth = lineage.depth;
                // Skip if a durable SSD entry already covers this exact chain at or beyond
                // `tip_depth` (e.g., an intermediate entry was reclaimed while its deeper
                // continuation succeeded on SSD).
                let covered_at_or_beyond = this.store.entries().any(|e| {
                    let e_id = e.id();
                    let e_len = e.chain().len();
                    !e.checkpoint()
                        && e_len >= tip_chain.len()
                        && e.depth() >= tip_depth
                        && e.chain()[..tip_chain.len()] == tip_chain[..]
                        && extra_keys_prefix_matches(
                            tip_extra_keys,
                            e.extra_keys(),
                            tip_chain.len(),
                        )
                        && (entry_is_durable_on_disk(this, e)
                            || (durable_succeeded.contains(&e_id)
                                && (tried.contains(&e_id) || !initially_durable.contains(&e_id))))
                });
                if covered_at_or_beyond {
                    continue;
                }
                let matches_tip_lineage = |anc: &Entry<MuseStateAnchor>| {
                    let anc_len = anc.chain().len();
                    !anc.checkpoint()
                        && anc_len > 0
                        && anc_len < tip_chain.len()
                        && anc.depth() < tip_depth
                        && tip_chain[..anc_len] == anc.chain()[..]
                        && extra_keys_prefix_matches(anc.extra_keys(), tip_extra_keys, anc_len)
                };
                let mut durable_depth = 0usize;
                for anc in this.store.entries() {
                    if !matches_tip_lineage(anc) {
                        continue;
                    }
                    let anc_id = anc.id();
                    let anc_len = anc.chain().len();
                    // An initially-durable ancestor that was evicted during this flush without
                    // being re-attempted does not cover the failed tip and stays eligible for
                    // one-shot re-persistence below.
                    let covers_tip_path = entry_is_durable_on_disk(this, anc)
                        || (durable_succeeded.contains(&anc_id)
                            && (tried.contains(&anc_id) || !initially_durable.contains(&anc_id)));
                    if covers_tip_path {
                        durable_depth = durable_depth.max(anc_len);
                    }
                }
                let deepest_fallback = this
                    .store
                    .entries()
                    .filter_map(|anc| {
                        if !matches_tip_lineage(anc) {
                            return None;
                        }
                        let anc_id = anc.id();
                        let anc_len = anc.chain().len();
                        if anc.ram().is_none()
                            || anc.disk().is_some()
                            || anc_len <= durable_depth
                            || tried.contains(&anc_id)
                        {
                            return None;
                        }
                        if durable_succeeded.contains(&anc_id)
                            && !initially_durable.contains(&anc_id)
                        {
                            return None;
                        }
                        // No `min_tokens` gate here: the refused deeper tip ALREADY qualified
                        // for SSD persistence, and fallbacks are enqueued with `head = true`.
                        let depth = u32::try_from(anc.depth()).ok()?;
                        Some((anc_len, anc_id, depth))
                    })
                    .max_by_key(|&(anc_len, anc_id, _)| (anc_len, anc_id));
                if let Some((_, anc_id, depth)) = deepest_fallback {
                    push_candidate(anc_id, depth);
                }
            }

            // 2. Also pick up any untried RAM-only Ordinary entry that became unsuperseded
            //    during this flush (e.g., a disk-only reclaimed descendant failed and was
            //    removed from `self.store`).
            for entry in this.store.entries() {
                let id = entry.id();
                if entry.checkpoint()
                    || entry.ram().is_none()
                    || entry.disk().is_some()
                    || entry.chain().is_empty()
                    || tried.contains(&id)
                    || durable_succeeded.contains(&id)
                {
                    continue;
                }
                let is_head = this.is_prompt_head(id);
                if !is_head && this.store.superseded(id) {
                    continue;
                }
                let Ok(depth) = u32::try_from(entry.depth()) else {
                    continue;
                };
                if !is_head && (depth as usize) < min_tokens {
                    continue;
                }
                push_candidate(id, depth);
            }

            selected
        };
        let enqueue_lineage_fallbacks = |this: &mut Self, selected: Vec<(EntryId, u32)>| -> bool {
            if selected.is_empty() {
                return false;
            }
            let Some(disk) = this.disk.as_mut() else {
                return false;
            };
            let before = disk.write_behind.snapshot().waiting;
            let writable = disk.writable();
            let persistent = disk.tier.persistent;
            for (id, depth) in selected {
                // Pass `head = true` so `StateDiskEngine::persist` does not skip a
                // fallback junction as `Unneeded` while its refused deeper tip still
                // resides in RAM (`store.superseded(id) == true`).
                disk.write_behind.record_published(
                    &this.store,
                    writable,
                    persistent,
                    id,
                    depth,
                    0.0,
                    true,
                );
            }
            disk.write_behind.snapshot().waiting > before
        };
        let finish_at_deadline = |this: &mut Self,
                                  tried: &HashSet<EntryId>,
                                  initially_durable: &HashSet<EntryId>,
                                  durable_succeeded: &HashSet<EntryId>,
                                  entry_lineages: &HashMap<EntryId, FailedSpillLineage>|
         -> bool {
            if this
                .disk
                .as_ref()
                .is_some_and(|d| d.writable() && d.tier.persistent)
            {
                let mut failed_ids: Vec<EntryId> = tried
                    .iter()
                    .copied()
                    .filter(|tip_id| {
                        !durable_succeeded.contains(tip_id)
                            && !this
                                .store
                                .get(*tip_id)
                                .is_some_and(|e| entry_is_durable_on_disk(this, e))
                    })
                    .collect();
                failed_ids.sort_unstable();
                for tip_id in failed_ids {
                    if let Some(lineage) = entry_lineages.get(&tip_id) {
                        this.record_failed_spill_lineage(lineage.clone());
                    }
                }
            }
            let pending_fallbacks = select_lineage_fallbacks(
                this,
                tried,
                initially_durable,
                durable_succeeded,
                entry_lineages,
            );
            check_clean(this) && pending_fallbacks.is_empty()
        };

        loop {
            let polled = self.poll_offload(coordinator);
            for entry in self.store.entries() {
                if entry_is_durable_on_disk(self, entry) {
                    durable_succeeded.insert(entry.id());
                }
            }
            if Instant::now() >= deadline {
                return finish_at_deadline(
                    self,
                    &tried,
                    &initially_durable,
                    &durable_succeeded,
                    &entry_lineages,
                );
            }
            if !has_work(self) {
                let fallbacks = select_lineage_fallbacks(
                    self,
                    &tried,
                    &initially_durable,
                    &durable_succeeded,
                    &entry_lineages,
                );
                let fallbacks_empty = fallbacks.is_empty();
                if enqueue_lineage_fallbacks(self, fallbacks) {
                    continue;
                }
                if fallbacks_empty
                    && self
                        .disk
                        .as_ref()
                        .is_some_and(|d| d.writable() && d.tier.persistent)
                {
                    self.failed_spill_lineages.clear();
                }
                return check_clean(self);
            }
            let (writable, writing, pending_discard) =
                self.disk.as_ref().map_or((false, false, false), |d| {
                    (
                        d.writable(),
                        d.writing() || d.engine.has_pending_relabels(),
                        d.engine.has_pending_discard_cleanups(),
                    )
                });
            if !writable && !writing && !pending_discard {
                return check_clean(self);
            }
            let wb_before = self
                .disk
                .as_ref()
                .map_or(0, |d| d.write_behind.snapshot().waiting);
            if let Some(disk) = self.disk.as_mut()
                && disk.writable()
            {
                let mut behind = std::mem::take(&mut disk.write_behind);
                let _ = behind.flush(self, |store, id, head| {
                    if tried.contains(&id)
                        && store.store.get(id).is_some_and(|e| e.disk().is_none())
                    {
                        // An earlier persist attempt in this flush already staged `id` and
                        // its async state or KV chain write failed (dropping `disk()`):
                        // settle as `Refused` instead of re-staging until deadline so
                        // `select_lineage_fallbacks` can persist a shallower fitting junction.
                        return PersistStatus::Refused;
                    }
                    let effective_head = head || store.is_prompt_head(id);
                    let status = store.persist_entry(coordinator, id, effective_head);
                    match status {
                        PersistStatus::Durable => {
                            tried.insert(id);
                            durable_succeeded.insert(id);
                        }
                        PersistStatus::Started | PersistStatus::Refused => {
                            tried.insert(id);
                        }
                        PersistStatus::Busy | PersistStatus::Unneeded => {}
                    }
                    status
                });
                if let Some(disk) = self.disk.as_mut() {
                    disk.write_behind = behind;
                }
            }
            let chained = self.chain_step(coordinator, deadline);
            let polled2 = self.poll_offload(coordinator);
            for entry in self.store.entries() {
                if entry_is_durable_on_disk(self, entry) {
                    durable_succeeded.insert(entry.id());
                }
            }
            let wb_after = self
                .disk
                .as_ref()
                .map_or(0, |d| d.write_behind.snapshot().waiting);
            if Instant::now() >= deadline {
                return finish_at_deadline(
                    self,
                    &tried,
                    &initially_durable,
                    &durable_succeeded,
                    &entry_lineages,
                );
            }
            if !has_work(self) {
                let fallbacks = select_lineage_fallbacks(
                    self,
                    &tried,
                    &initially_durable,
                    &durable_succeeded,
                    &entry_lineages,
                );
                let fallbacks_empty = fallbacks.is_empty();
                if enqueue_lineage_fallbacks(self, fallbacks) {
                    continue;
                }
                if fallbacks_empty
                    && self
                        .disk
                        .as_ref()
                        .is_some_and(|d| d.writable() && d.tier.persistent)
                {
                    self.failed_spill_lineages.clear();
                }
                return check_clean(self);
            }
            if polled || polled2 || chained || wb_after < wb_before {
                continue;
            }
            let Some(disk) = self.disk.as_ref() else {
                return check_clean(self);
            };
            if !disk.engine.await_landing(deadline) {
                return finish_at_deadline(
                    self,
                    &tried,
                    &initially_durable,
                    &durable_succeeded,
                    &entry_lineages,
                );
            }
        }
    }

    /// Flush waiting ordinary states (if persistent) and close the underlying `DiskTier`.
    pub fn close_cache(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        deadline: Instant,
    ) -> bool {
        if let Some(disk) = self.disk.as_mut() {
            let _ = disk.cancel_and_drain_blob_read(deadline);
        }
        let persistent = self.disk.as_ref().is_some_and(|d| d.tier.persistent);
        let mut all_flushed = true;
        if persistent {
            all_flushed = self.flush_to_disk(coordinator, deadline);
            if let Some(disk) = self.disk.as_mut() {
                disk.engine.note_abandoned_discard_cleanups();
            }
        }
        if let Some(disk) = self.disk.as_ref() {
            all_flushed &= disk.close_within(deadline);
        }
        let _ = self.poll_offload(coordinator);
        if !persistent {
            if let Some(disk) = self.disk.as_mut() {
                disk.engine.strip_disk_copies(&mut self.store);
            }
            self.spill_backoff.clear();
            self.failed_spill_lineages.clear();
            self.prune_entry_tracking();
            self.sync_marks(coordinator);
        }
        self.sync_host_budget();
        let cleanups_ok = self
            .disk
            .as_ref()
            .is_none_or(|d| !d.engine.has_exhausted_discard_cleanups());
        all_flushed && cleanups_ok
    }

    /// Load an entry's [`MuseStateAnchor`] from RAM (O(1) clone) or SSD (via the single
    /// reusable host staging buffer). Returns `Some((anchor, from_ssd))`.
    pub fn load_anchor(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        id: EntryId,
    ) -> Option<(MuseStateAnchor, bool)> {
        self.load_anchor_with_guard(coordinator, id, || false)
    }

    /// Finalize an anchor decoded from SSD (whether via off-thread blob reader or
    /// synchronous `read_into_staging`): attach host budget, record `ssd_hits`, refresh
    /// Group 0 KV chain LRU, and update draft-window presence tracking.
    pub fn finalize_loaded_ssd_anchor(
        &mut self,
        id: EntryId,
        anchor: MuseStateAnchor,
        touch_kv_chain: bool,
    ) -> MuseStateAnchor {
        let has_dw_span = self
            .resolve_geometry()
            .is_some_and(|g| g.draft_window_span_bytes > 0);
        if let Some(dw) = anchor.draft_window.as_ref() {
            dw.attach_to(&self.host_budget);
        }
        if let Some(disk) = self.disk.as_mut() {
            disk.counters.ssd_hits += 1;
            if touch_kv_chain && let Some(entry) = self.store.get(id) {
                disk.engine.touch_kv_chain(entry);
            }
        }
        if has_dw_span {
            self.adopted_unverified_window.remove(&id);
            if anchor.draft_window.is_none() {
                self.entries_missing_draft_window.insert(id);
            } else {
                self.entries_missing_draft_window.remove(&id);
            }
        }
        anchor
    }

    /// Like [`Self::load_anchor`], checking `should_abort_ssd_decode` before waiting on staging
    /// and immediately before decoding out of the staging buffer.
    pub fn load_anchor_with_guard(
        &mut self,
        coordinator: &HybridKVCacheCoordinator,
        id: EntryId,
        should_abort_ssd_decode: impl Fn() -> bool,
    ) -> Option<(MuseStateAnchor, bool)> {
        if let Some(ram) = self.store.get(id).and_then(Entry::ram).cloned() {
            self.ram_hits += 1;
            if let Some(disk) = self.disk.as_ref() {
                disk.engine.touch_entry(&self.store, id);
            }
            return Some((ram, false));
        }
        if should_abort_ssd_decode() {
            return None;
        }
        if let Some(disk) = self.disk.as_mut() {
            let _ = disk.poll_async_blob_read();
        }
        let _read_wait = self.disk.as_ref()?.engine.acquire_read_wait();
        let deadline = Instant::now()
            + Duration::from_secs_f64(crate::engine::governor::wait::RESOURCE_WAIT_SECONDS);
        loop {
            if self.disk.as_ref().is_some_and(|d| d.engine.staging_free()) {
                break;
            }
            if self
                .disk
                .as_ref()
                .is_some_and(MuseStateDisk::has_in_flight_blob_read)
            {
                if crate::engine::governor::governor::cancelled() || should_abort_ssd_decode() {
                    return None;
                }
                let waited = self.disk.as_mut()?.wait_blob_read_slice(deadline);
                if !waited {
                    return None;
                }
                if let Some(anchor) = self
                    .disk
                    .as_mut()
                    .and_then(|d| d.clone_completed_blob_read_for_entry(id))
                {
                    return Some((self.finalize_loaded_ssd_anchor(id, anchor, true), true));
                }
                continue;
            }
            let disk = self.disk.as_ref()?;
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
        let decoded = {
            let disk = self.disk.as_mut()?;
            disk.counters.sync_blob_reads += 1;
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
        decoded.map(|anchor| (self.finalize_loaded_ssd_anchor(id, anchor, false), true))
    }

    /// Adopt complete `(state blob + 13-layer Global KV chain)` entries from a persistent tier
    /// on startup.
    pub fn adopt_all(&mut self) -> u64 {
        self.adopt_all_with_tokenizer(None)
    }

    /// Adopt complete `(state blob + 13-layer Global KV chain)` entries from a persistent tier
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
                crate::disk_tier::state_disk::seed_adopted_history(&self.store, tokenizer, false);
            }
        }
        self.sync_host_budget();
        adopted
    }
}

// ---------------------------------------------------------------------------
// Async SSD restore ticket (`HybridSchedulerBackend::RestoreTicket`)
// ---------------------------------------------------------------------------

/// Off-thread state-blob read phase paired alongside Group 0's `ChainPrefetch` inside
/// [`MuseRestore`] so reading the ~78 MiB SWA + draft blob never stalls the model thread.
pub enum MuseBlobRestore {
    /// Anchor is already in RAM (or not needed / cold fallback).
    NotNeeded,
    /// Anchor is disk-only and waiting for the single StateDisk staging buffer to become free.
    WaitingForStaging { id: EntryId, depth: usize },
    /// Off-thread worker is reading and decoding `id` into the staging buffer.
    Reading {
        id: EntryId,
        depth: usize,
        read_id: u64,
        cancel: Arc<AtomicBool>,
    },
    /// Off-thread worker finished reading and decoding `id`'s anchor; host bytes
    /// are charged via `lease` into `HostBudgetAccount` until consumed or dropped.
    Ready {
        id: EntryId,
        depth: usize,
        anchor: MuseStateAnchor,
        lease: Option<RetainedRestoreLease>,
    },
    /// Decoded anchor was dropped while waiting for Group 1 SWA headroom because
    /// another SWA-blocked restore already holds the single budgeted retained-anchor
    /// slot; re-reads off-thread only once SWA headroom returns.
    DeferredForSwa { id: EntryId, depth: usize },
    /// Off-thread blob read failed, timed out, or entry disappeared.
    Failed,
}

/// Async SSD restore ticket for `HybridSchedulerBackend::RestoreTicket` (`TurnStatus::WaitingForSsd`).
pub struct MuseRestore {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) phase: MuseRestorePhase,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub phase: MuseRestorePhase,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) blob: MuseBlobRestore,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub blob: MuseBlobRestore,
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
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) swa_wait_since: Option<Instant>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub swa_wait_since: Option<Instant>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) swa_retry_after: Option<Instant>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub swa_retry_after: Option<Instant>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) swa_needed_blocks: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub swa_needed_blocks: u32,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) swa_deferred_rereads: u8,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub swa_deferred_rereads: u8,
}

impl Drop for MuseRestore {
    fn drop(&mut self) {
        let _ = self.cancel_blob_read();
    }
}

pub enum MuseRestorePhase {
    Reading(ChainPrefetch),
    Landed(ChainPrefetch),
    /// Global KV chain is hot, but the anchor is disk-only while the single StateDisk staging
    /// buffer is held by an in-flight SSD write (or waiting to start its off-thread read).
    WaitingForStaging,
    /// Global KV chain is hot (or staging wait cleared); ready once `blob` finishes.
    StagingReady,
    Lost,
    Cold,
}

impl MuseRestore {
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
        let kv_ready = !matches!(
            self.phase,
            MuseRestorePhase::Reading(_) | MuseRestorePhase::WaitingForStaging
        );
        let blob_ready = !matches!(
            self.blob,
            MuseBlobRestore::WaitingForStaging { .. } | MuseBlobRestore::Reading { .. }
        );
        let swa_timed_out = self.swa_wait_since.is_some_and(|since| {
            since.elapsed().as_secs_f64() >= crate::engine::governor::wait::RESOURCE_WAIT_SECONDS
        });
        let swa_ready = swa_timed_out || self.swa_retry_after.is_none_or(|at| Instant::now() >= at);
        kv_ready && blob_ready && swa_ready
    }

    pub(crate) fn cancel_blob_read(&mut self) -> Option<u64> {
        let read_id = if let MuseBlobRestore::Reading {
            read_id, cancel, ..
        } = &self.blob
        {
            cancel.store(true, Ordering::Release);
            Some(*read_id)
        } else {
            None
        };
        self.blob = MuseBlobRestore::NotNeeded;
        read_id
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn take_ready_blob(
        &mut self,
    ) -> Option<(
        EntryId,
        usize,
        MuseStateAnchor,
        Option<RetainedRestoreLease>,
    )> {
        if matches!(self.blob, MuseBlobRestore::Ready { .. }) {
            let MuseBlobRestore::Ready {
                id,
                depth,
                anchor,
                lease,
            } = std::mem::replace(&mut self.blob, MuseBlobRestore::NotNeeded)
            else {
                return None;
            };
            Some((id, depth, anchor, lease))
        } else {
            None
        }
    }

    pub(crate) fn take_deferred_for_swa(&mut self) -> Option<(EntryId, usize)> {
        if matches!(self.blob, MuseBlobRestore::DeferredForSwa { .. }) {
            let MuseBlobRestore::DeferredForSwa { id, depth } =
                std::mem::replace(&mut self.blob, MuseBlobRestore::NotNeeded)
            else {
                return None;
            };
            Some((id, depth))
        } else {
            None
        }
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
            MuseRestorePhase::Reading(p) | MuseRestorePhase::Landed(p) => p.held_blocks(),
            MuseRestorePhase::WaitingForStaging
            | MuseRestorePhase::StagingReady
            | MuseRestorePhase::Lost
            | MuseRestorePhase::Cold => 0,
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
            phase: MuseRestorePhase::Reading(prefetch),
            blob: MuseBlobRestore::NotNeeded,
            cache_salt,
            is_preemption_replay: false,
            retried: false,
            parked_at: Instant::now(),
            read_wait: None,
            read_wait_since: None,
            swa_wait_since: None,
            swa_retry_after: None,
            swa_needed_blocks: 0,
            swa_deferred_rereads: 0,
        }
    }

    pub(crate) fn reading_with_blob(
        prefetch: ChainPrefetch,
        cache_salt: u64,
        blob: MuseBlobRestore,
        read_wait: Option<ReadWait>,
        read_wait_since: Option<f64>,
    ) -> Self {
        Self {
            phase: MuseRestorePhase::Reading(prefetch),
            blob,
            cache_salt,
            is_preemption_replay: false,
            retried: false,
            parked_at: Instant::now(),
            read_wait,
            read_wait_since,
            swa_wait_since: None,
            swa_retry_after: None,
            swa_needed_blocks: 0,
            swa_deferred_rereads: 0,
        }
    }

    pub(crate) fn blob_only(
        cache_salt: u64,
        blob: MuseBlobRestore,
        read_wait: Option<ReadWait>,
        read_wait_since: Option<f64>,
        is_preemption_replay: bool,
    ) -> Self {
        let phase = if matches!(blob, MuseBlobRestore::WaitingForStaging { .. }) {
            MuseRestorePhase::WaitingForStaging
        } else {
            MuseRestorePhase::StagingReady
        };
        Self {
            phase,
            blob,
            cache_salt,
            is_preemption_replay,
            retried: false,
            parked_at: Instant::now(),
            read_wait,
            read_wait_since,
            swa_wait_since: None,
            swa_retry_after: None,
            swa_needed_blocks: 0,
            swa_deferred_rereads: 0,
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
            phase: MuseRestorePhase::WaitingForStaging,
            blob: MuseBlobRestore::NotNeeded,
            cache_salt,
            is_preemption_replay,
            retried: false,
            parked_at: Instant::now(),
            read_wait,
            read_wait_since: Some(read_wait_since),
            swa_wait_since: None,
            swa_retry_after: None,
            swa_needed_blocks: 0,
            swa_deferred_rereads: 0,
        }
    }
}

/// Start an async Group 0 (13-layer Full attention) KV chain prefetch for text-only `tokens`.
pub fn start_global_chain_prefetch(
    coordinator: &mut HybridKVCacheCoordinator,
    tokens: &[u32],
    depth: usize,
    cache_salt: u64,
    state_key: Option<ColdCacheKey>,
) -> Option<ChainPrefetchStart> {
    start_global_chain_prefetch_with_extra_keys(
        coordinator,
        tokens,
        &[],
        depth,
        cache_salt,
        state_key,
    )
}

/// Per-block `extra_keys`-aware variant of [`start_global_chain_prefetch`].
pub fn start_global_chain_prefetch_with_extra_keys(
    coordinator: &mut HybridKVCacheCoordinator,
    tokens: &[u32],
    extra_keys: &[Vec<u64>],
    depth: usize,
    cache_salt: u64,
    state_key: Option<ColdCacheKey>,
) -> Option<ChainPrefetchStart> {
    let adapter = coordinator.full_adapter_mut();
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

/// Poll a `ChainPrefetch` inside a [`MuseRestore`] within the pass's upload budget.
pub fn poll_restore_ticket(
    coordinator: &HybridKVCacheCoordinator,
    restore: &mut MuseRestore,
    uploads: &mut RestoreUploadBudget,
) {
    let MuseRestorePhase::Reading(prefetch) = &mut restore.phase else {
        return;
    };
    let polled = coordinator
        .full_adapter()
        .poll_chain_prefetch(prefetch, uploads);
    if polled == ChainPrefetchPoll::Pending {
        return;
    }
    let MuseRestorePhase::Reading(prefetch) =
        std::mem::replace(&mut restore.phase, MuseRestorePhase::Cold)
    else {
        return;
    };
    if matches!(polled, ChainPrefetchPoll::Landed { .. }) {
        restore.phase = MuseRestorePhase::Landed(prefetch);
    } else {
        drop(prefetch);
        restore.phase = MuseRestorePhase::Lost;
    }
}

// ---------------------------------------------------------------------------
// Persistent Identity, Open, Capture, Restore, and Rolling Checkpoints
// ---------------------------------------------------------------------------

/// Deterministic backend + GPU architecture tag so Metal, CUDA, and CPU caches
/// (and different GPU generations / SM capabilities) never collide.
pub fn backend_arch_tag() -> String {
    if crate::accelerator::cuda_ops_available() {
        let mut major = 0i32;
        let mut minor = 0i32;
        // SAFETY: probe writes two scalar i32s through valid pointers.
        let sm = if unsafe { mlx_sys::mlx_cuda_compute_capability(&mut major, &mut minor) }
            && major > 0
        {
            format!("sm{major}{minor}")
        } else {
            "unknown".to_string()
        };
        // SAFETY: pure read-only FFI getter returning active CUDA device SM count (or 0).
        let sms = unsafe { mlx_sys::mlx_cuda_sm_count() }.max(0) as u32;
        format!("cuda:{sm}:sms={sms}")
    } else if crate::accelerator::host_has_metal() {
        // SAFETY: pure read-only process-cached FFI getters.
        let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() }.max(0) as u32;
        let cores = unsafe { mlx_sys::mlx_gpu_core_count() }.max(0) as u32;
        let nax = u8::from(unsafe { mlx_sys::mlx_metal_is_nax_available() });
        format!("metal:gen={gpu_gen}:cores={cores}:nax={nax}")
    } else {
        "cpu".to_string()
    }
}

/// Deterministic tag for the effective paged-attention query precision policy
/// (`int8@<from>` when INT8 queries are active from position `<from>`, else `bf16`).
pub fn query_precision_tag(int8_query_from: Option<u32>) -> String {
    match int8_query_from {
        Some(from) => format!("int8@{from}"),
        None => "bf16".to_string(),
    }
}

/// Resolve the effective INT8-query threshold for Group 0 (`coordinator.full_adapter()`)
/// under `activations`. Mirrors `int8_queries_from` so `activations: bf16` never shares a
/// persistent SSD prefix namespace with INT8-query arithmetic (`auto`), while identical
/// effective `bf16` modes still share the same `bf16` tag.
pub fn resolved_int8_query_from(
    coordinator: &HybridKVCacheCoordinator,
    activations: Activations,
) -> Option<u32> {
    if activations != Activations::Auto {
        return None;
    }
    let full = coordinator.full_adapter();
    if full.activations() == Activations::Auto {
        return full.int8_queries_from();
    }
    if full.layer_kv_pool().cache_dtype() != MetalDtype::Int8
        || !matches!(full.layer_kv_pool().config().head_size, 128 | 256)
    {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: pure read-only process-cached FFI getter.
        let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
        mlx_paged_attn::prefill_plan::int8_query_from(gpu_gen)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Compute separate deterministic `kv_fp` and `state_fp` (`PersistentIdentity`) for a
/// Muse-Glimmer checkpoint + Group 0 KV geometry + effective query activation mode
/// (`activations` / INT8 query threshold) + backend/GPU/arith epoch + optional DFlash2
/// draft fusion fingerprint.
///
/// Swapping or detaching DFlash2 changes `state_fp` (and `namespace`) without altering
/// `kv_fp`, so Group 0's 13-layer Global KV chains remain valid across draft swaps.
#[allow(clippy::too_many_arguments)]
pub fn compute_persistent_identity(
    config: &MuseGlimmerConfig,
    config_json: &[u8],
    coordinator: &HybridKVCacheCoordinator,
    geometry: &MuseStateGeometry,
    activations: Activations,
    files: CheckpointFiles<'_>,
    weights: &WeightsResident,
    guard: &CheckpointLoadGuard<'_>,
    draft_fusion_fp: Option<&[u8]>,
) -> Option<PersistentIdentity> {
    let full_layers = full_layer_count(config);
    if full_layers == 0 || full_layers != coordinator.full_adapter().layer_kv_pool().num_layers() {
        return None;
    }
    let num_layers = u64::try_from(full_layers).ok()?;
    let num_kv_heads = u64::try_from(config.text_config.num_key_value_heads).ok()?;
    let head_size = u64::try_from(config.text_config.head_dim).ok()?;
    let block_size = u64::from(coordinator.full_adapter().block_size());
    if block_size == 0 {
        return None;
    }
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
    let q_tag = query_precision_tag(resolved_int8_query_from(coordinator, activations));
    let arch_tag = backend_arch_tag();
    let arith_ver = resolved_forward_arith_version();
    let tier_geo = ColdTierGeometry {
        block_size,
        num_layers,
        num_kv_heads,
        head_size,
        cache_dtype: format!(
            "{}:{layout_tag}:{arch_tag}:q={q_tag}:arith={arith_ver}",
            geometry.kv_format.as_str()
        ),
    };
    let kv_fp =
        build_model_fingerprint("muse_glimmer", files, Some(config_json), &tier_geo, weights)?;
    if !guard.stable_after_fingerprint() {
        return None;
    }
    let state_desc = geometry.geometry_string();
    let state_fp = if let Some(draft_fp) = draft_fusion_fp {
        ColdCacheFingerprint::from_components([
            b"muse-state-fp:v1".as_slice(),
            kv_fp.as_bytes().as_slice(),
            state_desc.as_bytes(),
            b"dflash2-draft:v1".as_slice(),
            draft_fp,
        ])
    } else {
        ColdCacheFingerprint::from_components([
            b"muse-state-fp:v1".as_slice(),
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

/// Deterministic test/path-based `PersistentIdentity` (for tests without a
/// `CheckpointLoadGuard` or `WeightsResident`).
#[cfg(any(test, feature = "test-hooks"))]
pub fn compute_path_identity(
    model_dir: &Path,
    config_json: &[u8],
    coordinator: &HybridKVCacheCoordinator,
    geometry: &MuseStateGeometry,
    int8_query_from: Option<u32>,
    draft_fusion_fp: Option<&[u8]>,
) -> Option<PersistentIdentity> {
    let arith_ver = resolved_forward_arith_version();
    compute_path_identity_with_arith(
        model_dir,
        config_json,
        coordinator,
        geometry,
        int8_query_from,
        &arith_ver,
        draft_fusion_fp,
    )
}

/// Like [`compute_path_identity`], allowing tests to supply an explicit
/// forward-arithmetic epoch tag (e.g. comparing CUDA NVFP4 math modes).
#[cfg(any(test, feature = "test-hooks"))]
pub fn compute_path_identity_with_arith(
    model_dir: &Path,
    config_json: &[u8],
    coordinator: &HybridKVCacheCoordinator,
    geometry: &MuseStateGeometry,
    int8_query_from: Option<u32>,
    arith_ver: &str,
    draft_fusion_fp: Option<&[u8]>,
) -> Option<PersistentIdentity> {
    let canon = model_dir
        .canonicalize()
        .unwrap_or_else(|_| model_dir.to_path_buf());
    let arch_tag = backend_arch_tag();
    let q_tag = query_precision_tag(int8_query_from);
    let kv_fp = ColdCacheFingerprint::from_components([
        b"muse-path-kv:v2".as_slice(),
        canon.to_string_lossy().as_bytes(),
        config_json,
        geometry.kv_format.as_str().as_bytes(),
        arch_tag.as_bytes(),
        q_tag.as_bytes(),
        arith_ver.as_bytes(),
        &coordinator.full_adapter().block_size().to_le_bytes(),
    ]);
    let state_desc = geometry.geometry_string();
    let state_fp = if let Some(draft_fp) = draft_fusion_fp {
        ColdCacheFingerprint::from_components([
            b"muse-state-fp:v1".as_slice(),
            kv_fp.as_bytes().as_slice(),
            state_desc.as_bytes(),
            b"dflash2-draft:v1".as_slice(),
            draft_fp,
        ])
    } else {
        ColdCacheFingerprint::from_components([
            b"muse-state-fp:v1".as_slice(),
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

/// Open Muse-Glimmer's StateDisk tier with queue depth 32 and wire landing wakeups for `model_id`.
///
/// Pass `identity = Some(...)` for persistent tiers or `None` for temporary tiers;
/// call `disk.cold_tier_context()` to obtain the `ColdContextBacking::StateOnly` context
/// for Group 0 (`coordinator.full_adapter_mut().set_cold_tier(...)`).
pub fn open_muse_state_disk(
    options: &DiskTierOptions,
    identity: Option<PersistentIdentity>,
    geometry: MuseStateGeometry,
    model_id: u64,
) -> Result<Option<MuseStateDisk>> {
    open_muse_state_disk_with_lazy_identity(options, move || identity, geometry, model_id)
        .map(|opt| opt.map(|(_ctx, disk)| disk))
}

/// Like [`open_muse_state_disk`], evaluating `identity` lazily only when
/// `options.reads_identity()` is true, and returning `(ColdTierContext, MuseStateDisk)`.
pub fn open_muse_state_disk_with_lazy_identity(
    options: &DiskTierOptions,
    identity: impl FnOnce() -> Option<PersistentIdentity>,
    geometry: MuseStateGeometry,
    model_id: u64,
) -> Result<Option<(ColdTierContext, MuseStateDisk)>> {
    let state_bytes = geometry.payload_bytes();
    if state_bytes == 0 {
        return Ok(None);
    }
    let global_block_bytes = geometry.global_block_bytes;
    let Some(tier) = open_disk_tier_with_queue_depth(
        options,
        identity,
        state_bytes,
        Some(MUSE_COLD_QUEUE_DEPTH),
    ) else {
        return Ok(None);
    };
    let mut disk = MuseStateDisk::new(Arc::clone(&tier), geometry, global_block_bytes)?;
    disk.wake_model_on_landing(model_id);
    let context = disk.cold_tier_context();
    Ok(Some((context, disk)))
}

/// Register Group 0 (13 Full NoPE layers) committed blocks up to `boundary` in the prefix cache
/// with optional per-block `extra_keys_per_block`.
pub fn register_full_committed_blocks(
    coordinator: &mut HybridKVCacheCoordinator,
    seq_id: SeqId,
    boundary: u32,
    extra_keys_per_block: &[Vec<u64>],
    cache_salt: u64,
) -> Result<()> {
    let full = coordinator.full_adapter_mut();
    full.activate_request(seq_id).map_err(Error::from_reason)?;
    let bs = full.block_size().max(1) as usize;
    let num_blocks = (boundary as usize) / bs;
    if num_blocks == 0 {
        return Ok(());
    }
    let owned_keys;
    let keys: &[Vec<u64>] = if extra_keys_per_block.len() >= num_blocks {
        &extra_keys_per_block[..num_blocks]
    } else {
        owned_keys = (0..num_blocks)
            .map(|b| extra_keys_per_block.get(b).cloned().unwrap_or_default())
            .collect::<Vec<_>>();
        &owned_keys
    };
    full.register_committed_blocks(boundary as usize, keys, cache_salt)
        .map_err(Error::from_reason)
}

/// Capture Group 1 (39 SWA-2048 layers) raw physical blocks at block-aligned `boundary` via
/// [`HybridKVCacheCoordinator::read_sliding_raw_blocks_flat_for`] and bundle with an optional
/// validated [`PackedDraftWindow`].
pub fn capture_muse_state_anchor(
    coordinator: &mut HybridKVCacheCoordinator,
    seq_id: SeqId,
    boundary: u32,
    geometry: &MuseStateGeometry,
    draft_window: Option<PackedDraftWindow>,
) -> Result<MuseStateAnchor> {
    if geometry.block_size == 0 || boundary == 0 || !boundary.is_multiple_of(geometry.block_size) {
        return Err(Error::from_reason(format!(
            "capture_muse_state_anchor: invalid boundary {boundary} for block_size {}",
            geometry.block_size
        )));
    }
    coordinator
        .eval_pending_pool_writes_all()
        .map_err(Error::from_reason)?;
    let swa_data: Arc<Vec<u8>> = if geometry.swa_span_bytes > 0 {
        let expected_bytes = geometry.live_swa_bytes(boundary)?;
        let flat = coordinator
            .read_sliding_raw_blocks_flat_for(seq_id, boundary)
            .map_err(Error::from_reason)?;
        if flat.len() != expected_bytes {
            return Err(Error::from_reason(format!(
                "capture_muse_state_anchor: read {} SWA bytes, expected {expected_bytes} at boundary {boundary}",
                flat.len()
            )));
        }
        Arc::new(flat)
    } else {
        Arc::new(Vec::new())
    };
    let validated_dw = draft_window.and_then(|dw| {
        if geometry.draft_window_span_bytes > 0
            && dw.width as usize == geometry.draft_window_width
            && dw.slots as usize == geometry.draft_window_slots
            && dw.is_complete_for(boundary)
        {
            Some(dw)
        } else {
            tracing::debug!(
                seq_id,
                boundary,
                dw_width = dw.width,
                dw_slots = dw.slots,
                dw_begin = dw.begin,
                dw_end = dw.end,
                "capture_muse_state_anchor: dropping draft window that does not match boundary/geometry"
            );
            None
        }
    });
    let cached_bytes = (swa_data.len() as u64)
        .saturating_add(validated_dw.as_ref().map_or(0, |d| d.bytes.len() as u64));
    Ok(MuseStateAnchor {
        swa_data,
        draft_window: validated_dw,
        cached_bytes,
    })
}

/// Restore Group 1 (39 SWA-2048 layers) raw physical blocks onto `seq_id` at block-aligned
/// `boundary` via [`HybridKVCacheCoordinator::restore_sliding_raw_blocks_flat_for`], returning
/// the anchor's cloned optional [`PackedDraftWindow`].
///
/// Caller must have already restored Group 0 (13 Full NoPE layers) at `boundary`.
pub fn restore_muse_state_anchor(
    coordinator: &mut HybridKVCacheCoordinator,
    seq_id: SeqId,
    prompt_tokens: &[u32],
    boundary: u32,
    geometry: &MuseStateGeometry,
    anchor: &MuseStateAnchor,
) -> Result<Option<PackedDraftWindow>> {
    if geometry.block_size == 0
        || boundary == 0
        || !boundary.is_multiple_of(geometry.block_size)
        || (boundary as usize) > prompt_tokens.len()
    {
        return Err(Error::from_reason(format!(
            "restore_muse_state_anchor: invalid boundary {boundary} for block_size {} prompt_len {}",
            geometry.block_size,
            prompt_tokens.len()
        )));
    }
    if geometry.swa_span_bytes > 0 {
        let expected_bytes = geometry.live_swa_bytes(boundary)?;
        if anchor.swa_data.len() != expected_bytes {
            return Err(Error::from_reason(format!(
                "restore_muse_state_anchor: anchor SWA byte length {} != expected {expected_bytes} at boundary {boundary}",
                anchor.swa_data.len()
            )));
        }
        coordinator
            .restore_sliding_raw_blocks_flat_for(seq_id, prompt_tokens, boundary, &anchor.swa_data)
            .map_err(Error::from_reason)?;
    }
    Ok(anchor.draft_window.clone())
}

/// Compute rolling 4,096-token checkpoints up to 1M context plus the deepest block-aligned
/// prompt boundary (replacing the old 4K anchor ceiling in `cold_sidecar.rs`).
pub fn planned_rolling_checkpoints(prompt_len: usize, block_size: u32) -> Vec<usize> {
    let bs = block_size.max(1) as usize;
    let capped = prompt_len.min(MUSE_MAX_ROLLING_CONTEXT);
    let deepest = (capped / bs) * bs;
    if deepest == 0 {
        return Vec::new();
    }
    let interval = checkpoint_interval_tokens() as usize;
    let step = if interval == 0 {
        bs
    } else {
        interval.next_multiple_of(bs)
    };
    let mut out = Vec::new();
    let mut boundary = step;
    while boundary < deepest {
        out.push(boundary);
        match boundary.checked_add(step) {
            Some(next) => boundary = next,
            None => break,
        }
    }
    if out.last().copied() != Some(deepest) {
        out.push(deepest);
    }
    out
}

/// Convenience helper for `HybridSchedulerBackend::extra_prefill_breaks`: rolling checkpoints
/// strictly inside `(cached_prefix, prompt_tokens)` plus the prompt's deepest block-aligned
/// junction strictly before the final prompt token.
pub fn planned_rolling_checkpoints_after(
    prompt_tokens: u32,
    cached_prefix: u32,
    block_size: u32,
) -> Vec<u32> {
    let bs = block_size.max(1);
    if prompt_tokens <= cached_prefix {
        return Vec::new();
    }
    let mut breaks: Vec<u32> = planned_rolling_checkpoints(prompt_tokens as usize, bs)
        .into_iter()
        .filter_map(|b| u32::try_from(b).ok())
        .filter(|&b| b > cached_prefix && b < prompt_tokens)
        .collect();
    let junction = (prompt_tokens.saturating_sub(1) / bs) * bs;
    if junction > cached_prefix && junction > 0 && breaks.last().copied() != Some(junction) {
        breaks.push(junction);
        breaks.sort_unstable();
        breaks.dedup();
    }
    breaks
}

// ---------------------------------------------------------------------------
// Compressed Strict-Prefix Tree for O(N) `trim_ram_to_cap_inner`
// ---------------------------------------------------------------------------

struct TrimPrefixNode {
    depth: usize,
    parent: Option<usize>,
    /// `(child_chain[self.depth], child_node_idx)` for each direct child in the compressed tree.
    children: Vec<(u64, usize)>,
    live_count: usize,
    durable_count: usize,
    sub_live: usize,
    sub_durable: usize,
    /// Number of strict descendant nodes `v` with `live_count[v] > 0 && sub_durable[v] > 0`.
    two_gen_count: usize,
    /// True iff at least one child subtree is live and all live child subtrees share the same
    /// `child_chain[self.depth]`.
    superseded: bool,
}

/// Compressed strict-prefix forest of non-empty-chain `Ordinary` entries used by
/// [`MuseStateStore::trim_ram_to_cap_inner`] to evaluate `superseded`,
/// `has_deeper_restorable_descendant`, and `has_two_gen_restorable_descendant` in O(1)
/// with O(H) incremental updates on removal.
struct TrimPrefixTree {
    nodes: Vec<TrimPrefixNode>,
    /// Maps each non-empty-chain Ordinary `EntryId` to `(node_idx, durably_backed)`.
    entries: HashMap<EntryId, (usize, bool)>,
}

impl TrimPrefixTree {
    fn build<'a>(items: impl IntoIterator<Item = (EntryId, &'a [u64], bool)>) -> Self {
        let mut sorted: Vec<(EntryId, &'a [u64], bool)> = items
            .into_iter()
            .filter(|(_, chain, _)| !chain.is_empty())
            .collect();
        if sorted.is_empty() {
            return Self {
                nodes: Vec::new(),
                entries: HashMap::new(),
            };
        }
        sorted.sort_unstable_by(|a, b| a.1.cmp(b.1));

        let mut nodes: Vec<TrimPrefixNode> = Vec::new();
        let mut unique_chains: Vec<&'a [u64]> = Vec::new();
        let mut entries: HashMap<EntryId, (usize, bool)> = HashMap::with_capacity(sorted.len());

        for (id, chain, durable) in sorted {
            let node_idx = if unique_chains.last().copied() == Some(chain) {
                nodes.len() - 1
            } else {
                let idx = nodes.len();
                unique_chains.push(chain);
                nodes.push(TrimPrefixNode {
                    depth: chain.len(),
                    parent: None,
                    children: Vec::new(),
                    live_count: 0,
                    durable_count: 0,
                    sub_live: 0,
                    sub_durable: 0,
                    two_gen_count: 0,
                    superseded: false,
                });
                idx
            };
            nodes[node_idx].live_count += 1;
            if durable {
                nodes[node_idx].durable_count += 1;
            }
            debug_assert!(
                !entries.contains_key(&id),
                "duplicate EntryId {id} in TrimPrefixTree"
            );
            entries.insert(id, (node_idx, durable));
        }

        // Link each unique chain to its deepest strict-prefix ancestor via one monotonic stack pass.
        let mut stack: Vec<usize> = Vec::new();
        for u in 0..nodes.len() {
            let chain_u = unique_chains[u];
            while let Some(&top) = stack.last() {
                if chain_u.starts_with(unique_chains[top]) {
                    break;
                }
                stack.pop();
            }
            if let Some(&parent) = stack.last() {
                nodes[u].parent = Some(parent);
                let next_blk = chain_u[nodes[parent].depth];
                nodes[parent].children.push((next_blk, u));
            }
            stack.push(u);
        }

        let mut tree = Self { nodes, entries };
        // Every parent index is strictly smaller than its children, so reverse order is bottom-up.
        for u in (0..tree.nodes.len()).rev() {
            tree.recompute_node(u);
        }
        tree
    }

    fn recompute_node(&mut self, u: usize) {
        let mut sub_live = 0usize;
        let mut sub_durable = 0usize;
        let mut two_gen_count = 0usize;
        let mut next_block: Option<u64> = None;
        let mut multiple_next_blocks = false;
        for &(edge_blk, child) in &self.nodes[u].children {
            let c = &self.nodes[child];
            let child_total_live = c.live_count + c.sub_live;
            sub_live += child_total_live;
            sub_durable += c.durable_count + c.sub_durable;
            two_gen_count += usize::from(c.live_count > 0 && c.sub_durable > 0) + c.two_gen_count;
            if child_total_live > 0 {
                match next_block {
                    None => next_block = Some(edge_blk),
                    Some(prev) if prev != edge_blk => multiple_next_blocks = true,
                    Some(_) => {}
                }
            }
        }
        let node = &mut self.nodes[u];
        node.sub_live = sub_live;
        node.sub_durable = sub_durable;
        node.two_gen_count = two_gen_count;
        node.superseded = next_block.is_some() && !multiple_next_blocks;
    }

    fn remove(&mut self, id: EntryId) {
        let Some((node_idx, was_durable)) = self.entries.remove(&id) else {
            return;
        };
        let node = &mut self.nodes[node_idx];
        debug_assert!(node.live_count > 0);
        node.live_count -= 1;
        if was_durable {
            debug_assert!(node.durable_count > 0);
            node.durable_count -= 1;
        }
        let mut cur = node.parent;
        while let Some(u) = cur {
            self.recompute_node(u);
            cur = self.nodes[u].parent;
        }
    }

    fn superseded(&self, id: EntryId) -> bool {
        self.entries
            .get(&id)
            .is_some_and(|&(u, _)| self.nodes[u].superseded)
    }

    fn has_deeper_restorable_descendant(&self, id: EntryId) -> bool {
        self.entries
            .get(&id)
            .is_some_and(|&(u, _)| self.nodes[u].sub_durable > 0)
    }

    fn has_two_gen_restorable_descendant(&self, id: EntryId) -> bool {
        self.entries
            .get(&id)
            .is_some_and(|&(u, _)| self.nodes[u].two_gen_count > 0)
    }
}

#[cfg(test)]
mod trim_prefix_tree_tests {
    use super::{EntryId, TrimPrefixTree};

    struct OracleEntry {
        id: EntryId,
        chain: Vec<u64>,
        durable: bool,
    }

    fn build_tree(entries: &[OracleEntry]) -> TrimPrefixTree {
        TrimPrefixTree::build(
            entries
                .iter()
                .map(|e| (e.id, e.chain.as_slice(), e.durable)),
        )
    }

    fn oracle_superseded_non_empty(entries: &[OracleEntry], target: &OracleEntry) -> bool {
        let depth = target.chain.len();
        if depth == 0 {
            return false;
        }
        let mut next: Option<u64> = None;
        for other in entries {
            if other.chain.len() <= depth || other.chain[..depth] != target.chain[..] {
                continue;
            }
            match next {
                Some(block) if block != other.chain[depth] => return false,
                _ => next = Some(other.chain[depth]),
            }
        }
        next.is_some()
    }

    fn oracle_has_deeper(entries: &[OracleEntry], target: &OracleEntry) -> bool {
        let depth = target.chain.len();
        if depth == 0 {
            return false;
        }
        entries.iter().any(|other| {
            other.chain.len() > depth && other.chain[..depth] == target.chain[..] && other.durable
        })
    }

    fn oracle_has_two_gen(entries: &[OracleEntry], target: &OracleEntry) -> bool {
        let depth = target.chain.len();
        if depth == 0 {
            return false;
        }
        entries.iter().any(|deep| {
            let deep_len = deep.chain.len();
            deep_len > depth
                && deep.chain[..depth] == target.chain[..]
                && deep.durable
                && entries.iter().any(|mid| {
                    let mid_len = mid.chain.len();
                    mid_len > depth
                        && mid_len < deep_len
                        && mid.chain[..depth] == target.chain[..]
                        && deep.chain[..mid_len] == mid.chain[..]
                })
        })
    }

    fn assert_matches_oracle(tree: &TrimPrefixTree, entries: &[OracleEntry], ctx: &str) {
        for entry in entries {
            assert_eq!(
                tree.superseded(entry.id),
                oracle_superseded_non_empty(entries, entry),
                "{ctx}: superseded mismatch for id={} chain={:?}",
                entry.id,
                entry.chain
            );
            assert_eq!(
                tree.has_deeper_restorable_descendant(entry.id),
                oracle_has_deeper(entries, entry),
                "{ctx}: has_deeper mismatch for id={} chain={:?}",
                entry.id,
                entry.chain
            );
            assert_eq!(
                tree.has_two_gen_restorable_descendant(entry.id),
                oracle_has_two_gen(entries, entry),
                "{ctx}: has_two_gen mismatch for id={} chain={:?}",
                entry.id,
                entry.chain
            );
        }
    }

    fn remove_from_both(tree: &mut TrimPrefixTree, entries: &mut Vec<OracleEntry>, id: EntryId) {
        entries.retain(|e| e.id != id);
        tree.remove(id);
    }

    #[test]
    fn linear_chain_a_b_c_d_matches_oracle_through_removals() {
        let mut entries = vec![
            OracleEntry {
                id: 1,
                chain: vec![10],
                durable: false,
            },
            OracleEntry {
                id: 2,
                chain: vec![10, 20],
                durable: false,
            },
            OracleEntry {
                id: 3,
                chain: vec![10, 20, 30],
                durable: false,
            },
            OracleEntry {
                id: 4,
                chain: vec![10, 20, 30, 40],
                durable: true,
            },
        ];
        let mut tree = build_tree(&entries);
        assert!(tree.superseded(1));
        assert!(tree.has_deeper_restorable_descendant(1));
        assert!(tree.has_two_gen_restorable_descendant(1));
        assert!(tree.superseded(2));
        assert!(tree.has_deeper_restorable_descendant(2));
        assert!(tree.has_two_gen_restorable_descendant(2));
        assert!(tree.superseded(3));
        assert!(tree.has_deeper_restorable_descendant(3));
        assert!(!tree.has_two_gen_restorable_descendant(3));
        assert!(!tree.superseded(4));
        assert!(!tree.has_deeper_restorable_descendant(4));
        assert!(!tree.has_two_gen_restorable_descendant(4));
        assert_matches_oracle(&tree, &entries, "linear initial");

        // Evict B: A still has two-gen via A < C < D.
        remove_from_both(&mut tree, &mut entries, 2);
        assert!(tree.has_two_gen_restorable_descendant(1));
        assert_matches_oracle(&tree, &entries, "linear after removing B");

        // Evict C: A loses two-gen, retains deeper durable D and superseded.
        remove_from_both(&mut tree, &mut entries, 3);
        assert!(!tree.has_two_gen_restorable_descendant(1));
        assert!(tree.has_deeper_restorable_descendant(1));
        assert!(tree.superseded(1));
        assert_matches_oracle(&tree, &entries, "linear after removing C");

        // Evict D: A is now a lone tip.
        remove_from_both(&mut tree, &mut entries, 4);
        assert!(!tree.has_two_gen_restorable_descendant(1));
        assert!(!tree.has_deeper_restorable_descendant(1));
        assert!(!tree.superseded(1));
        assert_matches_oracle(&tree, &entries, "linear after removing D");
    }

    #[test]
    fn branching_thinking_leaf_and_iter1_evict_b_flips_a_two_gen() {
        // A -> B -> C (durable), plus dead `<thinking>` leaf A -> X.
        let mut entries = vec![
            OracleEntry {
                id: 1,
                chain: vec![1],
                durable: false,
            },
            OracleEntry {
                id: 2,
                chain: vec![1, 2],
                durable: false,
            },
            OracleEntry {
                id: 3,
                chain: vec![1, 2, 3],
                durable: true,
            },
            OracleEntry {
                id: 4,
                chain: vec![1, 99],
                durable: false,
            },
        ];
        let mut tree = build_tree(&entries);
        // Before Iteration 1: A is branched (superseded=false), but has two-gen A < B < C.
        assert!(!tree.superseded(1));
        assert!(tree.has_deeper_restorable_descendant(1));
        assert!(tree.has_two_gen_restorable_descendant(1));
        assert!(tree.superseded(2));
        assert!(tree.has_deeper_restorable_descendant(2));
        assert!(!tree.has_two_gen_restorable_descendant(2));
        assert_matches_oracle(&tree, &entries, "branching initial");

        // Iteration 1 evicts B: on Iteration 2, A's two-gen MUST flip from true to false!
        remove_from_both(&mut tree, &mut entries, 2);
        assert!(!tree.superseded(1));
        assert!(tree.has_deeper_restorable_descendant(1));
        assert!(!tree.has_two_gen_restorable_descendant(1));
        assert_matches_oracle(&tree, &entries, "branching after iter-1 evicting B");

        // Evicting dead `<thinking>` leaf X makes A linearly superseded by C again.
        remove_from_both(&mut tree, &mut entries, 4);
        assert!(tree.superseded(1));
        assert!(tree.has_deeper_restorable_descendant(1));
        assert!(!tree.has_two_gen_restorable_descendant(1));
        assert_matches_oracle(&tree, &entries, "branching after evicting X");

        // Evicting durable C clears A's superseded and deeper descendant flags.
        remove_from_both(&mut tree, &mut entries, 3);
        assert!(!tree.superseded(1));
        assert!(!tree.has_deeper_restorable_descendant(1));
        assert_matches_oracle(&tree, &entries, "branching after evicting C");
    }

    #[test]
    fn compressed_tree_superseded_same_vs_different_next_block() {
        // [a, b] with direct compressed children [a, b, x, y] and [a, b, x, z] (no [a, b, x] node):
        // both children share next block `x`, so [a, b] MUST be superseded.
        let same_next = vec![
            OracleEntry {
                id: 1,
                chain: vec![1, 2],
                durable: false,
            },
            OracleEntry {
                id: 2,
                chain: vec![1, 2, 10, 20],
                durable: true,
            },
            OracleEntry {
                id: 3,
                chain: vec![1, 2, 10, 30],
                durable: false,
            },
        ];
        let tree_same = build_tree(&same_next);
        assert!(tree_same.superseded(1));
        assert!(tree_same.has_deeper_restorable_descendant(1));
        assert!(!tree_same.has_two_gen_restorable_descendant(1));
        assert_matches_oracle(&tree_same, &same_next, "compressed same next_block");

        // [a, b] with [a, b, x, y], [a, b, w, z], and [a, b, x, k]:
        // distinct next blocks `x` and `w`, so [a, b] MUST NOT be superseded (even though
        // a later child repeats `x`).
        let mut diff_next = vec![
            OracleEntry {
                id: 1,
                chain: vec![1, 2],
                durable: false,
            },
            OracleEntry {
                id: 2,
                chain: vec![1, 2, 10, 20],
                durable: true,
            },
            OracleEntry {
                id: 3,
                chain: vec![1, 2, 99, 30],
                durable: false,
            },
            OracleEntry {
                id: 4,
                chain: vec![1, 2, 10, 40],
                durable: false,
            },
        ];
        let mut tree_diff = build_tree(&diff_next);
        assert!(!tree_diff.superseded(1));
        assert!(tree_diff.has_deeper_restorable_descendant(1));
        assert!(!tree_diff.has_two_gen_restorable_descendant(1));
        assert_matches_oracle(&tree_diff, &diff_next, "compressed different next_block");

        // Removing the lone `w` branch flips [a, b] to superseded (both remaining children use `x`).
        remove_from_both(&mut tree_diff, &mut diff_next, 3);
        assert!(tree_diff.superseded(1));
        assert_matches_oracle(&tree_diff, &diff_next, "compressed after removing w branch");
    }

    #[test]
    fn duplicate_chains_at_same_depth_and_empty_chains() {
        let mut entries = vec![
            OracleEntry {
                id: 100,
                chain: vec![],
                durable: false,
            },
            OracleEntry {
                id: 101,
                chain: vec![],
                durable: true,
            },
            OracleEntry {
                id: 1,
                chain: vec![7],
                durable: false,
            },
            OracleEntry {
                id: 2,
                chain: vec![7],
                durable: false,
            },
            OracleEntry {
                id: 3,
                chain: vec![7, 8],
                durable: true,
            },
            OracleEntry {
                id: 4,
                chain: vec![7, 8],
                durable: false,
            },
            OracleEntry {
                id: 5,
                chain: vec![7, 8, 9],
                durable: true,
            },
            OracleEntry {
                id: 6,
                chain: vec![7, 8, 9],
                durable: true,
            },
        ];
        let mut tree = build_tree(&entries);
        // Empty chains never report superseded/deeper/two-gen.
        for empty_id in [100, 101] {
            assert!(!tree.superseded(empty_id));
            assert!(!tree.has_deeper_restorable_descendant(empty_id));
            assert!(!tree.has_two_gen_restorable_descendant(empty_id));
        }
        // Duplicate leaves at [7, 8, 9] must NOT treat each other as strict descendants.
        for tip_id in [5, 6] {
            assert!(!tree.superseded(tip_id));
            assert!(!tree.has_deeper_restorable_descendant(tip_id));
            assert!(!tree.has_two_gen_restorable_descendant(tip_id));
        }
        assert_matches_oracle(&tree, &entries, "dup+empty initial");

        // Remove one duplicate mid entry (id=3, durable): id=4 still keeps two-gen alive for [7].
        remove_from_both(&mut tree, &mut entries, 3);
        assert!(tree.has_two_gen_restorable_descendant(1));
        assert!(tree.has_two_gen_restorable_descendant(2));
        assert_matches_oracle(&tree, &entries, "dup after removing first mid");

        // Remove second duplicate mid entry (id=4): now [7] loses two-gen, keeps deeper durable [7,8,9].
        remove_from_both(&mut tree, &mut entries, 4);
        assert!(!tree.has_two_gen_restorable_descendant(1));
        assert!(tree.has_deeper_restorable_descendant(1));
        assert!(tree.superseded(1));
        assert_matches_oracle(&tree, &entries, "dup after removing second mid");

        // Remove one duplicate durable leaf (id=5): id=6 still keeps deeper durable alive for [7].
        remove_from_both(&mut tree, &mut entries, 5);
        assert!(tree.has_deeper_restorable_descendant(1));
        assert!(tree.superseded(1));
        assert_matches_oracle(&tree, &entries, "dup after removing first leaf");

        // Remove second duplicate durable leaf (id=6): [7] duplicates are now tips.
        remove_from_both(&mut tree, &mut entries, 6);
        assert!(!tree.has_deeper_restorable_descendant(1));
        assert!(!tree.superseded(1));
        assert_matches_oracle(&tree, &entries, "dup after removing second leaf");

        // Removing empty-chain or already-removed entries is a safe no-op.
        remove_from_both(&mut tree, &mut entries, 100);
        tree.remove(6);
        assert_matches_oracle(&tree, &entries, "dup after noop removals");
    }

    #[test]
    fn deterministic_random_forests_match_oracle_across_all_removals() {
        let mut seed: u64 = 0x5eed_cafe_1234_5678;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for trial in 0..50usize {
            let n = (next_u64() as usize % 24) + 1;
            let mut entries: Vec<OracleEntry> = Vec::with_capacity(n);
            for i in 0..n {
                let r = next_u64();
                let chain = if r.is_multiple_of(11) {
                    Vec::new()
                } else if !entries.is_empty() && r.is_multiple_of(5) {
                    // Duplicate an existing chain.
                    let pick = (next_u64() as usize) % entries.len();
                    entries[pick].chain.clone()
                } else if !entries.is_empty() && !r.is_multiple_of(3) {
                    // Extend an existing chain by 1..=3 blocks (creates compressed gaps and branches).
                    let pick = (next_u64() as usize) % entries.len();
                    let mut c = entries[pick].chain.clone();
                    let ext = (next_u64() as usize % 3) + 1;
                    for _ in 0..ext {
                        c.push((next_u64() % 4) + 1);
                    }
                    c
                } else {
                    let len = (next_u64() as usize % 4) + 1;
                    (0..len).map(|_| (next_u64() % 4) + 1).collect()
                };
                entries.push(OracleEntry {
                    id: (i as EntryId) + 1,
                    chain,
                    durable: (next_u64() & 1) == 0,
                });
            }

            let mut tree = build_tree(&entries);
            assert_matches_oracle(&tree, &entries, &format!("trial {trial} initial"));

            let mut order: Vec<EntryId> = entries.iter().map(|e| e.id).collect();
            for i in (1..order.len()).rev() {
                let j = (next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for (step, id) in order.into_iter().enumerate() {
                remove_from_both(&mut tree, &mut entries, id);
                assert_matches_oracle(
                    &tree,
                    &entries,
                    &format!("trial {trial} after step {step} remove id={id}"),
                );
            }
        }
    }
}
