//! QSA pages store only full-attention K/V. GDN, PLE and the compressed
//! indexer remain request-owned; a KV-only prefix is never admitted. A
//! prefix resumes only where a stored state holds that request-owned cell
//! (`prefix_state`) and the prefix cache still holds every block below it.
use super::{Inner, Step, prefix_state};
use crate::array::MxArray;
use crate::engine::backend::{PagedBackend, PagedPrefix};
use crate::engine::hybrid_scheduler::{
    CachedMediaPrefixOutcome, HybridSchedulerBackend, HybridStepExecutor, NoRestoreTicket,
    ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest, ScheduledPrefillPass,
    ScheduledPrefixAdmission, ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult,
    ScheduledSsdKvPromotion, ScheduledStateCapacity, SchedulerCacheSnapshot,
};
use crate::engine::paged_stepper::PagedStepper;
use crate::engine::scheduler::{BlockTelemetry, MeasuredConfig};
use crate::models::qwen3_5::dflash2_state::store::{EntryId, StoreHit};
use crate::stream::{DeviceType, Stream};
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
use crate::vision::qwen::prompt::IMAGE_TOKEN_ID;
use napi::{Error, Result};
use std::sync::{Arc, Mutex};

/// Optional override for contended prefill pass budget on CUDA via
/// `MLX_QWEN4_CUDA_PREFILL_PASS_MS` (clamped within `[50, 450] ms`, staying
/// safely below `DECODE_GAP_MS = 500 ms`). Defaults to `None` so CUDA keeps
/// `scheduler::PREFILL_PASS_MS = 100 ms` unless explicitly overridden.
fn cuda_prefill_pass_ms_override() -> Option<f64> {
    static BUDGET_MS: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *BUDGET_MS.get_or_init(|| {
        std::env::var("MLX_QWEN4_CUDA_PREFILL_PASS_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(50.0, 450.0))
    })
}

/// Default contended prefill pass budget on compiled Metal (ms).
///
/// Matches `scheduler::PREFILL_PASS_MS = 100 ms`: a deep-prefill A/B
/// (129K prompt + seven decode lanes) showed the former 180 ms default
/// produced >500 ms decode stalls (70 stalls, max ITL 595 ms), while 100 ms
/// had none (max 465 ms) and higher end-to-end throughput (201.9 vs 177.5
/// tok/s). `MLX_QWEN4_METAL_PREFILL_PASS_MS` remains the experiment override.
const METAL_DEFAULT_PREFILL_PASS_MS: f64 = 100.0;

/// Contended prefill pass budget on compiled Metal via
/// `MLX_QWEN4_METAL_PREFILL_PASS_MS` (clamped within `[50, 450] ms`, staying
/// safely below `DECODE_GAP_MS = 500 ms`), defaulting to
/// [`METAL_DEFAULT_PREFILL_PASS_MS`] (`100 ms`).
fn metal_prefill_pass_ms() -> f64 {
    static BUDGET_MS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *BUDGET_MS.get_or_init(|| {
        std::env::var("MLX_QWEN4_METAL_PREFILL_PASS_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .map_or(METAL_DEFAULT_PREFILL_PASS_MS, |v| v.clamp(50.0, 450.0))
    })
}

/// Turns within this headroom of the physical in-RAM `LayerKVPool` ceiling
/// route to the exclusive `SsdKvPool` so generation has plenty of headroom
/// without hitting the physical `LayerKVPool` limit.
const SSD_KV_EXCLUSIVE_HEADROOM_TOKENS: usize = 8_192;

/// Policy governing optional post-prefill proactive flushing of completed
/// 4-block (16 KiB) aligned dirty SSD KV groups when a prompt finishes.
#[derive(Clone, Copy, Debug)]
enum SsdKvFinalFlushPolicy {
    /// Uncontended / non-scheduled prefill: flush all completed aligned dirty
    /// groups without a time cap or non-blocking staging fallback.
    Unbounded,
    /// Contended scheduled prefill (`budget_ms.is_some()`): flush only while
    /// `Instant::now() < deadline`, using non-blocking staging reservation and
    /// deferring immediately if GPU writes/readers are still in flight.
    BudgetedNonBlocking { deadline: std::time::Instant },
}

#[cfg(any(test, feature = "test-hooks"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiSeqSsdPromoteFaultStage {
    /// Fail immediately after dropping `LayerKVPool`, before `allocate_from_preflight`.
    PostDropAlloc,
    /// Fail immediately after `allocate_from_preflight`, during `hydrate_from_staging`.
    PostDropHydrate,
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_SSD_KV_MULTI_SEQ_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_PASS_INVARIANT_TEXT_KEYS_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static RAM_INDEX_FP8_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_MULTI_SEQ_SSD_PROMOTE_FAULT: std::cell::RefCell<
        Option<(MultiSeqSsdPromoteFaultStage, String)>,
    > = const { std::cell::RefCell::new(None) };
}

/// Test-only guard injecting a one-shot failure at `stage` during
/// [`Inner::promote_paged_to_multi_seq_ssd_kv`].
#[cfg(any(test, feature = "test-hooks"))]
pub struct MultiSeqSsdPromoteFaultGuard(Option<(MultiSeqSsdPromoteFaultStage, String)>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for MultiSeqSsdPromoteFaultGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        TEST_MULTI_SEQ_SSD_PROMOTE_FAULT.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_fail_multi_seq_ssd_promote_for_test(
    stage: MultiSeqSsdPromoteFaultStage,
    reason: &str,
) -> MultiSeqSsdPromoteFaultGuard {
    let prev = TEST_MULTI_SEQ_SSD_PROMOTE_FAULT
        .with(|cell| cell.borrow_mut().replace((stage, reason.to_string())));
    MultiSeqSsdPromoteFaultGuard(prev)
}

#[cfg(any(test, feature = "test-hooks"))]
fn take_test_multi_seq_ssd_promote_fault(stage: MultiSeqSsdPromoteFaultStage) -> Option<Error> {
    TEST_MULTI_SEQ_SSD_PROMOTE_FAULT.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.as_ref().is_some_and(|(s, _)| *s == stage) {
            slot.take().map(|(_, msg)| Error::from_reason(msg))
        } else {
            None
        }
    })
}

/// Test-only guard overriding `MLX_QWEN4_SSD_KV_MULTI_SEQ` on the current thread
/// so unit tests can exercise both scheduled multi-sequence `SsdKvPool` routing
/// (`Some(true)`) and legacy exclusive-barrier routing (`Some(false)`).
#[cfg(any(test, feature = "test-hooks"))]
pub struct SsdKvMultiSeqOverrideGuard(Option<bool>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for SsdKvMultiSeqOverrideGuard {
    fn drop(&mut self) {
        TEST_SSD_KV_MULTI_SEQ_OVERRIDE.with(|cell| cell.set(self.0));
    }
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_ssd_kv_multi_seq_override(value: Option<bool>) -> SsdKvMultiSeqOverrideGuard {
    let prev = TEST_SSD_KV_MULTI_SEQ_OVERRIDE.with(|cell| {
        let prev = cell.get();
        cell.set(value);
        prev
    });
    SsdKvMultiSeqOverrideGuard(prev)
}

/// Test-only guard overriding [`Inner::pass_invariant_text_keys_enabled`] on
/// the current thread so synthetic safetensors fixtures can exercise both
/// pass-invariant (`Some(true)`) and pass-keyed (`None` / `Some(false)`)
/// `LayerKVPool -> SsdKvPool` promotion paths.
#[cfg(any(test, feature = "test-hooks"))]
pub struct PassInvariantTextKeysOverrideGuard(Option<bool>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for PassInvariantTextKeysOverrideGuard {
    fn drop(&mut self) {
        TEST_PASS_INVARIANT_TEXT_KEYS_OVERRIDE.with(|cell| cell.set(self.0));
    }
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_pass_invariant_text_keys_override(
    value: Option<bool>,
) -> PassInvariantTextKeysOverrideGuard {
    let prev = TEST_PASS_INVARIANT_TEXT_KEYS_OVERRIDE.with(|cell| {
        let prev = cell.get();
        cell.set(value);
        prev
    });
    PassInvariantTextKeysOverrideGuard(prev)
}

/// RAII guard restoring the thread-local RAM FP8 index override on drop.
#[cfg(any(test, feature = "test-hooks"))]
pub struct RamIndexFp8OverrideGuard(Option<bool>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for RamIndexFp8OverrideGuard {
    fn drop(&mut self) {
        RAM_INDEX_FP8_OVERRIDE.with(|cell| cell.set(self.0));
    }
}

/// Temporarily override `MLX_QWEN4_INDEX_FP8` on the current thread for tests.
#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_ram_index_fp8_override(enabled: Option<bool>) -> RamIndexFp8OverrideGuard {
    RamIndexFp8OverrideGuard(RAM_INDEX_FP8_OVERRIDE.with(|cell| cell.replace(enabled)))
}

/// Whether in-RAM `LayerKVPool` index planes use FP8 E4M3FN (`1` byte/elem)
/// for `KvFormat::Int8` on this platform.
///
/// Enabled by default on macOS Metal unless `MLX_QWEN4_INDEX_FP8` is
/// explicitly set to `0|false|no|off`; always `false` on non-macOS targets.
pub fn ram_index_fp8_enabled_for_int8() -> bool {
    #[cfg(target_os = "macos")]
    {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(enabled) = RAM_INDEX_FP8_OVERRIDE.with(std::cell::Cell::get) {
            return enabled;
        }
        !matches!(
            std::env::var("MLX_QWEN4_INDEX_FP8")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "no" | "off")
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Default in-RAM `LayerKVPool` index plane dtype for `kv_format`:
/// - `KvFormat::Nvfp4` -> `MetalDtype::Fp8E4M3`
/// - `KvFormat::Bf16` -> `MetalDtype::BFloat16`
/// - `KvFormat::Int8` -> `MetalDtype::Fp8E4M3` when [`ram_index_fp8_enabled_for_int8`]
///   is `true` (macOS Metal default), else `MetalDtype::BFloat16`.
pub fn default_ram_index_dtype(
    kv_format: crate::transformer::KvFormat,
) -> mlx_paged_attn::metal::MetalDtype {
    match kv_format {
        crate::transformer::KvFormat::Nvfp4 => mlx_paged_attn::metal::MetalDtype::Fp8E4M3,
        crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Fp8 => {
            mlx_paged_attn::metal::MetalDtype::BFloat16
        }
        crate::transformer::KvFormat::Int8 => {
            if ram_index_fp8_enabled_for_int8() {
                mlx_paged_attn::metal::MetalDtype::Fp8E4M3
            } else {
                mlx_paged_attn::metal::MetalDtype::BFloat16
            }
        }
    }
}

/// Whether scheduled multi-sequence `SsdKvPool` routing is enabled. Defaults to
/// `true`; set `MLX_QWEN4_SSD_KV_MULTI_SEQ=0|false|no|off` to fall back to the
/// legacy exclusive-barrier SSD KV lane for A/B benchmarking.
pub(super) fn ssd_kv_multi_seq_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(v) = TEST_SSD_KV_MULTI_SEQ_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    !matches!(
        std::env::var("MLX_QWEN4_SSD_KV_MULTI_SEQ")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

/// Effective exclusive-routing headroom for a physical in-RAM window.
/// Production pools (`physical_limit > 8_192`) keep the full 8,192-token
/// headroom; tighter pools (`<= 8_192`) use `0` so short prompts stay on
/// `LayerKVPool` and only prompts/turns crossing `physical_limit` migrate.
#[inline]
fn ssd_kv_exclusive_headroom(physical_limit: usize) -> usize {
    if physical_limit > SSD_KV_EXCLUSIVE_HEADROOM_TOKENS {
        SSD_KV_EXCLUSIVE_HEADROOM_TOKENS
    } else {
        0
    }
}

/// Incrementally register committed full KV blocks for the active sequence up
/// to `row` against `chain` under a single `BlockAllocator` lock, verifying
/// every ancestor block's cached identity without re-hashing already-verified
/// leading blocks.
fn register_committed_blocks_incremental(
    adapter: &mut PagedKVCacheAdapter,
    row: usize,
    extra_keys: &[Vec<u64>],
    salt: u64,
    chain: &[u64],
) -> bool {
    adapter
        .register_committed_blocks_with_chain(row, extra_keys, salt, chain)
        .is_ok_and(|reg| reg.is_registered())
}

/// Test hook: returns `true` iff `crate::cache_limit::pool_growth_lock()` is
/// currently unlocked (non-blocking `try_lock`).
#[cfg(any(test, feature = "test-hooks"))]
pub fn try_lock_pool_growth_for_test() -> bool {
    crate::cache_limit::pool_growth_lock().try_lock().is_ok()
}

/// Geometric KV pool growth step cap scaled to the planned pool budget.
///
/// Tight pools (`< 16 GiB`) preserve the `8 * extent` (~1 GiB) step cap;
/// high-RAM pools (`>= 16 GiB`, `>= 32 GiB`) scale up to `16 * extent`
/// (~2 GiB) and `32 * extent` (~4 GiB) while `try_grow_pool` still clamps by
/// `max_num_blocks` and steps down under tight memory probes.
#[inline]
fn geometric_max_step_blocks(extent: u32, max_blocks: u32, bytes_per_block: u64) -> u32 {
    const GIB: u64 = 1u64 << 30;
    let max_pool_bytes = u64::from(max_blocks).saturating_mul(bytes_per_block);
    let mult = if max_pool_bytes >= 32 * GIB {
        32
    } else if max_pool_bytes >= 16 * GIB {
        16
    } else {
        8
    };
    extent.saturating_mul(mult)
}

/// Compute the effective geometric VMM growth `max_step` in blocks.
///
/// On Windows (`is_windows == true`), caps `max_step` to at most `512 MiB`
/// worth of blocks (floored at `extent_blocks`) instead of `16 * extent_blocks`,
/// so any rare mid-run VMM grow stays small and avoids multi-second WDDM
/// `D3DKMTMakeResident` stalls.
#[inline]
pub fn effective_vmm_growth_max_step_blocks(
    extent_blocks: u32,
    max_blocks: u32,
    bytes_per_block: u64,
    zero_copy_resizable: bool,
    is_windows: bool,
) -> u32 {
    let mut max_step = geometric_max_step_blocks(extent_blocks, max_blocks, bytes_per_block);
    if is_windows {
        const WINDOWS_MAX_GROW_BYTES: u64 = 512u64 << 20;
        let bpb = bytes_per_block.max(1);
        let cap_blocks = (WINDOWS_MAX_GROW_BYTES / bpb).min(u64::from(u32::MAX)) as u32;
        max_step = max_step.min(cap_blocks).max(extent_blocks);
    } else if max_blocks >= 4096 && zero_copy_resizable {
        max_step = max_step.max(extent_blocks.saturating_mul(16));
    }
    max_step.min(max_blocks.max(1)).max(1)
}

/// The pool of the memory plan: it starts at the planned initial blocks
/// (at least `runway_blocks`, at most `max_blocks`), shrinks under pressure
/// down to `runway_blocks`, and grows by extents to `max_blocks`, each growth
/// probed against `ceiling`.
pub fn create(
    config: &super::config::Config,
    plan: &crate::engine::memory_plan::PoolPlan,
    ceiling: u64,
) -> Result<PagedKVCacheAdapter> {
    let cfg = pool_config(config, plan.max_blocks)?;
    let initial = plan
        .initial_blocks
        .max(plan.runway_blocks)
        .min(plan.max_blocks);
    let mut adapter = build(config, cfg, initial, plan.max_blocks)?;
    if plan.runway_blocks < plan.max_blocks {
        let bpb = adapter.bytes_per_block().map_err(Error::from_reason)?;
        let extent = crate::models::qwen3_5::dflash2_decode::runway_pool_extent_blocks(bpb);
        let max_step = effective_vmm_growth_max_step_blocks(
            extent,
            plan.max_blocks,
            bpb,
            adapter.layer_kv_pool().is_zero_copy_resizable(),
            cfg!(target_os = "windows"),
        );
        adapter.set_extent_growth_geometric(extent, max_step);
        adapter.set_extent_runway_blocks(plan.runway_blocks);
    }
    adapter.set_memory_ceiling(ceiling);
    Ok(adapter)
}

/// A pool of `initial` blocks that grows to `max`, for fixtures.
#[cfg(any(test, feature = "test-hooks"))]
pub fn create_with_blocks(
    config: &super::config::Config,
    initial: u32,
    max: u32,
) -> Result<PagedKVCacheAdapter> {
    let cfg = pool_config(config, max)?;
    build(config, cfg, initial, max)
}

/// A fixture's pool of up to `MAX_LANES` sequences of its trained window
/// (at most 32,768 tokens) within 1 GiB, at that size from the start.
#[cfg(any(test, feature = "test-hooks"))]
pub fn create_fixture(config: &super::config::Config) -> Result<PagedKVCacheAdapter> {
    let (_, bytes_per_block) = pool_block(config)?;
    let count = ((1u64 << 30) / bytes_per_block.max(1)).min(
        u64::from(config.max_position_embeddings.min(32_768) as u32).div_ceil(32)
            * super::MAX_LANES as u64,
    ) as u32;
    create_with_blocks(config, count, count)
}

/// The Flash Next page (Splash `QwenHybridLayout::kvLayout`, `SelectedBlocks`):
/// token-major K and V, and the indexer's pooled block keys in the page.
/// The stored states memory dropped so far, its room or the pool's blocks
/// taking them: what asks a temporary disk tier for copies.
fn memory_drops(counters: &prefix_state::Counters) -> u64 {
    counters.dropped_memory + counters.dropped_kv
}

fn page_layout(config: &super::config::Config) -> mlx_paged_attn::PageLayout {
    mlx_paged_attn::PageLayout {
        values_token_major: true,
        index_rows: (32 / config.indexer_compress_ratio.max(1)) as u32,
        index_dimension: config.indexer_head_dim as u32,
        ..mlx_paged_attn::PageLayout::default()
    }
}

/// The pool's block dtype and physical bytes per block in the load's
/// format: the priced page (Splash `bytesPerModelPage`).
fn pool_block(config: &super::config::Config) -> Result<(mlx_paged_attn::metal::MetalDtype, u64)> {
    let dtype = match config.kv_format {
        crate::transformer::KvFormat::Int8 => mlx_paged_attn::metal::MetalDtype::Int8,
        crate::transformer::KvFormat::Bf16 => mlx_paged_attn::metal::MetalDtype::BFloat16,
        crate::transformer::KvFormat::Nvfp4 => mlx_paged_attn::metal::MetalDtype::Nvfp4,
        crate::transformer::KvFormat::Fp8 => {
            return Err(Error::from_reason(
                "Qwen4 paged KV pool does not support fp8 kvFormat; load with 'bf16', 'int8', or 'nvfp4'",
            ));
        }
    };
    let index_dtype = default_ram_index_dtype(config.kv_format);
    let layers = super::load_plan::full_attention_layers(config) as u32;
    let bytes = mlx_paged_attn::profile::bytes_per_block(
        layers,
        config.num_key_value_heads as u32,
        config.head_dim as u32,
        32,
        dtype,
    )
    .map_err(|e| Error::from_reason(e.to_string()))?;
    Ok((
        dtype,
        bytes + u64::from(layers) * page_layout(config).index_bytes_for(index_dtype),
    ))
}

pub(super) fn supports_pool_config(config: &super::config::Config) -> bool {
    config.indexer_compress_ratio > 0
        && 32usize.is_multiple_of(config.indexer_compress_ratio)
        && pool_config(config, 1).is_ok()
}

fn pool_config(
    config: &super::config::Config,
    max_blocks: u32,
) -> Result<mlx_paged_attn::PagedAttentionConfig> {
    let (_, bytes_per_block) = pool_block(config)?;
    let cfg = mlx_paged_attn::PagedAttentionConfig {
        block_size: 32,
        // `validate` refuses less than `MIN_GPU_MEMORY_MB`; the block counts
        // size the pool.
        gpu_memory_mb: (u64::from(max_blocks) * bytes_per_block)
            .div_ceil(1 << 20)
            .clamp(
                u64::from(mlx_paged_attn::MIN_GPU_MEMORY_MB),
                u64::from(u32::MAX),
            ) as u32,
        head_size: config.head_dim as u32,
        num_kv_heads: config.num_key_value_heads as u32,
        num_layers: super::load_plan::full_attention_layers(config) as u32,
        max_seq_len: Some(config.served_context_tokens()),
        max_batch_size: Some(super::MAX_LANES as u32),
    };
    cfg.validate().map_err(Error::from_reason)?;
    Ok(cfg)
}

fn build(
    config: &super::config::Config,
    cfg: mlx_paged_attn::PagedAttentionConfig,
    initial: u32,
    max: u32,
) -> Result<PagedKVCacheAdapter> {
    let (dtype, _) = pool_block(config)?;
    let index_dtype = default_ram_index_dtype(config.kv_format);
    let allocator = Arc::new(Mutex::new(mlx_paged_attn::BlockAllocator::new(
        initial, max, 32,
    )));
    let pool = mlx_paged_attn::LayerKVPool::new_with_index_dtype(
        cfg,
        initial,
        max,
        dtype,
        page_layout(config),
        index_dtype,
    )
    .map_err(|e| Error::from_reason(e.to_string()))?;
    // Every Qwen4 CUDA paged reader strictly predicates accesses on written
    // token/block bounds (`kp < K_len` / `b < lane_nb`), and `BlockAllocator`
    // already recycles freed blocks without zeroing; skipping VMM tail memset
    // eliminates the WDDM alloc-stream sync stall during geometric grows.
    pool.set_zero_on_vmm_grow(false);
    record_base_gpu_stream(Stream::default(DeviceType::Gpu));
    PagedKVCacheAdapter::new(allocator, Arc::new(pool), 32).map_err(Error::from_reason)
}

thread_local! {
    static BASE_GPU_STREAM: std::cell::Cell<Option<Stream>> = const { std::cell::Cell::new(None) };
    /// Per-`Inner` truthfulness latch for
    /// [`HybridSchedulerBackend::prefill_slice_already_synchronized`]:
    /// `true` ONLY when the just-finished scheduled prefill slice actually
    /// completed a blocking GPU eval/sync with no post-eval async GPU work,
    /// no lazy GDN state arrays, and no pending unsubmitted KV writes.
    ///
    /// Stores a `Weak<prefix_disk::Telemetry>` token alongside the `Inner`
    /// address so dropping an `Inner` and allocating a fresh one at the same
    /// address can never trigger pointer-ABA reuse.
    static LAST_PREFILL_SLICE_SYNCHRONIZED: std::cell::RefCell<
        std::collections::HashMap<usize, std::sync::Weak<super::prefix_disk::Telemetry>>,
    > = std::cell::RefCell::new(std::collections::HashMap::new());
}

fn set_last_prefill_slice_synchronized(inner: &Inner, synchronized: bool) {
    let key = std::ptr::from_ref(inner) as usize;
    LAST_PREFILL_SLICE_SYNCHRONIZED.with(|map| {
        let mut map = map.borrow_mut();
        map.retain(|_, weak| weak.strong_count() > 0);
        if synchronized {
            map.insert(key, Arc::downgrade(&inner.telemetry));
        } else {
            map.remove(&key);
        }
    });
}

fn get_last_prefill_slice_synchronized(inner: &Inner) -> bool {
    let key = std::ptr::from_ref(inner) as usize;
    let token_ptr = Arc::as_ptr(&inner.telemetry);
    LAST_PREFILL_SLICE_SYNCHRONIZED.with(|map| {
        map.borrow()
            .get(&key)
            .is_some_and(|weak| weak.strong_count() > 0 && weak.as_ptr() == token_ptr)
    })
}

static INVALIDATED_SSD_KV_SEQS: std::sync::OnceLock<
    Mutex<
        std::collections::HashMap<
            usize,
            (std::sync::Weak<super::prefix_disk::Telemetry>, Vec<SeqId>),
        >,
    >,
> = std::sync::OnceLock::new();

fn record_invalidated_ssd_kv_seqs(inner: &Inner, seqs: &[SeqId]) {
    if seqs.is_empty() {
        return;
    }
    let key = Arc::as_ptr(&inner.telemetry) as usize;
    let map = INVALIDATED_SSD_KV_SEQS.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|_, (weak, _)| weak.strong_count() > 0);
    let entry = guard
        .entry(key)
        .or_insert_with(|| (Arc::downgrade(&inner.telemetry), Vec::new()));
    if entry.0.as_ptr() != Arc::as_ptr(&inner.telemetry) {
        *entry = (Arc::downgrade(&inner.telemetry), Vec::new());
    }
    for &seq in seqs {
        if !entry.1.contains(&seq) {
            entry.1.push(seq);
        }
    }
}

fn take_invalidated_ssd_kv_seqs_for(inner: &Inner) -> Vec<SeqId> {
    let key = Arc::as_ptr(&inner.telemetry) as usize;
    let Some(map) = INVALIDATED_SSD_KV_SEQS.get() else {
        return Vec::new();
    };
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|_, (weak, _)| weak.strong_count() > 0);
    match guard.remove(&key) {
        Some((weak, seqs)) if weak.as_ptr() == Arc::as_ptr(&inner.telemetry) => seqs,
        _ => Vec::new(),
    }
}

fn same_stream(a: Stream, b: Stream) -> bool {
    a.inner.device_type == b.inner.device_type && a.inner.index == b.inner.index
}

fn record_base_gpu_stream(stream: Stream) {
    let generation = Stream::generation();
    if !same_stream(stream, generation) {
        BASE_GPU_STREAM.with(|slot| slot.set(Some(stream)));
    }
}

/// Synchronize `Stream::generation()`, `Stream::default(DeviceType::Gpu)`, any
/// thread-local recorded base GPU stream (for callers nested inside
/// `StreamContext`), and the thread's active default stream
/// (`crate::array::synchronize()`), deduplicating identical streams by
/// `(device_type, index)` so each distinct stream synchronizes at most once.
pub(super) fn synchronize_gpu_streams() {
    let generation = Stream::generation();
    let default_gpu = Stream::default(DeviceType::Gpu);
    let default_is_gpu = unsafe { mlx_sys::mlx_default_device() } == (DeviceType::Gpu as i32);
    if !default_is_gpu || !same_stream(default_gpu, generation) {
        generation.synchronize();
    }
    if !default_is_gpu && !same_stream(default_gpu, generation) {
        default_gpu.synchronize();
    }
    if let Some(base) = BASE_GPU_STREAM.with(std::cell::Cell::get)
        && !same_stream(base, generation)
        && !same_stream(base, default_gpu)
    {
        base.synchronize();
    }
    // Always synchronize via `crate::array::synchronize()`: when the thread's
    // default device is GPU it syncs `default_gpu` (avoiding a duplicate
    // `default_gpu.synchronize()` above) while keeping `TEST_SYNCHRONIZE_CALLS`
    // and host-wait hooks accurate.
    crate::array::synchronize();
}

/// Flush any lazy native pool-write graphs while the sequence still owns its
/// physical pages — discarding retained dirty graphs if evaluation fails so an
/// aborted request can never write into recycled pages later — and drain both
/// `Stream::generation()` and `Stream::default(DeviceType::Gpu)` before
/// releasing pages back to the pool.
pub fn drain_paged_writes_before_release(adapter: &mut PagedKVCacheAdapter) {
    synchronize_gpu_streams();
    let had_pending = !adapter.pending_pool_write_arrays_for_eval().is_empty();
    if adapter.eval_pending_pool_writes().is_err() {
        adapter.discard_pending_pool_writes();
        synchronize_gpu_streams();
    } else if had_pending {
        synchronize_gpu_streams();
    }
}

/// The native bridge compacts strided inputs and preserves offsets for
/// contiguous read-only K/V views. An explicit zero selects independent
/// copies for comparison; mutable pool and metadata constraints stay strict.
/// The rows go to positions `base..` of the tokens recorded for this
/// request, never below `floor` (the tokens recorded before this pass): a
/// layer-major group records all its windows first and writes each window at
/// its own base.
pub fn write_rows(
    adapter: &mut PagedKVCacheAdapter,
    layer: u32,
    keys: &MxArray,
    values: &MxArray,
    base: u32,
    floor: u32,
) -> Result<()> {
    let keys = keys.astype(crate::array::DType::BFloat16)?;
    let values = values.astype(crate::array::DType::BFloat16)?;
    adapter
        .update_keys_values_native_recorded(layer, &keys, &values, base, floor)
        .map_err(Error::from_reason)
}

/// GPU gather from the native paged layout, without materializing the full
/// sequence or reading its K/V through CPU memory. Only integer addresses
/// cross the host boundary. Selected rows are ordered by logical position.
/// An int8 pool comes back as BF16 rows (`dequantize_kv_rows` bits).
pub fn gather_selected(
    adapter: &PagedKVCacheAdapter,
    layer: u32,
    tokens: &[i32],
    heads: usize,
    dim: usize,
) -> Result<(MxArray, MxArray)> {
    let table = adapter
        .block_table()
        .ok_or_else(|| Error::from_reason("Qwen4 missing page table"))?;
    let bs = adapter.block_size() as usize;
    let slots = tokens
        .iter()
        .map(|&t| {
            let slot = u32::try_from(t)
                .ok()
                .and_then(|t| table.absolute_slot_index(t))
                .ok_or_else(|| Error::from_reason("Qwen4 selected an unallocated cache row"))?;
            i32::try_from(slot).map_err(|_| Error::from_reason("Qwen4 page offset overflow"))
        })
        .collect::<Result<Vec<_>>>()?;
    let slots = MxArray::from_int32(&slots, &[slots.len() as i64])?;
    let k = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
    let v = adapter
        .value_pool_array(layer)
        .map_err(Error::from_reason)?;
    let (ks, vs) = adapter
        .scale_pool_arrays(layer)
        .map_err(Error::from_reason)?;
    crate::kernels::qwen4::gather_pages(&k, &v, &ks, &vs, &slots, heads, dim, bs)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SsdPrefixCellKey {
    salt: u64,
    row: usize,
    slab_hash: [u8; 32],
}

struct SsdPrefixCellEntry {
    cell: Arc<prefix_state::Cell>,
    bytes: u64,
    last_used: u64,
    slab_chain: Vec<(u32, u64)>,
    is_anchor: bool,
    hits: u32,
}

/// Bounded in-RAM LRU store of recurrent [`prefix_state::Cell`] snapshots paired
/// with content-addressed 1,024-token sealed slabs inside multi-sequence
/// [`super::ssd_kv::SsdKvPool`].
#[derive(Default)]
pub struct SsdPrefixCellStore {
    entries: std::collections::HashMap<SsdPrefixCellKey, SsdPrefixCellEntry>,
    total_bytes: u64,
    clock: u64,
    last_eviction_epoch: u64,
}

impl SsdPrefixCellStore {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
        self.last_eviction_epoch = 0;
    }

    /// Deepest cached prefix row (in tokens) currently stored, or `0` if empty.
    pub fn max_cached_row(&self) -> usize {
        self.entries.keys().map(|k| k.row).max().unwrap_or(0)
    }

    /// All physical `(global_slab, slab_gen)` pairs referenced by at least one
    /// live cached prefix cell.
    pub fn referenced_slabs(&self) -> std::collections::HashSet<(u32, u64)> {
        let mut out = std::collections::HashSet::new();
        for entry in self.entries.values() {
            out.extend(entry.slab_chain.iter().copied());
        }
        out
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn cached_rows_for_test(&self) -> Vec<usize> {
        let mut rows: Vec<usize> = self.entries.keys().map(|k| k.row).collect();
        rows.sort_unstable();
        rows
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn anchor_rows_for_test(&self) -> Vec<usize> {
        let mut rows: Vec<usize> = self
            .entries
            .iter()
            .filter_map(|(k, e)| e.is_anchor.then_some(k.row))
            .collect();
        rows.sort_unstable();
        rows
    }

    /// Pick the next LRU eviction victim.
    ///
    /// When a proven shared anchor (`is_anchor && hits > 0`, e.g. a shared
    /// subagent system prompt hit by multiple sessions) exists, un-hit secondary
    /// anchors (`is_anchor && hits == 0`, e.g. a solo orchestrator prompt) are
    /// evicted FIRST (tier 0), followed by regular tips (tier 1), and proven
    /// shared anchors LAST (tier 2). Before any anchor has been hit, anchors
    /// retain protection above regular tips.
    fn pick_lru_victim(&self) -> Option<SsdPrefixCellKey> {
        let has_proven_anchor = self.entries.values().any(|e| e.is_anchor && e.hits > 0);
        self.entries
            .iter()
            .min_by_key(|(_, e)| {
                let tier: u8 = if has_proven_anchor {
                    if e.is_anchor && e.hits > 0 {
                        2
                    } else if !e.is_anchor {
                        1
                    } else {
                        0
                    }
                } else if e.is_anchor {
                    2
                } else {
                    1
                };
                (tier, e.last_used)
            })
            .map(|(k, _)| *k)
    }

    /// Remove superseded non-anchor tip entries belonging to the exact same
    /// sequence lineage (`salt`, strictly shallower `row`, and `slab_chain`
    /// starts with `entry.slab_chain`), returning total bytes freed.
    pub fn retire_strict_non_anchor_ancestors(
        &mut self,
        salt: u64,
        row: usize,
        slab_chain: &[(u32, u64)],
    ) -> u64 {
        let victims: Vec<SsdPrefixCellKey> = self
            .entries
            .iter()
            .filter_map(|(&key, entry)| {
                (key.salt == salt
                    && !entry.is_anchor
                    && key.row < row
                    && slab_chain.starts_with(&entry.slab_chain))
                .then_some(key)
            })
            .collect();
        let mut freed = 0u64;
        for key in victims {
            if let Some(removed) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
                freed = freed.saturating_add(removed.bytes);
            }
        }
        freed
    }

    /// Prune entries whose physical `(gslab, slab_gen)` chain was evicted,
    /// unsealed, or replaced in `ssd_kv`. Runs in O(1) whenever
    /// `ssd_kv.slab_eviction_epoch()` has not advanced since the last sweep.
    pub fn prune_dead(&mut self, ssd_kv: &super::ssd_kv::SsdKvPool) -> usize {
        let epoch = ssd_kv.slab_eviction_epoch();
        if epoch == self.last_eviction_epoch {
            return 0;
        }
        let before = self.entries.len();
        self.entries
            .retain(|_, entry| ssd_kv.slab_chain_live(&entry.slab_chain));
        self.total_bytes = self.entries.values().map(|e| e.bytes).sum();
        self.last_eviction_epoch = epoch;
        before.saturating_sub(self.entries.len())
    }

    /// If `(salt, row, slab_hash)` ALREADY has a live entry whose bound
    /// physical `(global_slab, slab_gen)` chain is live & sealed for `hashes`
    /// in `ssd_kv`, touch its LRU clock (optionally upgrading `is_anchor`) and
    /// return `true`.
    ///
    /// Prevents a cold sibling from overwriting an already-live shared anchor
    /// (e.g. `10,240`) on a different physical slab while still allowing the
    /// sibling to seal & publish its own unique deeper tip on its own slabs.
    pub fn touch_if_live(
        &mut self,
        salt: u64,
        row: usize,
        slab_hash: [u8; 32],
        hashes: &[[u8; 32]],
        ssd_kv: &super::ssd_kv::SsdKvPool,
        is_anchor: bool,
    ) -> bool {
        let key = SsdPrefixCellKey {
            salt,
            row,
            slab_hash,
        };
        if let Some(existing) = self.entries.get_mut(&key)
            && ssd_kv.slab_chain_live_for_hashes(&existing.slab_chain, hashes)
        {
            self.clock = self.clock.wrapping_add(1).max(1);
            existing.last_used = self.clock;
            existing.is_anchor |= is_anchor;
            true
        } else {
            false
        }
    }

    /// Check whether `(salt, row, slab_hash)` is currently stored with the exact
    /// physical `(global_slab, slab_gen)` lineage `expected_chain` without
    /// modifying its LRU timestamp.
    pub fn contains_verified(
        &self,
        salt: u64,
        row: usize,
        slab_hash: [u8; 32],
        expected_chain: &[(u32, u64)],
    ) -> bool {
        let key = SsdPrefixCellKey {
            salt,
            row,
            slab_hash,
        };
        self.entries
            .get(&key)
            .is_some_and(|e| e.slab_chain.as_slice() == expected_chain)
    }

    /// Mark an existing `(salt, row, slab_hash)` entry matching `expected_chain`
    /// as recently used, optionally upgrading `is_anchor` when the caller
    /// identifies it as a shared prefix anchor.
    pub fn touch_verified(
        &mut self,
        salt: u64,
        row: usize,
        slab_hash: [u8; 32],
        expected_chain: &[(u32, u64)],
        is_anchor: bool,
    ) -> bool {
        let key = SsdPrefixCellKey {
            salt,
            row,
            slab_hash,
        };
        if let Some(existing) = self.entries.get_mut(&key)
            && existing.slab_chain.as_slice() == expected_chain
        {
            self.clock = self.clock.wrapping_add(1).max(1);
            existing.last_used = self.clock;
            existing.is_anchor |= is_anchor;
            existing.hits = existing.hits.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Look up `(salt, row, slab_hash)` verifying its recorded physical slab
    /// chain equals `expected_chain`, touching its LRU clock on hit.
    pub fn get_verified(
        &mut self,
        salt: u64,
        row: usize,
        slab_hash: [u8; 32],
        expected_chain: &[(u32, u64)],
    ) -> Option<Arc<prefix_state::Cell>> {
        let key = SsdPrefixCellKey {
            salt,
            row,
            slab_hash,
        };
        if let Some(existing) = self.entries.get_mut(&key)
            && existing.slab_chain.as_slice() == expected_chain
        {
            self.clock = self.clock.wrapping_add(1).max(1);
            existing.last_used = self.clock;
            return Some(Arc::clone(&existing.cell));
        }
        None
    }

    /// Insert or deduplicate a recurrent `cell` at `(salt, row, slab_hash)` bound
    /// to its exact physical `(global_slab, slab_gen)` lineage `slab_chain`,
    /// evicting oldest LRU entries (non-anchor tips before shared anchors) as
    /// needed so `total_bytes <= max_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn insert(
        &mut self,
        salt: u64,
        row: usize,
        slab_hash: [u8; 32],
        slab_chain: Vec<(u32, u64)>,
        cell: Arc<prefix_state::Cell>,
        is_anchor: bool,
        max_bytes: u64,
    ) -> bool {
        let cell_bytes = cell.bytes();
        if max_bytes == 0
            || cell_bytes > max_bytes
            || slab_chain.is_empty()
            || slab_chain
                .len()
                .saturating_mul(super::ssd_kv::SSD_KV_SLAB_TOKENS)
                != row
        {
            return false;
        }
        let key = SsdPrefixCellKey {
            salt,
            row,
            slab_hash,
        };
        self.clock = self.clock.wrapping_add(1).max(1);
        if let Some(existing) = self.entries.get_mut(&key) {
            if existing.slab_chain == slab_chain {
                existing.last_used = self.clock;
                existing.is_anchor |= is_anchor;
                return true;
            }
            if let Some(removed) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            }
        }
        while self.total_bytes.saturating_add(cell_bytes) > max_bytes && !self.entries.is_empty() {
            let Some(victim_key) = self.pick_lru_victim() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            }
        }
        if self.total_bytes.saturating_add(cell_bytes) > max_bytes {
            return false;
        }
        self.entries.insert(
            key,
            SsdPrefixCellEntry {
                cell,
                bytes: cell_bytes,
                last_used: self.clock,
                slab_chain,
                is_anchor,
                hits: 0,
            },
        );
        self.total_bytes = self.total_bytes.saturating_add(cell_bytes);
        true
    }

    /// Find the deepest slab count `d` in `1..=slab_hashes.len()` whose
    /// recurrent `Cell` is cached for `(salt, d * SSD_KV_SLAB_TOKENS, slab_hashes[d - 1])`
    /// AND whose OWN bound physical `(global_slab, slab_gen)` chain is still
    /// live & sealed for `slab_hashes[..d]` in `ssd_kv`, touching its LRU clock
    /// on hit.
    pub fn find_deepest_match_live(
        &mut self,
        salt: u64,
        slab_hashes: &[[u8; 32]],
        ssd_kv: &super::ssd_kv::SsdKvPool,
    ) -> Option<(usize, Vec<(u32, u64)>, Arc<prefix_state::Cell>)> {
        for d in (1..=slab_hashes.len()).rev() {
            let row = d * super::ssd_kv::SSD_KV_SLAB_TOKENS;
            let key = SsdPrefixCellKey {
                salt,
                row,
                slab_hash: slab_hashes[d - 1],
            };
            if let Some(entry) = self.entries.get_mut(&key)
                && ssd_kv.slab_chain_live_for_hashes(&entry.slab_chain, &slab_hashes[..d])
            {
                self.clock = self.clock.wrapping_add(1).max(1);
                entry.last_used = self.clock;
                entry.hits = entry.hits.saturating_add(1);
                return Some((d, entry.slab_chain.clone(), Arc::clone(&entry.cell)));
            }
        }
        None
    }

    /// Read-only deepest live match (in tokens) directly verifying each
    /// candidate cell's own bound physical `(global_slab, slab_gen)` chain
    /// against `slab_hashes[..d]` in `ssd_kv`, for scheduler prefix probing.
    pub fn find_deepest_match_readonly_live(
        &self,
        salt: u64,
        slab_hashes: &[[u8; 32]],
        ssd_kv: &super::ssd_kv::SsdKvPool,
    ) -> Option<usize> {
        for d in (1..=slab_hashes.len()).rev() {
            let row = d * super::ssd_kv::SSD_KV_SLAB_TOKENS;
            let key = SsdPrefixCellKey {
                salt,
                row,
                slab_hash: slab_hashes[d - 1],
            };
            if let Some(entry) = self.entries.get(&key)
                && ssd_kv.slab_chain_live_for_hashes(&entry.slab_chain, &slab_hashes[..d])
            {
                return Some(row);
            }
        }
        None
    }

    /// Find the deepest slab count `d` in `1..=matched_hashes.len()` whose
    /// recurrent `Cell` is cached for `(salt, d * SSD_KV_SLAB_TOKENS, matched_hashes[d - 1])`
    /// AND matches the exact live physical `(global_slab, slab_gen)` chain
    /// `matched_chain[..d]`, touching its LRU clock on hit.
    pub fn find_deepest_match_verified(
        &mut self,
        salt: u64,
        matched_hashes: &[[u8; 32]],
        matched_chain: &[(u32, u64)],
    ) -> Option<(usize, Arc<prefix_state::Cell>)> {
        let limit = matched_hashes.len().min(matched_chain.len());
        for d in (1..=limit).rev() {
            let row = d * super::ssd_kv::SSD_KV_SLAB_TOKENS;
            if let Some(cell) =
                self.get_verified(salt, row, matched_hashes[d - 1], &matched_chain[..d])
            {
                return Some((d, cell));
            }
        }
        None
    }

    /// Read-only deepest match (tokens) verifying exact physical slab lineage
    /// for scheduler prefix probing.
    pub fn find_deepest_match_readonly_verified(
        &self,
        salt: u64,
        matched_hashes: &[[u8; 32]],
        matched_chain: &[(u32, u64)],
    ) -> Option<usize> {
        let limit = matched_hashes.len().min(matched_chain.len());
        for d in (1..=limit).rev() {
            let row = d * super::ssd_kv::SSD_KV_SLAB_TOKENS;
            if self.contains_verified(salt, row, matched_hashes[d - 1], &matched_chain[..d]) {
                return Some(row);
            }
        }
        None
    }

    /// Reclaim at least `shortfall` bytes by evicting oldest LRU entries
    /// (preferring non-anchor tips before shared anchors).
    pub fn reclaim(&mut self, shortfall: u64) -> u64 {
        let mut freed = 0u64;
        while freed < shortfall && !self.entries.is_empty() {
            let Some(victim_key) = self.pick_lru_victim() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
                freed = freed.saturating_add(removed.bytes);
            }
        }
        freed
    }
}

pub struct Prefix {
    pub cached: usize,
    pub suffix: usize,
    pub match_source: &'static str,
}

enum PrimePrefixOutcome {
    Ready(Prefix),
    FallbackExclusive,
}

struct StagedDiskResume {
    id: EntryId,
    depth: usize,
    cell: prefix_state::Cell,
    draft_window: Option<Arc<prefix_state::PackedDraftWindow>>,
    need: u64,
}
impl PagedPrefix for Prefix {
    fn effective_cached_prefix_len(&self) -> usize {
        self.cached
    }
    fn suffix_len(&self) -> usize {
        self.suffix
    }
    fn prefix_match_source(&self) -> Option<&'static str> {
        Some(self.match_source)
    }
}
impl PagedBackend for Inner {
    type PagedDecode<'a> = PagedStepper<Step<'a>>;
    type PrefixState = Prefix;
    fn prime_prefix_state(
        &mut self,
        tokens: &[u32],
        reuse: bool,
        _: usize,
        _: &[u64],
        salt: u64,
    ) -> Result<Prefix> {
        match self.prime_prefix_state_inner(tokens, reuse, salt, false, true)? {
            PrimePrefixOutcome::Ready(prefix) => Ok(prefix),
            PrimePrefixOutcome::FallbackExclusive => Err(Error::from_reason(
                "Qwen4 scheduled cached-media turn lost its covering prefix and cannot cold-prefill image placeholders without image payloads; restart the turn with image inputs",
            )),
        }
    }
    fn paged_prefill(&mut self, tokens: &[u32], _: &Prefix, stream: Stream) -> Result<MxArray> {
        let total_prompt_len = self.decoder.history.len() + tokens.len();
        self.paged_prefill_with_options(
            tokens,
            &[],
            true,
            total_prompt_len,
            stream,
            SsdKvFinalFlushPolicy::Unbounded,
        )?
        .ok_or_else(|| Error::from_reason("Qwen4 paged prefill produced no logits"))
    }
    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
        Ok(PagedStepper(Step(self)))
    }
    fn admit_paged_speculative_decode(
        &mut self,
        params: &crate::engine::params::ChatParams,
    ) -> Result<bool> {
        // Exclusive paged turns (including multimodal turns) run DFlash2
        // speculative decoding when armed before prefill and direct banks are
        // ready. Native MTP stays on the shared scheduler.
        if !self.exclusive_draft_armed || !self.exclusive_draft_eligible() {
            self.disarm_exclusive_draft_turn();
            return Ok(false);
        }
        let rows = super::decoder::DRAFT_VERIFY_ROWS;
        if self.decoder.history.len() + rows > self.effective_context_limit() {
            self.disarm_exclusive_draft_turn();
            return Ok(false);
        }
        // Explicit output budgets crossing `physical_context_limit()` already
        // migrate at `prime_prefix_state_inner` before prefill mutates a warm
        // prefix. Guard defensively here using only the caller's explicit
        // `max_new_tokens` (never `params.max_new_tokens`, which for omitted
        // budgets is the rest-of-window cap and would wrongly force short
        // exclusive turns onto SSD KV).
        if self.in_chat_barrier
            && self.ssd_kv_plan.is_some()
            && self.decoder.paged.is_some()
            && let Some(explicit_max_new) = self.turn_explicit_max_new_tokens
            && self.decoder.history.len().saturating_add(explicit_max_new)
                > self.physical_context_limit()
        {
            let seq = self.active_seq.unwrap_or(0);
            let salt = self
                .decoder
                .paged
                .as_ref()
                .and_then(|adapter| adapter.request_cache_salt_for(seq))
                .unwrap_or(params.cache_salt);
            self.activate_ssd_kv(seq, salt, true)?;
        }
        self.ensure_barrier_kv_headroom_for_active(rows)?;
        if let Some(adapter) = self.decoder.paged.as_mut()
            && adapter.reserve_rows(rows as u32).is_err()
        {
            self.disarm_exclusive_draft_turn();
            return Ok(false);
        }
        Ok(true)
    }
    fn run_paged_speculative_decode(
        &mut self,
        args: crate::engine::backend::PagedSpeculativeArgs<'_, '_, '_>,
    ) -> Result<()> {
        let draft_block_size = self
            .draft
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 paged speculative decode missing draft"))?
            .model
            .config
            .block_size
            .max(1);
        let block_size = (super::decoder::DRAFT_VERIFY_ROWS - 1).min(draft_block_size);
        let mut params = args.params.clone();
        params.extra_eos_ids = crate::engine::backend::ChatBackend::extra_eos_ids(self);
        let mut rng = rand::rng();
        let turn_token_observer = crate::engine::backend::ChatBackend::turn_token_observer(self);
        self.pending_turn_salt.set(Some(args.params.cache_salt));
        let evicted_before = self.evicted_barrier_seqs.len();
        let outcome = crate::engine::dspark_turn::run_dspark_turn(
            self,
            &mut rng,
            crate::engine::dspark_turn::DsparkTurnArgs {
                y: args.y,
                block_size,
                params: &params,
                reasoning_tracker: args.reasoning_tracker,
                thinking: None,
                profiler: args.profiler,
                max_new_tokens: args.max_new_tokens,
                eos_id: args.eos_id,
                generated_tokens: args.generated_tokens,
                token_history: args.token_history,
                finish_reason: args.finish_reason,
                first_token_instant: args.first_token_instant,
                report_perf: args.report_perf,
                generation_stream: args.generation_stream,
                cancel_flag: args.cancel_flag,
                turn_token_observer,
            },
            args.streaming,
        );
        // Clean up any draft lanes belonging to idle peers evicted inside
        // `DraftStepper`'s `BarrierKvReclaimer` (where `self.draft` was borrowed).
        if self.evicted_barrier_seqs.len() > evicted_before {
            let evicted: Vec<SeqId> = self.evicted_barrier_seqs[evicted_before..].to_vec();
            for victim in evicted {
                self.reset_draft_lane(victim);
            }
        }
        let exclusive_cp = self
            .draft
            .as_mut()
            .and_then(|s| s.exclusive_decode_checkpoint.take());
        let _outcome = outcome?;
        if let Some(seq) = self.active_seq {
            if let Some((cp_seq, depth, cell)) = exclusive_cp
                && cp_seq == seq
            {
                self.store_bf16_decode_checkpoint(seq, depth, cell);
            }
            self.maybe_capture_bf16_decode_checkpoint_exact(seq);
        }
        Ok(())
    }
    /// On Metal INT8 KV pools, the row stays live without publishing decode
    /// blocks (decode rows differ from cold prefill on INT8). On lossless BF16
    /// paged CUDA (Design B), promotes the deepest rolling decode checkpoint to
    /// durable `StateClass::Ordinary` and extends SSD write-behind so follow-up
    /// turns after peer eviction resume through the assistant reply + tool calls.
    fn finalize_paged_turn(&mut self, reuse: bool, _salt: u64) {
        self.decoder.abort_ssd_kv_prefetch();
        set_last_prefill_slice_synchronized(self, false);
        self.preserve_warm_paged_on_abort = false;
        self.preserve_warm_ssd_on_abort = None;
        self.turn_explicit_max_new_tokens = None;
        let seq = self.active_seq.unwrap_or(0);
        self.ssd_kv_no_publish_seqs.remove(&seq);
        self.prefix_states.clear_seq_prefix_breakpoints(seq);
        self.decoder.clear_scheduled_chunk_ple_for(seq);
        if self.exclusive_draft_armed {
            self.exclusive_draft_armed = false;
            self.end_draft_turn(seq);
        } else {
            self.clear_staged_adopted_archive(seq);
        }
        let mut keep_reuse = reuse;
        let mut promote_reuse = reuse;
        let mut invalidate_seq = false;
        if let Err(err) = self.decoder.check_tree_commit_failed(seq) {
            tracing::warn!(
                target: "mlx_core::qwen4_exp::prefix",
                seq,
                error = %err,
                "quarantined Metal tree commit failure on turn close; invalidating warm cache for seq"
            );
            invalidate_seq = true;
        }
        if self.decoder.has_pending_tree_commit() {
            let owners = self.decoder.pending_tree_commit_owners().to_vec();
            if let Err(err) = self
                .decoder
                .eval_pending_tree_commit("qwen4::decoder::finalize_paged_turn")
            {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    owners = ?owners,
                    error = %err,
                    "failed to confirm pending Metal tree commit on turn close; quarantining peers and invalidating failed owners"
                );
                crate::array::synchronize();
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
                self.decoder.discard_pending_tree_commit();
                for &owner in &owners {
                    if owner != seq {
                        self.decoder
                            .mark_tree_commit_failed(owner, err.reason.clone());
                    }
                }
                if owners.is_empty() || owners.contains(&seq) {
                    invalidate_seq = true;
                }
            }
        }
        self.decoder.clear_tree_commit_failed(seq);
        if invalidate_seq {
            if self.decoder.pending_tree_commit_only_owner(seq) {
                self.decoder.discard_pending_tree_commit();
            }
            keep_reuse = false;
            promote_reuse = false;
        }
        if keep_reuse {
            if let Err(err) = self.decoder.settle_cuda_pending_gdn() {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    error = %err,
                    "failed to settle pending CUDA deferred GDN state on turn close; skipping Design B checkpoint promotion"
                );
                promote_reuse = false;
            }
            if let Err(err) = self.decoder.settle_metal_pending_gdn() {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    error = %err,
                    "failed to settle pending Metal deferred GDN state on turn close; skipping Design B checkpoint promotion"
                );
                promote_reuse = false;
            }
        }
        let (promoted, capture_failed) =
            self.promote_bf16_decode_checkpoint_on_close(seq, promote_reuse);
        if capture_failed || self.decoder.check_tree_commit_failed(seq).is_err() {
            keep_reuse = false;
            promote_reuse = false;
            self.decoder.clear_tree_commit_failed(seq);
        }
        let final_id = promote_reuse
            .then(|| {
                promoted.or_else(|| {
                    self.prefix_states
                        .turns
                        .get(&seq)
                        .and_then(|turn| turn.replay.map(|(id, _)| id))
                })
            })
            .flatten();
        self.close_prefix_turn_with_final_opts(
            seq,
            final_id,
            false,
            !keep_reuse && !invalidate_seq && !capture_failed,
        );
        if let Some(adapter) = &mut self.decoder.paged {
            let result = if keep_reuse {
                adapter.finalize_turn_keep_live_no_prefix()
            } else if adapter.block_table_for(seq).is_some() {
                adapter.release_request_for(seq).map(|_| ())
            } else {
                adapter.release_request().map(|_| ())
            };
            if result.is_err() || !keep_reuse {
                self.decoder.reset();
                self.clear_saved_history();
            }
        } else if self.decoder.ssd_kv.is_some() {
            let exclusive_owner = self
                .ssd_kv_owner
                .is_some_and(|(owner_seq, _)| owner_seq == seq);
            let multi_seq_member = self.ssd_kv_owner.is_none()
                && self
                    .decoder
                    .ssd_kv
                    .as_ref()
                    .is_some_and(|ssd_kv| ssd_kv.has_seq(seq));
            if exclusive_owner {
                if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                    ssd_kv.log_phase_delta("turn_end");
                }
                if !keep_reuse {
                    self.decoder.reset();
                    self.clear_saved_history();
                    if let Err(err) = self.deactivate_ssd_kv_and_restore_paged() {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp::ssd_kv",
                            seq,
                            error = %err,
                            "failed to restore LayerKVPool on finalize_paged_turn (reuse=false)"
                        );
                    }
                } else {
                    let sync_res = self.decoder.ssd_kv.as_mut().map(|ssd_kv| {
                        ssd_kv.eval_pending_gpu_writes()?;
                        if let Err(err) =
                            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                                "qwen4::ssd_kv::finalize_paged_turn",
                            )
                        {
                            ssd_kv.latch_gpu_fault(&err);
                            return Err(err);
                        }
                        ssd_kv.note_gpu_streams_synced_checked();
                        ssd_kv.check_writer_health()?;
                        if !ssd_kv.has_normal_kv_planes() {
                            return Err(Error::from_reason(
                                "SsdKvPool missing normal KV planes on turn close",
                            ));
                        }
                        Ok(())
                    });
                    if let Some(Err(err)) = sync_res {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp::ssd_kv",
                            seq,
                            error = %err,
                            "failed to flush/sync pending SSD KV GPU writes or writer unhealthy on turn close; invalidating warm SSD KV cache"
                        );
                        self.decoder.reset();
                        self.clear_saved_history();
                        let _ = self.deactivate_ssd_kv_and_restore_paged();
                        keep_reuse = false;
                    }
                }
            } else if multi_seq_member {
                if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                    ssd_kv.log_phase_delta("turn_end");
                }
                self.try_restore_retryable_ssd_kv_planes();
                if self.decoder.ssd_kv.as_ref().is_none_or(|s| !s.has_seq(seq)) {
                    keep_reuse = false;
                }
                if self.ssd_kv_is_poisoned() {
                    let _ = self.recover_poisoned_ssd_kv_pool();
                    keep_reuse = false;
                } else if !keep_reuse {
                    self.decoder.clear_ssd_kv_prefetch_for_seq(seq);
                    self.decoder.reset();
                    self.clear_saved_history();
                    if self.decoder.active_ssd_seq == Some(seq) {
                        self.decoder.active_ssd_seq = None;
                    }
                    let mut should_restore = false;
                    let mut poisoned_after = false;
                    if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                        let _ = ssd_kv.eval_pending_gpu_writes();
                        let rel = ssd_kv.release_seq(seq);
                        if rel.is_err()
                            || ssd_kv.is_gpu_faulted()
                            || !ssd_kv.has_normal_kv_planes()
                            || ssd_kv.check_writer_health().is_err()
                        {
                            poisoned_after = true;
                        } else {
                            self.ssd_prefix_cells.prune_dead(ssd_kv);
                        }
                    }
                    if !poisoned_after {
                        self.prune_orphaned_ssd_kv_slabs();
                        if self.ssd_kv_is_poisoned() {
                            poisoned_after = true;
                        } else if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
                            should_restore = ssd_kv.active_seq_count() == 0
                                && self.open_turns.is_empty()
                                && (ssd_kv.cached_unpinned_slab_count() == 0
                                    || self.ssd_prefix_cells.is_empty());
                        }
                    }
                    if poisoned_after {
                        let _ = self.recover_poisoned_ssd_kv_pool();
                    } else if should_restore {
                        let _ = self.deactivate_ssd_kv_and_restore_paged();
                    }
                } else {
                    let sync_res = self.decoder.ssd_kv.as_mut().map(|ssd_kv| {
                        ssd_kv.eval_pending_gpu_writes()?;
                        if let Err(err) =
                            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                                "qwen4::ssd_kv::finalize_paged_turn_multi",
                            )
                        {
                            ssd_kv.latch_gpu_fault(&err);
                            return Err(err);
                        }
                        ssd_kv.note_gpu_streams_synced_checked();
                        ssd_kv.check_writer_health()?;
                        if !ssd_kv.has_normal_kv_planes() {
                            return Err(Error::from_reason(
                                "SsdKvPool missing normal KV planes on turn close",
                            ));
                        }
                        Ok(())
                    });
                    if let Some(Err(err)) = sync_res {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp::ssd_kv",
                            seq,
                            error = %err,
                            "failed to flush/sync multi-seq SSD KV writes on turn close; releasing sequence"
                        );
                        self.decoder.clear_ssd_kv_prefetch_for_seq(seq);
                        self.decoder.reset();
                        self.clear_saved_history();
                        if self.ssd_kv_is_poisoned() {
                            self.clear_ssd_prefix_cells();
                            let _ = self.recover_poisoned_ssd_kv_pool();
                        } else {
                            let mut should_restore = false;
                            let mut poisoned_after = false;
                            if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                                let rel = ssd_kv.release_seq(seq);
                                if rel.is_err()
                                    || ssd_kv.is_gpu_faulted()
                                    || !ssd_kv.has_normal_kv_planes()
                                    || ssd_kv.check_writer_health().is_err()
                                {
                                    poisoned_after = true;
                                } else {
                                    self.ssd_prefix_cells.prune_dead(ssd_kv);
                                }
                            }
                            if !poisoned_after {
                                self.prune_orphaned_ssd_kv_slabs();
                                if self.ssd_kv_is_poisoned() {
                                    poisoned_after = true;
                                } else if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
                                    should_restore = ssd_kv.active_seq_count() == 0
                                        && self.open_turns.is_empty()
                                        && (ssd_kv.cached_unpinned_slab_count() == 0
                                            || self.ssd_prefix_cells.is_empty());
                                }
                            }
                            if poisoned_after {
                                let _ = self.recover_poisoned_ssd_kv_pool();
                            } else if should_restore {
                                let _ = self.deactivate_ssd_kv_and_restore_paged();
                            }
                        }
                        keep_reuse = false;
                    }
                }
            } else {
                let restored_ssd_kv = self.try_restore_retryable_ssd_kv_planes();
                if self.ssd_kv_is_poisoned() {
                    let _ = self.recover_poisoned_ssd_kv_pool();
                    keep_reuse = false;
                } else if restored_ssd_kv && self.should_deactivate_idle_multi_seq_ssd_kv() {
                    self.decoder.reset();
                    self.clear_saved_history();
                    let _ = self.deactivate_ssd_kv_and_restore_paged();
                    keep_reuse = false;
                } else if !keep_reuse {
                    self.decoder.reset();
                    self.clear_saved_history();
                }
            }
        } else if !keep_reuse {
            self.decoder.reset();
            self.clear_saved_history();
        }
        if !keep_reuse {
            self.decoder.clear_gather_block_cache();
            self.reset_draft_lane(seq);
            self.prefix_states.clear_row_idle(seq);
        } else if !self.open_turns.contains(&seq) {
            self.prefix_states
                .note_row_idle(seq, std::time::Instant::now());
        }
        if let Some(adapter) = self.decoder.paged.as_ref() {
            self.decoder
                .weights
                .live
                .sync_prefix_cache_evictions(adapter.prefix_cache_evictions());
        }
    }
    fn save_paged_history(&mut self, _: &[u32], _: &[u32], _: bool, reuse: bool) -> Result<()> {
        // The scalar decoder consumes only forwarded tokens, including on a
        // length exit. Save that exact frontier, never an unconsumed sample.
        if reuse {
            self.sync_saved_history_from_decoder();
        } else {
            self.decoder.reset();
            self.clear_saved_history();
        }
        Ok(())
    }
    /// States published before the failure stay: each was published only
    /// once its blocks were registered. Unpromoted rolling decode checkpoints
    /// are retired without touching prefill / `BP1` / `BP2` anchors.
    fn abort_paged_turn(&mut self) {
        self.decoder.abort_ssd_kv_prefetch();
        set_last_prefill_slice_synchronized(self, false);
        self.turn_explicit_max_new_tokens = None;
        let seq = self.active_seq.unwrap_or(0);
        self.ssd_kv_no_publish_seqs.remove(&seq);
        self.prefix_states.clear_seq_prefix_breakpoints(seq);
        self.decoder.clear_scheduled_chunk_ple_for(seq);
        let preserve_warm_paged = std::mem::take(&mut self.preserve_warm_paged_on_abort);
        let preserve_warm_ssd = self.preserve_warm_ssd_on_abort.take();
        if preserve_warm_paged && self.decoder.paged.is_some() {
            // `prime_prefix_state_inner` failed pre-commit before releasing live
            // requests or dropping `LayerKVPool` (e.g. cancellation during
            // migration staging, unwritable swap dir, insufficient free disk
            // space, or memory-ceiling refusal). Preserve the live paged
            // session, its `saved_history`, and its draft lane cleanly.
            self.disarm_exclusive_draft_turn();
            self.media_specs.remove(&seq);
            self.prefill_runs.remove(&seq);
            if self.decoder.history.is_empty() {
                if let Some(adapter) = &mut self.decoder.paged
                    && !adapter.is_live_for_continue_for(seq)
                    && adapter.block_table_for(seq).is_some()
                {
                    let _ = adapter.release_request_for(seq);
                }
                if self.active_seq == Some(seq) {
                    self.active_seq = None;
                    self.row_last_used.remove(&seq);
                }
            }
            return;
        }
        if preserve_warm_ssd == Some(seq)
            && (self.ssd_kv_owner.is_some_and(|(owner, _)| owner == seq)
                || (self.ssd_kv_owner.is_none()
                    && self.decoder.ssd_kv.as_ref().is_some_and(|s| s.has_seq(seq))))
            && self
                .decoder
                .ssd_kv
                .as_ref()
                .is_some_and(|s| s.check_writer_health().is_ok() && s.has_normal_kv_planes())
        {
            // `prime_prefix_state_inner` failed pre-commit BEFORE mutating the
            // active owner's healthy warm `SsdKvPool` or `decoder.history`
            // (e.g. over-context refusal, early cancellation, or lazy ViT
            // failure). Preserve the warm SSD KV frontier, `saved_history`,
            // and draft lane cleanly so the next continuation retries warm.
            self.disarm_exclusive_draft_turn();
            self.media_specs.remove(&seq);
            self.prefill_runs.remove(&seq);
            return;
        }
        self.exclusive_draft_armed = false;
        self.clear_staged_adopted_archive(seq);
        self.media_specs.remove(&seq);
        self.prefill_runs.remove(&seq);
        self.sync_open_mtp_wave_before_drain(
            "qwen4::mtp::abort_turn_eval",
            "qwen4::mtp::abort_turn_sync",
        );
        self.sync_open_metal_multi_lane_tree_before_drain(
            "qwen4::multi_lane_tree_metal::abort_turn_sync",
        );
        self.abort_scheduled_solo_verify_tree_impl(seq);
        self.abort_scheduled_solo_verify_tree_metal(seq);
        self.abort_scheduled_multi_lane_verify_tree_impl(&[seq]);
        self.abort_scheduled_multi_lane_verify_tree_metal(&[seq]);
        if self.decoder.pending_tree_commit_only_owner(seq) {
            if self
                .decoder
                .flush_pending_tree_commit("qwen4::decoder::abort_paged_turn")
                .is_err()
            {
                crate::array::synchronize();
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
            }
            self.decoder.discard_pending_tree_commit();
        } else if self.decoder.has_pending_tree_commit() {
            let owners = self.decoder.pending_tree_commit_owners().to_vec();
            if let Err(err) = self
                .decoder
                .eval_pending_tree_commit("qwen4::decoder::abort_paged_turn")
            {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    owners = ?owners,
                    error = %err,
                    "live peer's pending Metal tree commit failed during abort_paged_turn; quarantining surviving peers"
                );
                crate::array::synchronize();
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
                self.decoder.discard_pending_tree_commit();
                for owner_seq in owners {
                    if owner_seq != seq {
                        self.decoder
                            .mark_tree_commit_failed(owner_seq, err.reason.clone());
                    }
                }
            }
        }
        self.decoder.clear_tree_commit_failed(seq);
        self.prefix_states.clear_row_idle(seq);
        self.discard_bf16_decode_checkpoint(seq);
        self.close_prefix_turn(seq);
        let owns_ssd_kv = self
            .ssd_kv_owner
            .is_some_and(|(owner_seq, _)| owner_seq == seq);
        let multi_seq_member = self.ssd_kv_owner.is_none()
            && self
                .decoder
                .ssd_kv
                .as_ref()
                .is_some_and(|ssd_kv| ssd_kv.has_seq(seq));
        if let Some(adapter) = &mut self.decoder.paged {
            drain_paged_writes_before_release(adapter);
            let _ = adapter.release_request();
        } else if self.decoder.ssd_kv.is_some() {
            let restored_ssd_kv = self.try_restore_retryable_ssd_kv_planes();
            if self.ssd_kv_is_poisoned() {
                let _ = self.recover_poisoned_ssd_kv_pool();
            } else if owns_ssd_kv {
                if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                    ssd_kv.discard_pending_gpu_writes();
                }
                self.decoder.reset();
                self.clear_saved_history();
                let _ = self.deactivate_ssd_kv_and_restore_paged();
            } else if multi_seq_member {
                self.decoder.clear_ssd_kv_prefetch_for_seq(seq);
                if self.decoder.active_ssd_seq == Some(seq) {
                    self.decoder.active_ssd_seq = None;
                }
                let mut should_restore = false;
                let mut poisoned_after = false;
                if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                    let _ = ssd_kv.eval_pending_gpu_writes();
                    let rel = ssd_kv.release_seq(seq);
                    if rel.is_err()
                        || ssd_kv.is_gpu_faulted()
                        || !ssd_kv.has_normal_kv_planes()
                        || ssd_kv.check_writer_health().is_err()
                    {
                        poisoned_after = true;
                    } else {
                        self.ssd_prefix_cells.prune_dead(ssd_kv);
                    }
                }
                if !poisoned_after {
                    self.prune_orphaned_ssd_kv_slabs();
                    if self.ssd_kv_is_poisoned() {
                        poisoned_after = true;
                    } else if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
                        should_restore = ssd_kv.active_seq_count() == 0
                            && self.open_turns.is_empty()
                            && (ssd_kv.cached_unpinned_slab_count() == 0
                                || self.ssd_prefix_cells.is_empty());
                    }
                }
                self.decoder.reset();
                self.clear_saved_history();
                if poisoned_after {
                    let _ = self.recover_poisoned_ssd_kv_pool();
                } else if should_restore {
                    let _ = self.deactivate_ssd_kv_and_restore_paged();
                }
            } else if restored_ssd_kv && self.should_deactivate_idle_multi_seq_ssd_kv() {
                self.decoder.reset();
                self.clear_saved_history();
                let _ = self.deactivate_ssd_kv_and_restore_paged();
            }
        } else {
            synchronize_gpu_streams();
        }
        self.reset_draft_lane(seq);
        let _ = self.decoder.take_prefill_ckpt();
        if self.decoder.ssd_kv.is_some() && !owns_ssd_kv && !multi_seq_member {
            // A non-owner aborted before acquiring `decoder.ssd_kv`: clear only
            // its active transient state while leaving the current SSD KV
            // owner's warm pool and parked `DecoderState` in `self.rows` intact.
            if self.active_seq == Some(seq) || self.active_seq.is_none() {
                self.decoder.reset();
                self.clear_saved_history();
                if self.active_seq == Some(seq) {
                    self.active_seq = None;
                    self.row_last_used.remove(&seq);
                }
            }
        } else {
            self.decoder.reset();
            self.clear_saved_history();
        }
    }
}

impl Inner {
    /// Whether `seq` is currently associated with an image-bearing turn or live
    /// media row (including Shape 1 live continuations and Shape 2 scheduled
    /// cached-image turns).
    pub fn seq_has_media(&self, seq: SeqId) -> bool {
        self.media_specs.contains_key(&seq)
            || self
                .prefix_states
                .turns
                .get(&seq)
                .is_some_and(|turn| turn.is_media)
            || if self.active_seq == Some(seq) {
                self.decoder.has_media_rope() || !self.decoder.media_digests.is_empty()
            } else {
                self.rows
                    .get(&seq)
                    .is_some_and(super::decoder::DecoderState::has_media)
            }
    }

    fn has_stored_media_prefix(&self, salt: u64) -> bool {
        self.prefix_states.has_any_media_entry(salt, false)
    }

    fn seq_needs_spliced_media_embeddings(&self, seq: SeqId, start: usize, end: usize) -> bool {
        self.media_specs.get(&seq).is_some_and(|spec| {
            !spec.cached_features.is_empty() && spec.overlaps_image_run(start, end)
        })
    }

    fn media_pass_plan_and_keys(
        &self,
        tokens: &[u32],
        image_runs: &[(usize, usize)],
        image_token_positions: &[(u32, u64)],
        publish: bool,
    ) -> (Vec<usize>, Vec<usize>, Vec<Vec<u64>>) {
        let mut cuts = prefix_state::boundaries(tokens, &self.prefix_states.open);
        if self.pass_invariant_text_keys_enabled() {
            if let Some(last_image_end) = image_runs.iter().map(|&(_, end)| end).max() {
                let aligned = last_image_end.next_multiple_of(prefix_state::BLOCK_ROWS);
                if aligned > 0 && aligned < tokens.len() {
                    cuts.push(aligned);
                }
            }
        } else {
            for &(_, end) in image_runs {
                let aligned = end.next_multiple_of(prefix_state::BLOCK_ROWS);
                if aligned > 0 && aligned < tokens.len() {
                    cuts.push(aligned);
                }
            }
        }
        cuts.sort_unstable();
        cuts.dedup();
        let ends = prefix_state::pass_ends(tokens.len(), &cuts, |row| {
            self.decoder
                .prefill_rows_at_mode(row, self.decoder.metal_media_tiled_qsa_eligible())
        });
        let keys = if !publish {
            Vec::new()
        } else if self.pass_invariant_text_keys_enabled() {
            prefix_state::pass_invariant_media_keys(
                tokens,
                self.vision.fingerprint(),
                image_runs,
                image_token_positions,
            )
        } else {
            prefix_state::image_block_keys(
                tokens,
                &ends,
                self.decoder.prefill_slice_size(),
                self.vision.fingerprint(),
                image_token_positions,
            )
        };
        (cuts, ends, keys)
    }

    fn probe_live_covering_media_prefix(
        &self,
        seq: SeqId,
        tokens: &[u32],
        salt: u64,
        spec: &super::media::MediaPrefixSpec,
    ) -> Option<usize> {
        let adapter = self.decoder.paged.as_ref()?;
        if adapter.is_live_for_continue_for(seq)
            && adapter.request_cache_salt_for(seq) == Some(salt)
        {
            let live = if self.active_seq == Some(seq) {
                Some((
                    self.decoder.history.as_slice(),
                    self.decoder.media_digests.as_slice(),
                ))
            } else {
                self.rows
                    .get(&seq)
                    .map(|state| (state.history(), state.media_digests()))
            };
            if let Some((history, digests)) = live
                && !history.is_empty()
                && digests == spec.digests.as_slice()
                && history.len() >= spec.last_image_end
                && tokens.len() > history.len()
                && tokens.starts_with(history)
            {
                return Some(history.len());
            }
        }
        None
    }

    /// Normalize and install per-sequence explicit structural prefix
    /// breakpoints (`cache_control` / `<system-reminder>`) for `seq`, flooring
    /// raw token offsets to `BLOCK_ROWS = 32`.
    pub fn set_seq_prefix_breakpoints_inner(
        &mut self,
        seq: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        if self.decoder.paged.is_none() && self.decoder.ssd_kv.is_none() {
            self.prefix_states.clear_seq_prefix_breakpoints(seq);
            return;
        }
        self.prefix_states
            .set_seq_prefix_breakpoints(seq, prompt_tokens, breakpoints);
    }

    fn scheduled_prefix_probe_text(
        &self,
        seq: Option<SeqId>,
        tokens: &[u32],
        tokens_identity: Option<&Arc<()>>,
        cache_salt: u64,
    ) -> u32 {
        if tokens.len() < prefix_state::BLOCK_ROWS || tokens.contains(&(IMAGE_TOKEN_ID as u32)) {
            return 0;
        }
        let Some(adapter) = self.decoder.paged.as_ref() else {
            if self.ssd_kv_prefix_publish_capable()
                && let Some(ssd_kv) = self.decoder.ssd_kv.as_ref()
                && tokens.len() > super::ssd_kv::SSD_KV_SLAB_TOKENS
                && !self.ssd_prefix_cells.is_empty()
            {
                let slab_hashes = super::ssd_kv::ssd_kv_slab_hashes_for_tokens(
                    cache_salt,
                    &tokens[..tokens.len() - 1],
                );
                return self
                    .ssd_prefix_cells
                    .find_deepest_match_readonly_live(cache_salt, &slab_hashes, ssd_kv)
                    .unwrap_or(0) as u32;
            }
            return 0;
        };
        if self.prefix_states.store.entries().next().is_none() {
            return 0;
        }
        let grid = self.decoder.prefill_slice_size();
        let pass_invariant = self.pass_invariant_text_keys_enabled();
        let keys = if pass_invariant {
            prefix_state::bf16_text_keys(tokens)
        } else {
            let cuts = prefix_state::boundaries(tokens, &self.prefix_states.open);
            let anchors = self.prefix_states.anchors_for_seq(seq, tokens);
            let pass_cuts = prefix_state::merge_cuts(&cuts, &anchors);
            let ends = prefix_state::pass_ends(tokens.len(), &pass_cuts, |row| {
                self.decoder.prefill_rows_at(row)
            });
            prefix_state::pass_keys(tokens, &ends, grid)
        };
        self.prefix_states
            .match_ram_cached(
                adapter,
                tokens,
                tokens_identity,
                &keys,
                cache_salt,
                grid,
                pass_invariant,
            )
            .map_or(0, |hit| hit.depth as u32)
    }

    fn probe_stored_media_ram(
        &self,
        tokens: &[u32],
        salt: u64,
        spec: &super::media::MediaPrefixSpec,
    ) -> Option<usize> {
        if tokens.len() < prefix_state::BLOCK_ROWS {
            return None;
        }
        let adapter = self.decoder.paged.as_ref()?;
        let grid = self.decoder.prefill_slice_size();
        let pass_invariant = self.pass_invariant_text_keys_enabled();
        let vision_fingerprint = self.vision.fingerprint();
        let media_tiled_qsa = self.decoder.metal_media_tiled_qsa_eligible();
        if let Some(plan) = spec.prepared_plan.as_deref().filter(|plan| {
            plan.matches(
                tokens,
                salt,
                grid,
                pass_invariant,
                vision_fingerprint,
                media_tiled_qsa,
            )
        }) {
            let probe_gen = self.prefix_states.probe_generation();
            let store_gen = self.prefix_states.store.generation();
            let allocator_id = adapter.allocator_identity();
            if let Some(cached) = spec.cached_ram_probe.get()
                && cached.probe_gen == probe_gen
                && cached.store_gen == store_gen
                && cached.allocator_id == allocator_id
                && cached.removal_epoch == adapter.prefix_cache_removal_epoch()
            {
                let vision_still_valid = match cached.ram_depth {
                    Some(depth) if depth < spec.last_image_end => {
                        self.vision_cache_covers_from(spec, depth, salt)
                    }
                    _ => true,
                };
                if vision_still_valid {
                    return cached.ram_depth;
                }
            }
            let (hit, removal_epoch) = self
                .prefix_states
                .match_media_or_partial_ram_with_chain_and_epoch(
                    adapter,
                    tokens,
                    &plan.keys,
                    &plan.chain,
                    salt,
                    grid,
                    spec,
                    |depth| self.vision_cache_covers_from(spec, depth, salt),
                );
            let ram_depth = hit.map(|h| h.depth);
            spec.cached_ram_probe
                .set(Some(super::media::CachedRamProbe {
                    probe_gen,
                    store_gen,
                    allocator_id,
                    removal_epoch,
                    ram_depth,
                }));
            return ram_depth;
        }
        let (_, _, keys) = self.media_pass_plan_and_keys(
            tokens,
            &spec.image_runs,
            &spec.image_token_positions,
            true,
        );
        let chain = self
            .prefix_states
            .store
            .compute_chain(crate::disk_tier::store::Lineage {
                tokens,
                extra_keys: &keys,
                salt,
            });
        self.prefix_states
            .match_media_or_partial_ram_with_chain_and_epoch(
                adapter,
                tokens,
                &keys,
                &chain,
                salt,
                grid,
                spec,
                |depth| self.vision_cache_covers_from(spec, depth, salt),
            )
            .0
            .map(|hit| hit.depth)
    }

    fn probe_covering_media_prefix(
        &self,
        seq: SeqId,
        tokens: &[u32],
        salt: u64,
        spec: &super::media::MediaPrefixSpec,
    ) -> Option<usize> {
        // 1. Live warm continuation on `seq` covering all images.
        if let Some(live_depth) = self.probe_live_covering_media_prefix(seq, tokens, salt, spec) {
            return Some(live_depth);
        }
        // 2 & 3. RAM-resident covering or partial-image media prefix cell with
        //        hot KV chain (disk-only media prefixes route to the exclusive
        //        barrier so SSD staging/validation runs before any idle peer
        //        eviction).
        self.probe_stored_media_ram(tokens, salt, spec)
    }

    pub(super) fn turn_uses_ssd_kv(
        &self,
        prompt_tokens: usize,
        explicit_output: usize,
        warm: bool,
    ) -> bool {
        if self.ssd_kv_plan.is_none() {
            return false;
        }
        let physical_limit = self.physical_context_limit();
        let headroom = ssd_kv_exclusive_headroom(physical_limit);
        prompt_tokens.saturating_add(headroom) > physical_limit
            || prompt_tokens.saturating_add(explicit_output) > physical_limit
            || (self.decoder.ssd_kv.is_some() && warm)
    }

    fn prime_prefix_state_inner(
        &mut self,
        tokens: &[u32],
        reuse: bool,
        salt: u64,
        allow_media_fallback: bool,
        allow_disk: bool,
    ) -> Result<PrimePrefixOutcome> {
        self.preserve_warm_paged_on_abort = false;
        self.preserve_warm_ssd_on_abort = None;
        if let Some(adapter) = self.decoder.paged.as_ref() {
            self.decoder
                .weights
                .live
                .sync_prefix_cache_evictions(adapter.prefix_cache_evictions());
        }
        self.ensure_kv_pool_restored()?;
        let seq = self.active_seq.unwrap_or(0);
        if reuse {
            self.ssd_kv_no_publish_seqs.remove(&seq);
        } else {
            self.ssd_kv_no_publish_seqs.insert(seq);
        }
        self.activate_row(seq)?;
        if let Some(media) = self.media_prefill.as_mut() {
            media.cache_salt = salt;
        }
        let mut media_spec = self.media_specs.get(&seq).cloned();
        let healthy_warm_ssd_owner = (self.ssd_kv_owner.is_some_and(|(owner, _)| owner == seq)
            || (self.ssd_kv_owner.is_none()
                && self.decoder.ssd_kv.as_ref().is_some_and(|s| s.has_seq(seq))))
            && self
                .decoder
                .ssd_kv
                .as_ref()
                .is_some_and(|s| s.check_writer_health().is_ok() && s.has_normal_kv_planes())
            && !self.decoder.history.is_empty();
        // Read-only live-continuation check BEFORE evicting idle victims or
        // mutating `adapter`/`self.decoder`, so a rejected image continuation
        // or lazy vision failure cannot destroy an unrelated live session.
        let media_matches = match (&self.media_prefill, &media_spec) {
            (Some(media), _) => super::media::digest_words(&media.digests)
                .is_some_and(|words| self.decoder.media_digests == words),
            (None, Some(spec)) => {
                self.decoder.media_digests == spec.digests
                    && self.decoder.history.len() >= spec.last_image_end
            }
            (None, None) => true,
        };
        let adapter_warm = if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
            let seq_matches = if self.ssd_kv_owner.is_some() {
                self.ssd_kv_owner == Some((seq, salt))
            } else {
                ssd_kv.has_seq(seq) && ssd_kv.seq_salt(seq) == Some(salt)
            };
            seq_matches && ssd_kv.check_writer_health().is_ok() && ssd_kv.has_normal_kv_planes()
        } else {
            self.decoder.paged.as_ref().is_none_or(|adapter| {
                adapter.is_live_for_continue_for(seq)
                    && adapter.request_cache_salt_for(seq) == Some(salt)
            })
        };
        let mut warm = reuse
            && media_matches
            && adapter_warm
            && !self.decoder.history.is_empty()
            && tokens.len() > self.decoder.history.len()
            && tokens.starts_with(&self.decoder.history);
        // Hard safety guard: unconditionally refuse to cold-prefill `<|image_pad|>`
        // without `media_prefill` or a scheduled `media_spec` covering lookup.
        if !warm
            && self.media_prefill.is_none()
            && media_spec.is_none()
            && tokens.contains(&(IMAGE_TOKEN_ID as u32))
        {
            if allow_media_fallback {
                return Ok(PrimePrefixOutcome::FallbackExclusive);
            }
            if healthy_warm_ssd_owner {
                self.preserve_warm_ssd_on_abort = Some(seq);
            }
            return Err(Error::from_reason(
                "Qwen4 image continuation lost its live prefix (for example after a cache_salt change or eviction) and cannot cold-prefill image placeholders without image payloads; restart the turn with image inputs",
            ));
        }
        // Reject prompts that exceed the effective context window BEFORE any
        // SSD read, lazy ViT load, or parked-peer eviction.
        let effective_context = self.effective_context_limit();
        if tokens.len() > effective_context {
            if healthy_warm_ssd_owner {
                self.preserve_warm_ssd_on_abort = Some(seq);
            }
            return Err(Error::from_reason(format!(
                "context_length_exceeded: prompt ({}) exceeds effective context window ({effective_context})",
                tokens.len()
            )));
        }
        // Scheduled multi-sequence `SsdKvPool` path: when `SsdKvPool` is active
        // in multi-seq mode (`!in_chat_barrier && ssd_kv_owner.is_none()`),
        // register/reset ONLY `seq` without tearing down `SsdKvPool` or
        // disturbing any sibling sequence sharing the pool. If the pool is
        // poisoned (e.g. latched non-OOM `gpu_fault`), tear it down and restore
        // a healthy `LayerKVPool` before continuing.
        if !self.in_chat_barrier && self.decoder.ssd_kv.is_some() && self.ssd_kv_owner.is_none() {
            self.try_restore_retryable_ssd_kv_planes();
            if self.ssd_kv_is_poisoned() {
                let _ = self.recover_poisoned_ssd_kv_pool();
                self.activate_row(seq)?;
                if !reuse {
                    self.ssd_kv_no_publish_seqs.insert(seq);
                }
                warm = false;
                if self.decoder.paged.is_some() && self.supports_scheduled_ssd_kv() {
                    let physical_limit = self.physical_context_limit();
                    let headroom = ssd_kv_exclusive_headroom(physical_limit);
                    let explicit_output = self.turn_explicit_max_new_tokens.unwrap_or(0);
                    let needs_ssd_kv = tokens.len().saturating_add(headroom) > physical_limit
                        || tokens.len().saturating_add(explicit_output) > physical_limit;
                    if needs_ssd_kv && media_spec.is_none() && self.media_prefill.is_none() {
                        let _ = self.promote_paged_to_multi_seq_ssd_kv_for(Some(seq))?;
                        if !reuse {
                            self.ssd_kv_no_publish_seqs.insert(seq);
                        }
                    }
                }
            } else if warm
                && self
                    .decoder
                    .ssd_kv
                    .as_ref()
                    .is_some_and(|ssd_kv| !ssd_kv.has_seq(seq))
            {
                warm = false;
            }
        }
        if !self.in_chat_barrier && self.decoder.ssd_kv.is_some() && self.ssd_kv_owner.is_none() {
            if !warm && media_spec.is_some() {
                if allow_media_fallback {
                    return Ok(PrimePrefixOutcome::FallbackExclusive);
                }
                if healthy_warm_ssd_owner {
                    self.preserve_warm_ssd_on_abort = Some(seq);
                }
                return Err(Error::from_reason(
                    "Qwen4 scheduled cached-media turn requires LayerKVPool and cannot cold-prefill image placeholders on SsdKvPool",
                ));
            }
            if let Err(err) = self.decoder.check_cancelled() {
                if healthy_warm_ssd_owner {
                    self.preserve_warm_ssd_on_abort = Some(seq);
                }
                return Err(err);
            }
            self.close_prefix_turn(seq);
            let mut fell_back_to_paged_disk = false;
            if !warm {
                // 1. Content-addressed 1,024-token slab prefix cache lookup &
                //    zero-I/O refcounted restore.
                if reuse
                    && self.ssd_kv_prefix_publish_capable()
                    && media_spec.is_none()
                    && self.media_prefill.is_none()
                    && tokens.len() > super::ssd_kv::SSD_KV_SLAB_TOKENS
                    && !self.ssd_prefix_cells.is_empty()
                {
                    let matched_hit = if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
                        if self.ssd_prefix_cells.prune_dead(ssd_kv) > 0 {
                            self.prefix_states.bump_probe_generation();
                        }
                        let slab_hashes = super::ssd_kv::ssd_kv_slab_hashes_for_tokens(
                            salt,
                            &tokens[..tokens.len() - 1],
                        );
                        self.ssd_prefix_cells
                            .find_deepest_match_live(salt, &slab_hashes, ssd_kv)
                    } else {
                        None
                    };
                    if let Some((d, matched_chain, cell)) = matched_hit {
                        let cached_len = d * super::ssd_kv::SSD_KV_SLAB_TOKENS;
                        self.decoder.clear_ssd_kv_prefetch_for_seq(seq);
                        self.ensure_ssd_kv_seq_slot_for(seq)?;
                        let mut setup_err: Option<Error> = None;
                        if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                            if ssd_kv.has_seq(seq)
                                && let Err(err) = ssd_kv
                                    .eval_pending_gpu_writes()
                                    .and_then(|()| ssd_kv.release_seq(seq))
                            {
                                setup_err = Some(err);
                            }
                            if setup_err.is_none()
                                && let Err(err) = ssd_kv.begin_seq_with_prefix_chain(
                                    seq,
                                    salt,
                                    &tokens[..cached_len],
                                    &matched_chain,
                                )
                            {
                                setup_err = Some(err);
                            }
                        }
                        if let Some(err) = setup_err {
                            if self.ssd_kv_is_poisoned() {
                                let _ = self.recover_poisoned_ssd_kv_pool();
                            }
                            return Err(err);
                        }
                        self.prune_orphaned_ssd_kv_slabs();
                        // Set `active_ssd_seq` BEFORE resetting/restoring so
                        // `reset_sequence_fields_inner` clears only `seq`'s
                        // prefetch state and preserves live siblings' prefetch.
                        self.decoder.active_ssd_seq = Some(seq);
                        self.reset_decoder_preserving_peer_commit_quarantine(
                            Some(seq),
                            "qwen4::decoder::prime_prefix_restore_multi_ssd",
                        );
                        if let Err(err) = self
                            .decoder
                            .restore_cell_shared(&cell, &tokens[..cached_len])
                        {
                            if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                                let _ = ssd_kv.release_seq(seq);
                            }
                            self.prune_orphaned_ssd_kv_slabs();
                            self.decoder.active_ssd_seq = None;
                            return Err(err);
                        }
                        self.clear_saved_history();
                        self.reset_draft_lane_context(seq);
                        self.prefix_states.clear_seq_draft_window(seq);
                        if self.has_mtp {
                            self.mtp.forget(seq);
                        }
                        self.prefix_states.counters.restored += 1;
                        self.telemetry.sync(&self.prefix_states);
                        tracing::debug!(
                            target: "mlx_core::qwen4_exp::ssd_kv",
                            seq,
                            cached = cached_len,
                            prompt = tokens.len(),
                            "restored multi-seq SsdKvPool prefix from slab cache"
                        );
                        return Ok(PrimePrefixOutcome::Ready(Prefix {
                            cached: cached_len,
                            suffix: tokens.len() - cached_len,
                            match_source: "ram_state",
                        }));
                    }
                }

                // 2. Idle fallback to `LayerKVPool` durable `ssd_state`: if
                //    `SsdKvPool` missed, no sibling turn/seq is active, and
                //    the prompt fits comfortably inside `LayerKVPool` with an
                //    intact `prefix_disk` match, deactivate `SsdKvPool` and
                //    fall through to `LayerKVPool`'s `ssd_state` restore.
                let physical_limit = self.physical_context_limit();
                let headroom = ssd_kv_exclusive_headroom(physical_limit);
                let explicit_output = self.turn_explicit_max_new_tokens.unwrap_or(0);
                let fits_paged = tokens.len().saturating_add(headroom) <= physical_limit
                    && tokens.len().saturating_add(explicit_output) <= physical_limit;
                let idle_for_fallback = self.open_turns.iter().all(|&id| id == seq)
                    && self.rows.keys().all(|&id| id == seq)
                    && self
                        .decoder
                        .ssd_kv
                        .as_ref()
                        .is_some_and(|s| s.active_seq_ids().iter().all(|&id| id == seq));
                if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref()
                    && self.ssd_prefix_cells.prune_dead(ssd_kv) > 0
                {
                    self.prefix_states.bump_probe_generation();
                }
                if reuse
                    && allow_disk
                    && fits_paged
                    && idle_for_fallback
                    && media_spec.is_none()
                    && self.media_prefill.is_none()
                    && !tokens.contains(&(IMAGE_TOKEN_ID as u32))
                    && self.intact_disk_text_match_depth(seq, tokens, salt)
                        > self.ssd_prefix_cells.max_cached_row()
                {
                    match self.deactivate_ssd_kv_for_incoming_turn() {
                        Ok(()) if self.decoder.paged.is_some() => {
                            fell_back_to_paged_disk = true;
                        }
                        Ok(()) => {}
                        Err(err) if self.decoder.ssd_kv.is_some() => {
                            tracing::debug!(
                                target: "mlx_core::qwen4_exp::ssd_kv",
                                seq,
                                error = %err,
                                "SsdKvPool idle fallback to LayerKVPool prefix_disk declined pre-commit; proceeding cold on SsdKvPool"
                            );
                        }
                        Err(err) => return Err(err),
                    }
                }

                if !fell_back_to_paged_disk {
                    self.decoder.clear_ssd_kv_prefetch_for_seq(seq);
                    self.ensure_ssd_kv_seq_slot_for(seq)?;
                    let mut setup_err: Option<Error> = None;
                    if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                        if ssd_kv.has_seq(seq)
                            && let Err(err) = ssd_kv
                                .eval_pending_gpu_writes()
                                .and_then(|()| ssd_kv.release_seq(seq))
                        {
                            setup_err = Some(err);
                        }
                        if setup_err.is_none()
                            && let Err(err) = ssd_kv.begin_seq(seq, salt, &[])
                        {
                            setup_err = Some(err);
                        }
                    }
                    if let Some(err) = setup_err {
                        if self.ssd_kv_is_poisoned() {
                            let _ = self.recover_poisoned_ssd_kv_pool();
                        }
                        return Err(err);
                    }
                    self.prune_orphaned_ssd_kv_slabs();
                    self.decoder.active_ssd_seq = Some(seq);
                    self.reset_decoder_preserving_peer_commit_quarantine(
                        Some(seq),
                        "qwen4::decoder::prime_prefix_reset_multi_ssd",
                    );
                    self.clear_saved_history();
                    self.reset_draft_lane_context(seq);
                    self.prefix_states.clear_seq_draft_window(seq);
                }
            }
            if !fell_back_to_paged_disk {
                self.decoder.active_ssd_seq = Some(seq);
                let cached = if warm { self.decoder.history.len() } else { 0 };
                let match_source = if cached > 0 { "warm_live" } else { "none" };
                return Ok(PrimePrefixOutcome::Ready(Prefix {
                    cached,
                    suffix: tokens.len() - cached,
                    match_source,
                }));
            }
        }
        if self.ssd_kv_plan.is_some() {
            let explicit_output = self.turn_explicit_max_new_tokens.unwrap_or(0);
            let needs_ssd_kv = self.turn_uses_ssd_kv(tokens.len(), explicit_output, warm);
            if needs_ssd_kv {
                if !warm && media_spec.is_some() {
                    if allow_media_fallback {
                        return Ok(PrimePrefixOutcome::FallbackExclusive);
                    }
                    if healthy_warm_ssd_owner {
                        self.preserve_warm_ssd_on_abort = Some(seq);
                    }
                    return Err(Error::from_reason(
                        "Qwen4 scheduled cached-media turn lost its covering prefix and cannot cold-prefill image placeholders without image payloads; restart the turn with image inputs",
                    ));
                }
                let had_live_paged = self.decoder.paged.is_some();
                if let Err(err) = self.decoder.check_cancelled() {
                    if had_live_paged && self.decoder.paged.is_some() {
                        self.preserve_warm_paged_on_abort = true;
                    } else if healthy_warm_ssd_owner {
                        self.preserve_warm_ssd_on_abort = Some(seq);
                    }
                    return Err(err);
                }
                let expected_cached = if warm { self.decoder.history.len() } else { 0 };
                if self
                    .media_prefill
                    .as_ref()
                    .is_some_and(|media| expected_cached < media.last_image_end)
                    && let Err(err) = self.prepare_media_suffix_embeddings(
                        expected_cached,
                        &tokens[expected_cached..],
                        salt,
                    )
                {
                    if had_live_paged && self.decoder.paged.is_some() {
                        self.preserve_warm_paged_on_abort = true;
                    } else if healthy_warm_ssd_owner {
                        self.preserve_warm_ssd_on_abort = Some(seq);
                    }
                    return Err(err);
                }
                if let Err(err) = self.decoder.check_cancelled() {
                    if had_live_paged && self.decoder.paged.is_some() {
                        self.preserve_warm_paged_on_abort = true;
                    } else if healthy_warm_ssd_owner {
                        self.preserve_warm_ssd_on_abort = Some(seq);
                    }
                    return Err(err);
                }
                if let Err((err, pre_commit_intact)) = self.activate_ssd_kv_checked(seq, salt, warm)
                {
                    if pre_commit_intact {
                        if self.decoder.paged.is_some() {
                            self.preserve_warm_paged_on_abort = true;
                        } else if healthy_warm_ssd_owner {
                            self.preserve_warm_ssd_on_abort = Some(seq);
                        }
                    }
                    return Err(err);
                }
                self.close_prefix_turn(seq);
                if !warm {
                    self.reset_decoder_preserving_peer_commit_quarantine(
                        Some(seq),
                        "qwen4::decoder::prime_prefix_reset",
                    );
                    self.clear_saved_history();
                    self.reset_draft_lane_context(seq);
                    self.prefix_states.clear_seq_draft_window(seq);
                }
                let cached = if warm { self.decoder.history.len() } else { 0 };
                let match_source = if cached > 0 { "warm_live" } else { "none" };
                return Ok(PrimePrefixOutcome::Ready(Prefix {
                    cached,
                    suffix: tokens.len() - cached,
                    match_source,
                }));
            } else if self.decoder.ssd_kv.is_some() {
                if let Err(err) = self.decoder.check_cancelled() {
                    if healthy_warm_ssd_owner {
                        self.preserve_warm_ssd_on_abort = Some(seq);
                    }
                    return Err(err);
                }
                if media_spec.is_some() {
                    if allow_media_fallback {
                        return Ok(PrimePrefixOutcome::FallbackExclusive);
                    }
                    if healthy_warm_ssd_owner {
                        self.preserve_warm_ssd_on_abort = Some(seq);
                    }
                    return Err(Error::from_reason(
                        "Qwen4 scheduled cached-media turn lost its covering prefix and cannot cold-prefill image placeholders without image payloads; restart the turn with image inputs",
                    ));
                }
                if self
                    .media_prefill
                    .as_ref()
                    .is_some_and(|media| 0 < media.last_image_end)
                    && let Err(err) = self.prepare_media_suffix_embeddings(0, tokens, salt)
                {
                    if healthy_warm_ssd_owner {
                        self.preserve_warm_ssd_on_abort = Some(seq);
                    }
                    return Err(err);
                }
                if let Err(err) = self.decoder.check_cancelled() {
                    if healthy_warm_ssd_owner {
                        self.preserve_warm_ssd_on_abort = Some(seq);
                    }
                    return Err(err);
                }
                if let Err(err) = self.deactivate_ssd_kv_for_incoming_turn() {
                    if healthy_warm_ssd_owner && self.decoder.ssd_kv.is_some() {
                        self.preserve_warm_ssd_on_abort = Some(seq);
                    }
                    return Err(err);
                }
                if !reuse {
                    self.ssd_kv_no_publish_seqs.insert(seq);
                }
                warm = false;
                self.reset_decoder_preserving_peer_commit_quarantine(
                    Some(seq),
                    "qwen4::decoder::prime_prefix_reset",
                );
                self.clear_saved_history();
                self.reset_draft_lane_context(seq);
                self.prefix_states.clear_seq_draft_window(seq);
            }
        }
        if self.decoder.paged.is_none() {
            if !warm && media_spec.is_some() {
                if allow_media_fallback {
                    return Ok(PrimePrefixOutcome::FallbackExclusive);
                }
                if healthy_warm_ssd_owner {
                    self.preserve_warm_ssd_on_abort = Some(seq);
                }
                return Err(Error::from_reason(
                    "Qwen4 scheduled cached-media turn requires a paged cache and cannot cold-prefill image placeholders without image payloads",
                ));
            }
            if let Err(err) = self.decoder.check_cancelled() {
                if healthy_warm_ssd_owner {
                    self.preserve_warm_ssd_on_abort = Some(seq);
                }
                return Err(err);
            }
            let expected_cached = if warm { self.decoder.history.len() } else { 0 };
            if self
                .media_prefill
                .as_ref()
                .is_some_and(|media| expected_cached < media.last_image_end)
                && let Err(err) = self.prepare_media_suffix_embeddings(
                    expected_cached,
                    &tokens[expected_cached..],
                    salt,
                )
            {
                if healthy_warm_ssd_owner {
                    self.preserve_warm_ssd_on_abort = Some(seq);
                }
                return Err(err);
            }
            if let Err(err) = self.decoder.check_cancelled() {
                if healthy_warm_ssd_owner {
                    self.preserve_warm_ssd_on_abort = Some(seq);
                }
                return Err(err);
            }
            self.evict_excess_idle_rows(seq)?;
            self.close_prefix_turn(seq);
            if !warm {
                self.reset_decoder_preserving_peer_commit_quarantine(
                    Some(seq),
                    "qwen4::decoder::prime_prefix_reset",
                );
                self.clear_saved_history();
                self.reset_draft_lane_context(seq);
                self.prefix_states.clear_seq_draft_window(seq);
            }
            let cached = if warm { self.decoder.history.len() } else { 0 };
            let match_source = if cached > 0 { "warm_live" } else { "none" };
            return Ok(PrimePrefixOutcome::Ready(Prefix {
                cached,
                suffix: tokens.len() - cached,
                match_source,
            }));
        }
        // Unidentified image placeholder tokens (without `media_prefill` or
        // scheduled `media_spec` digests) neither resume nor publish. Image
        // turns key every block via `image_block_keys`.
        let scheduled_media = !warm && self.media_prefill.is_none() && media_spec.is_some();
        let is_media = !warm && (self.media_prefill.is_some() || media_spec.is_some());
        let text = !warm && !is_media && !tokens.contains(&(IMAGE_TOKEN_ID as u32));
        let tracked = text || is_media;
        let publish = tracked && reuse;
        let grid = self.decoder.prefill_slice_size();
        // Every tracked prompt, reused or not, cuts its passes where a cold
        // prefill of it does. Image turns use only prompt-prefix-invariant
        // boundaries (assistant openings plus each image run's block-aligned
        // end strictly below `tokens.len()`), never a length-dependent tail.
        // Single-pass text cuts omit `<|im_start|>assistant` from `ends` and
        // rely on in-kernel interior `replay` checkpoint capture (Metal
        // `gdn_prefill_fused_ckpt` + `ple_gate_conv_metal_ckpt`, or CUDA
        // Design B `cuda_gdn_batch` + `ple_gate_conv_cuda_ckpt`).
        let text_single_pass_eligible = text && self.single_pass_prefix_enabled();
        let mut precomputed_chain: Option<Vec<u64>> = None;
        let (cuts, anchors, ssd_tip_anchor, mut ends, keys) = if text {
            let cuts = prefix_state::boundaries(tokens, &self.prefix_states.open);
            let mut anchors = self.prefix_states.anchors_for_seq(Some(seq), tokens);
            let pass_invariant = self.pass_invariant_text_keys_enabled();
            let mut ssd_tip_anchor = None;
            if publish
                && pass_invariant
                && self.supports_scheduled_ssd_kv()
                && tokens.len() > super::ssd_kv::SSD_KV_SLAB_TOKENS
            {
                let slab = super::ssd_kv::SSD_KV_SLAB_TOKENS;
                let replay_cap = cuts
                    .last()
                    .copied()
                    .unwrap_or_else(|| tokens.len().saturating_sub(1));
                let shared_anchor = anchors
                    .iter()
                    .filter_map(|&a| {
                        let floored = (a / slab) * slab;
                        (floored >= slab && floored <= replay_cap).then_some(floored)
                    })
                    .max()
                    .or_else(|| (tokens.len() > 10_240 && replay_cap >= 10_240).then_some(10_240));
                if let Some(shared) = shared_anchor
                    && !anchors.contains(&shared)
                {
                    anchors.push(shared);
                    anchors.sort_unstable();
                    anchors.dedup();
                }
                if tokens.len() >= 16_384 {
                    let aligned_1024 = (replay_cap / slab) * slab;
                    if aligned_1024 >= slab && !anchors.contains(&aligned_1024) {
                        ssd_tip_anchor = Some(aligned_1024);
                    }
                }
            }
            let ends = if text_single_pass_eligible {
                // Recomputed below once prefix lookup, pool allocation, and
                // checkpoint headroom resolve; pass-invariant text keys do not
                // depend on `ends`.
                Vec::new()
            } else {
                let mut pass_anchors = anchors.clone();
                if let Some(tip) = ssd_tip_anchor {
                    pass_anchors.push(tip);
                }
                let pass_cuts = prefix_state::merge_cuts(&cuts, &pass_anchors);
                prefix_state::pass_ends(tokens.len(), &pass_cuts, |row| {
                    self.decoder.prefill_rows_at(row)
                })
            };
            let keys = if !publish {
                Vec::new()
            } else if pass_invariant {
                prefix_state::bf16_text_keys(tokens)
            } else {
                prefix_state::pass_keys(tokens, &ends, grid)
            };
            if publish {
                precomputed_chain = self.prefix_states.take_probed_text_chain(
                    tokens,
                    salt,
                    grid,
                    pass_invariant,
                    &keys,
                );
            }
            (cuts, anchors, ssd_tip_anchor, ends, keys)
        } else if is_media {
            let matched_plan = if publish && self.media_prefill.is_none() {
                let pass_invariant = self.pass_invariant_text_keys_enabled();
                let vision_fingerprint = self.vision.fingerprint();
                let media_tiled_qsa = self.decoder.metal_media_tiled_qsa_eligible();
                let plan_matches = media_spec
                    .as_ref()
                    .and_then(|spec| spec.prepared_plan.as_deref())
                    .is_some_and(|plan| {
                        plan.matches(
                            tokens,
                            salt,
                            grid,
                            pass_invariant,
                            vision_fingerprint,
                            media_tiled_qsa,
                        )
                    });
                if plan_matches {
                    if let Some(spec) = self.media_specs.get_mut(&seq) {
                        spec.prepared_plan = None;
                    }
                    media_spec
                        .as_mut()
                        .and_then(|spec| spec.prepared_plan.take())
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(plan_arc) = matched_plan {
                match Arc::try_unwrap(plan_arc) {
                    Ok(plan) => {
                        precomputed_chain = Some(plan.chain);
                        (plan.cuts, Vec::new(), None, plan.ends, plan.keys)
                    }
                    Err(plan_arc) => {
                        precomputed_chain = Some(plan_arc.chain.clone());
                        (
                            plan_arc.cuts.clone(),
                            Vec::new(),
                            None,
                            plan_arc.ends.clone(),
                            plan_arc.keys.clone(),
                        )
                    }
                }
            } else {
                let (runs, positions) = if let Some(media) = &self.media_prefill {
                    (
                        media.image_runs.as_slice(),
                        media.image_token_positions.as_slice(),
                    )
                } else if let Some(spec) = &media_spec {
                    (
                        spec.image_runs.as_slice(),
                        spec.image_token_positions.as_slice(),
                    )
                } else {
                    (&[][..], &[][..])
                };
                let (cuts, ends, keys) =
                    self.media_pass_plan_and_keys(tokens, runs, positions, publish);
                (cuts, Vec::new(), None, ends, keys)
            }
        } else {
            (Vec::new(), Vec::new(), None, Vec::new(), Vec::new())
        };
        let chain = if publish {
            Some(precomputed_chain.unwrap_or_else(|| {
                self.prefix_states
                    .store
                    .compute_chain(crate::disk_tier::store::Lineage {
                        tokens,
                        extra_keys: &keys,
                        salt,
                    })
            }))
        } else {
            None
        };
        let mut hit = if let Some(chain_ref) = chain.as_deref() {
            let adapter =
                self.decoder.paged.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 prefix preparation has no paged cache")
                })?;
            // Note: `qwen4_exp` intentionally does NOT call `adapter.set_state_marks(...)`.
            // Unlike `qwen3_5`/`inkling2`, `qwen4_exp` has no governor loop to unmark RAM
            // states when `BlockAllocator::reserve` needs cache-only pages, so pinning state
            // marks would cause KV-pool exhaustion under pressure. Instead, `prune` drops RAM
            // copies whose KV chain was LRU-evicted while keeping durable SSD entries
            // restorable through `prefix_disk` + `ColdGroup::Kv`.
            self.prefix_states.prune(adapter, grid);
            if scheduled_media && let Some(spec) = &media_spec {
                self.prefix_states.lookup_media_ram_with_chain(
                    tokens,
                    &keys,
                    chain_ref,
                    salt,
                    spec.last_image_end,
                    &spec.digests,
                )
            } else {
                self.prefix_states
                    .lookup_ram_with_chain(tokens, &keys, chain_ref, salt)
            }
        } else {
            None
        };
        self.decoder.check_cancelled()?;
        // Stage any SSD state read BEFORE evicting parked peers or deciding
        // whether lazy ViT can be skipped: if `disk.read_state` returns `Busy`
        // or `Failed`, we immediately run fallback `prepare_media_suffix_embeddings`
        // (or return `FallbackExclusive` for scheduled cached-media turns) BEFORE
        // `evict_excess_idle_rows`, so a failing SSD restore never evicts an
        // unrelated live peer session.
        let skip_disk = self
            .disk
            .as_ref()
            .is_some_and(super::prefix_disk::Disk::skips);
        let staged_disk = if let Some(chain_ref) = chain.as_deref()
            && allow_disk
            && !skip_disk
            && self.disk.is_some()
        {
            let (min_depth, required_digests) = if scheduled_media && let Some(spec) = &media_spec {
                (spec.last_image_end, Some(spec.digests.as_slice()))
            } else {
                (0, None)
            };
            self.stage_resume_from_disk(
                seq,
                tokens,
                &keys,
                chain_ref,
                salt,
                hit,
                is_media,
                min_depth,
                required_digests,
            )
        } else {
            None
        };
        // If neither full RAM nor staged SSD covered `last_image_end` for a
        // scheduled cached-media turn, check for a partial-image RAM cell whose
        // remaining image tail is already cached in `vision.cache`.
        if let Some(chain_ref) = chain.as_deref()
            && scheduled_media
            && hit.is_none()
            && staged_disk.is_none()
            && let Some(spec) = &media_spec
        {
            hit = self.prefix_states.lookup_partial_media_ram_with_chain(
                tokens,
                &keys,
                chain_ref,
                salt,
                spec,
                |depth| self.vision_cache_covers_from(spec, depth, salt),
            );
        }
        let expected_cached = if warm {
            self.decoder.history.len()
        } else {
            staged_disk
                .as_ref()
                .map(|staged| staged.depth)
                .or_else(|| hit.map(|h| h.depth))
                .unwrap_or(0)
        };
        // Pre-commit covering check for scheduled cached-media turns: if the
        // covering media prefix vanished (e.g., evicted while parked in `held`
        // / `prepared_waiting`, SSD read missed/blocked, or `vision.cache` no
        // longer covers a partial-image tail), bail cleanly BEFORE any
        // eviction, decoder reset, or one-shot skip-flag consumption.
        if scheduled_media
            && let Some(spec) = &media_spec
            && (expected_cached == 0
                || (expected_cached < spec.last_image_end
                    && !self.vision_cache_covers_from(spec, expected_cached, salt)))
        {
            if allow_media_fallback {
                return Ok(PrimePrefixOutcome::FallbackExclusive);
            }
            return Err(Error::from_reason(
                "Qwen4 scheduled cached-media turn lost its covering prefix and cannot cold-prefill image placeholders without image payloads; restart the turn with image inputs",
            ));
        }
        // Plan pure-integer M-RoPE positions + shallow `Arc`-clones of cached
        // vision features BEFORE any peer eviction, decoder reset, or one-shot
        // skip consumption (zero eager embedding allocation).
        let scheduled_media_tail = if scheduled_media
            && let Some(spec) = &media_spec
            && expected_cached > 0
            && expected_cached < spec.last_image_end
        {
            Some(self.plan_cached_media_rope(tokens, spec, expected_cached, salt)?)
        } else {
            None
        };
        if self
            .media_prefill
            .as_ref()
            .is_some_and(|media| expected_cached < media.last_image_end)
        {
            self.prepare_media_suffix_embeddings(
                expected_cached,
                &tokens[expected_cached..],
                salt,
            )?;
        }
        self.decoder.check_cancelled()?;
        // Commit point: validation, context-window check, SSD state read, and
        // any fallback ViT materialization have all succeeded.
        self.pending_turn_salt.set(Some(salt));
        self.evict_excess_idle_rows(seq)?;
        self.activate_paged_seq(seq)?;
        self.prefill_runs.remove(&seq);
        self.decoder.clear_scheduled_chunk_ple_for(seq);
        self.close_prefix_turn(seq);
        let rescued_same_seq_archive = if !warm {
            self.rescue_same_seq_archive_for_reset(seq)
        } else {
            None
        };
        if !warm {
            self.reset_decoder_preserving_peer_commit_quarantine(
                Some(seq),
                "qwen4::decoder::prime_prefix_reset",
            );
            self.clear_saved_history();
            self.reset_draft_lane_context(seq);
            self.prefix_states.clear_seq_draft_window(seq);
        }
        if tracked && !reuse {
            self.prefix_states.counters.skipped_reuse_off += 1;
        }
        // After a command reset the purged prefix is prefilled again, as the
        // adapter skips its own cold restore once. Consume the one-shot skip
        // flag only at commit so aborted/cancelled turns do not lose it.
        if let Some(disk) = self.disk.as_mut() {
            let _ = disk.take_skip();
        }
        let mut from_disk = None;
        let hit = if let Some(staged) = staged_disk {
            match self.commit_staged_disk_resume(
                seq,
                tokens,
                &keys,
                chain.as_deref().unwrap_or(&[]),
                salt,
                staged,
            ) {
                Some((deeper, id)) => {
                    from_disk = Some(id);
                    Some(deeper)
                }
                None => hit,
            }
        } else {
            hit
        };
        if scheduled_media
            && let Some(spec) = &media_spec
            && hit.is_none_or(|h| {
                h.depth == 0 || (h.depth < spec.last_image_end && scheduled_media_tail.is_none())
            })
        {
            if let Some(adapter) = self.decoder.paged.as_mut() {
                let _ = adapter.reset_for_new_request(seq);
            }
            if allow_media_fallback {
                return Ok(PrimePrefixOutcome::FallbackExclusive);
            }
            return Err(Error::from_reason(
                "Qwen4 scheduled cached-media turn failed to commit covering prefix and cannot cold-prefill image placeholders without image payloads; restart the turn with image inputs",
            ));
        }
        // For a live continuation inside an exclusive barrier (`warm == true`),
        // ensure enough KV blocks are free/evictable (accounting for
        // `held_blocks`) BEFORE `prepare_turn` runs `continue_turn`: if
        // `continue_turn` fails on KV exhaustion, the adapter drops `seq`'s
        // live block table before returning `Err`.
        if warm
            && self.in_chat_barrier
            && let Err((err, pre_commit_paged_intact)) =
                self.ensure_barrier_kv_headroom_checked(seq, tokens.len())
        {
            if pre_commit_paged_intact && self.decoder.paged.is_some() {
                self.preserve_warm_paged_on_abort = true;
            }
            return Err(err);
        }
        if warm && self.decoder.ssd_kv.is_some() {
            let cached = self.decoder.history.len();
            let match_source = if cached > 0 { "warm_live" } else { "none" };
            return Ok(PrimePrefixOutcome::Ready(Prefix {
                cached,
                suffix: tokens.len() - cached,
                match_source,
            }));
        }
        // Without a stored state the lookup stays off: GDN, indexer and PLE
        // state cannot be rebuilt from attention pages. Inside an exclusive
        // chat barrier, reclaim LRU idle parked rows ONLY on genuine KV
        // capacity refusal (preserving their published prefix states + cached
        // KV prefix blocks + history-only owner records) so dead subagent rows
        // cannot trigger `context_length_exceeded`.
        let mut prev_shortfall = None;
        let mut retried_ready = false;
        let plan = loop {
            self.activate_paged_seq(seq)?;
            let attempt = {
                let adapter = self.decoder.paged.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 prefix preparation has no paged cache")
                })?;
                adapter.prepare_turn_per_block_with_max_cache_hit_tokens_and_chain(
                    seq,
                    tokens,
                    tokens.len() as u32,
                    warm,
                    &keys,
                    salt,
                    hit.is_none(),
                    hit.map_or(tokens.len().saturating_sub(1), |hit| hit.depth) as u32,
                    chain.as_deref(),
                )
            };
            match attempt {
                Ok(plan) => break plan,
                Err(err) => {
                    if self.handle_barrier_kv_refusal(
                        seq,
                        tokens.len(),
                        &err,
                        &mut prev_shortfall,
                        &mut retried_ready,
                    ) {
                        continue;
                    }
                    return Err(Error::from_reason(err));
                }
            }
        };
        let expected = hit.map_or(self.decoder.history.len(), |hit| hit.depth);
        let mut resumed = None;
        let mut cached = 0;
        let mut match_source = "none";
        if plan.cached_prefix_len as usize != expected {
            if self.media_prefill.is_none()
                && (scheduled_media || tokens.contains(&(IMAGE_TOKEN_ID as u32)))
            {
                if let (Some(id), Some(disk)) = (from_disk, self.disk.as_mut()) {
                    disk.discard(&mut self.prefix_states.store, id);
                    self.prefix_states.remove_entry_draft_window(id);
                }
                if !warm {
                    if let Some(adapter) = self.decoder.paged.as_mut() {
                        let _ = adapter.reset_for_new_request(seq);
                    }
                    self.reset_decoder_preserving_peer_commit_quarantine(
                        Some(seq),
                        "qwen4::decoder::prime_prefix_reset",
                    );
                    self.reset_draft_lane_context(seq);
                    self.prefix_states.clear_seq_draft_window(seq);
                }
                if allow_media_fallback {
                    return Ok(PrimePrefixOutcome::FallbackExclusive);
                }
                return Err(Error::from_reason(
                    "Qwen4 image continuation lost its live KV prefix and cannot cold-prefill image placeholders without image payloads; restart the turn with image inputs",
                ));
            }
            if let (Some(id), Some(disk)) = (from_disk, self.disk.as_mut()) {
                disk.discard(&mut self.prefix_states.store, id);
                self.prefix_states.remove_entry_draft_window(id);
            }
            let mut prev_shortfall = None;
            let mut retried_ready = false;
            loop {
                self.activate_paged_seq(seq)?;
                let attempt = {
                    let adapter = self.decoder.paged.as_mut().ok_or_else(|| {
                        Error::from_reason("Qwen4 prefix preparation has no paged cache")
                    })?;
                    adapter
                        .reset_for_new_request(seq)
                        .and_then(|()| adapter.allocate_suffix_blocks(tokens.len() as u32))
                };
                match attempt {
                    Ok(_) => break,
                    Err(err) => {
                        if self.handle_barrier_kv_refusal(
                            seq,
                            tokens.len(),
                            &err,
                            &mut prev_shortfall,
                            &mut retried_ready,
                        ) {
                            continue;
                        }
                        return Err(Error::from_reason(err));
                    }
                }
            }
            self.reset_decoder_preserving_peer_commit_quarantine(
                Some(seq),
                "qwen4::decoder::prime_prefix_reset",
            );
            self.clear_saved_history();
            self.reset_draft_lane_context(seq);
            self.prefix_states.clear_seq_draft_window(seq);
        } else if let Some(hit) = hit {
            let entry = self
                .prefix_states
                .store
                .get(hit.id)
                .ok_or_else(|| Error::from_reason("Qwen4 stored state vanished at restore"))?;
            let cell = entry
                .ram()
                .ok_or_else(|| Error::from_reason("Qwen4 stored state has no RAM copy"))?;
            let restored_cell_is_media = cell.is_media();
            if scheduled_media && let Some(spec) = &media_spec {
                let valid_cell = if hit.depth >= spec.last_image_end {
                    cell.is_media() && cell.media_digests == spec.digests
                } else {
                    hit.depth > 0
                        && cell.is_media()
                        && cell.media_digests == spec.digests_at(hit.depth)
                        && scheduled_media_tail.is_some()
                };
                if !valid_cell {
                    if let (Some(id), Some(disk)) = (from_disk, self.disk.as_mut()) {
                        disk.discard(&mut self.prefix_states.store, id);
                        self.prefix_states.remove_entry_draft_window(id);
                    }
                    if let Some(adapter) = self.decoder.paged.as_mut() {
                        let _ = adapter.reset_for_new_request(seq);
                    }
                    self.reset_decoder_preserving_peer_commit_quarantine(
                        Some(seq),
                        "qwen4::decoder::prime_prefix_reset",
                    );
                    self.reset_draft_lane_context(seq);
                    self.prefix_states.clear_seq_draft_window(seq);
                    if allow_media_fallback {
                        return Ok(PrimePrefixOutcome::FallbackExclusive);
                    }
                    return Err(Error::from_reason(
                        "Qwen4 restored prefix cell did not match scheduled media digests",
                    ));
                }
            }
            cached = hit.depth;
            if cached > 0 {
                match_source = if from_disk.is_some() {
                    "ssd_state"
                } else if plan.cold_restored_blocks > 0 {
                    "cold_cache"
                } else {
                    "ram_state"
                };
            }
            self.decoder
                .restore_cell_shared(cell, &tokens[..hit.depth])?;
            if let Some((positions, delta, cached_features)) = scheduled_media_tail {
                self.decoder.positions = positions;
                self.decoder.rope_delta = delta;
                if let Some(spec) = self.media_specs.get_mut(&seq) {
                    self.decoder.media_digests = spec.digests.clone();
                    self.decoder.media_prompt_len = spec.last_image_end;
                    spec.cached_features = cached_features;
                }
            }
            // The state's draft history replaces whatever an earlier turn of
            // this sequence left: the restored turn drafts as a cold one.
            match (&cell.draft, self.has_mtp) {
                (Some(draft), true) => {
                    self.mtp.restore(seq, draft, &tokens[..hit.depth], grid)?;
                    if self.decoder.weights.inline_mtp_block.is_some() {
                        self.mtp.seed_copy_history(seq, &tokens[..hit.depth]);
                    }
                }
                _ => self.mtp.forget(seq),
            }
            let mark = entry.mark();
            self.prefix_states.store.touch(hit.id);
            self.prefix_states
                .touch_entry(hit.id, std::time::Instant::now());
            self.prefix_states.counters.restored += 1;
            if !restored_cell_is_media && cached > 0 {
                self.restore_draft_window_for_hit(seq, hit.id, cached, &tokens[..cached]);
                let draft_archive_eligible = self.draft.as_ref().is_some_and(|slot| {
                    slot.draft_archive_enabled
                        && if self.exclusive_turn {
                            self.exclusive_draft_armed && self.exclusive_draft_eligible()
                        } else {
                            self.decoder.weights.plan.direct
                        }
                });
                if draft_archive_eligible {
                    self.finalize_adopted_draft_archive(
                        seq,
                        &tokens[..cached],
                        salt,
                        rescued_same_seq_archive,
                    );
                }
            }
            resumed = Some(mark);
            tracing::debug!(
                target: "mlx_core::qwen4_exp::prefix",
                seq,
                cached = hit.depth,
                prompt = tokens.len(),
                "resumed from a stored state"
            );
        } else {
            if !warm && self.media_prefill.is_none() && tokens.contains(&(IMAGE_TOKEN_ID as u32)) {
                if let Some(adapter) = self.decoder.paged.as_mut() {
                    let _ = adapter.reset_for_new_request(seq);
                }
                self.reset_decoder_preserving_peer_commit_quarantine(
                    Some(seq),
                    "qwen4::decoder::prime_prefix_reset",
                );
                self.reset_draft_lane_context(seq);
                self.prefix_states.clear_seq_draft_window(seq);
                if allow_media_fallback {
                    return Ok(PrimePrefixOutcome::FallbackExclusive);
                }
                return Err(Error::from_reason(
                    "Qwen4 refused to cold-prefill image placeholders without image payloads",
                ));
            }
            cached = expected;
            if cached > 0 && plan.continued_live_prefix {
                match_source = "warm_live";
            }
        }
        if text && resumed.is_none() && self.has_mtp {
            // On a load with the MTP head every published state carries the
            // draft history, so a cold prefill records it from row 0.
            if publish {
                self.mtp.start(seq);
            } else if self.mtp.owner_frontier(seq).is_some_and(|row| row != 0) {
                self.mtp.forget(seq);
            }
        }
        let media_last_image_end = self
            .media_prefill
            .as_ref()
            .map(|media| media.last_image_end)
            .or_else(|| media_spec.as_ref().map(|spec| spec.last_image_end));
        let media_single_pass_eligible = is_media
            && self.single_pass_prefix_enabled()
            && media_last_image_end.is_some_and(|end| end > 0 && cached >= end)
            && self.decoder.positions.is_empty();
        let single_pass_ckpt = (text_single_pass_eligible || media_single_pass_eligible)
            && self.has_prefill_ckpt_headroom_for(seq);
        if single_pass_ckpt {
            // Keep only structural anchors (not `<|im_start|>assistant` cuts)
            // in pass boundaries and walk from `cached`, so incremental turns
            // run in a single pass while `BP1`/`BP2`/rolling-4096 stay on pass
            // ends and at most one interior `replay` point lies inside a pass.
            ends = if is_media {
                prefix_state::pass_ends_from(cached, tokens.len(), &[], |row| {
                    self.decoder
                        .prefill_rows_at_mode(row, self.decoder.metal_media_tiled_qsa_eligible())
                })
            } else {
                let mut pass_anchors = anchors.clone();
                if let Some(tip) = ssd_tip_anchor {
                    pass_anchors.push(tip);
                    pass_anchors.sort_unstable();
                    pass_anchors.dedup();
                }
                prefix_state::pass_ends_from(cached, tokens.len(), &pass_anchors, |row| {
                    self.decoder.prefill_rows_at(row)
                })
            };
        } else if text_single_pass_eligible {
            // Tight-fit host fallback: split at assistant openings and anchors
            // so checkpoints publish at pass boundaries with zero extra
            // `prefill_ckpt` frontier retained.
            let mut pass_anchors = anchors.clone();
            if let Some(tip) = ssd_tip_anchor {
                pass_anchors.push(tip);
            }
            let pass_cuts = prefix_state::merge_cuts(&cuts, &pass_anchors);
            ends = prefix_state::pass_ends(tokens.len(), &pass_cuts, |row| {
                self.decoder.prefill_rows_at(row)
            });
        }
        if tracked {
            self.open_prefix_turn(
                seq,
                tokens,
                prefix_state::PassPlan {
                    cuts,
                    anchors,
                    ssd_tip_anchor,
                    ends,
                    keys,
                    single_pass_ckpt,
                },
                chain,
                salt,
                cached,
                resumed,
                publish,
                is_media,
            );
        }
        // Design B rolling decode checkpoint tracking for lossless BF16 paged
        // CUDA text turns (including `warm == true` live continuations where
        // `open_prefix_turn` did not run).
        let turn_is_media = is_media
            || tokens.contains(&(IMAGE_TOKEN_ID as u32))
            || !self.decoder.media_digests.is_empty();
        self.discard_bf16_decode_checkpoint(seq);
        if self.decode_checkpoint_enabled() && !turn_is_media {
            self.prefix_states.decode_tracks.insert(
                seq,
                prefix_state::DecodeTrack {
                    salt,
                    reuse,
                    is_media: false,
                    checkpoint: None,
                },
            );
        }
        // When resuming a preempted turn, `seq` is already in `open_turns` and
        // `preempt_scheduled_cache` removed it from `open_draft_turns`; restore
        // its draft-admission reservation now before replay starts.
        if let Some(seq) = self.active_seq
            && self.open_turns.contains(&seq)
        {
            self.draft_peer_opened(seq);
        }
        Ok(PrimePrefixOutcome::Ready(Prefix {
            cached,
            suffix: tokens.len() - cached,
            match_source,
        }))
    }

    /// Whether an exclusive paged turn (including image turns) can run
    /// DFlash2 speculative decoding: attached draft + paged/SSD KV cache +
    /// direct expert banks filled.
    pub(super) fn exclusive_draft_eligible(&self) -> bool {
        self.draft.is_some()
            && self.decoder.has_kv_pool()
            && self.decoder.weights.plan.direct
            && !self.decoder.weights.direct_fill_pending()
    }

    pub(super) fn arm_exclusive_draft_turn(&mut self) -> Result<()> {
        let Some(model) = self.draft.as_ref().map(|slot| slot.model.clone()) else {
            return Ok(());
        };
        self.decoder.draft_taps_on(&model)?;
        self.exclusive_draft_armed = true;
        Ok(())
    }

    pub(super) fn disarm_exclusive_draft_turn(&mut self) {
        if self.exclusive_draft_armed {
            self.exclusive_draft_armed = false;
            let seq = self.active_seq.unwrap_or(0);
            self.end_draft_turn(seq);
        }
    }

    /// Physical in-RAM `LayerKVPool` capacity (tokens), ignoring SSD KV
    /// virtual window extension.
    pub(super) fn physical_context_limit(&self) -> usize {
        let mut limit = self
            .memory_plan
            .pool
            .as_ref()
            .map(|p| p.lane.window.maximum() as usize)
            .or_else(|| self.ssd_kv_plan.map(|s| s.physical_window_tokens as usize))
            .unwrap_or(self.decoder.context_window);
        if let Some(ssd_plan) = self.ssd_kv_plan {
            limit = limit.min(ssd_plan.physical_window_tokens as usize);
        }
        if let Some(cap) = self.max_context {
            limit = limit.min(cap as usize);
        }
        if let Some(adapter) = self.decoder.paged.as_ref() {
            limit = limit.min(adapter.max_capacity_tokens() as usize);
        }
        limit
    }

    /// Effective per-turn context limit across the decoder window, explicit
    /// `--max-context`, SSD KV virtual window (when planned), planned pool
    /// window, and physical paged-pool capacity.
    pub(super) fn effective_context_limit(&self) -> usize {
        if let Some(ssd_plan) = self.ssd_kv_plan {
            let mut limit = self
                .decoder
                .context_window
                .min(ssd_plan.virtual_window_tokens as usize);
            if let Some(cap) = self.max_context {
                limit = limit.min(cap as usize);
            }
            return limit;
        }
        let mut limit = self.decoder.context_window;
        if let Some(cap) = self.max_context {
            limit = limit.min(cap as usize);
        }
        if let Some(pool) = self.memory_plan.pool.as_ref() {
            limit = limit.min(pool.lane.window.maximum() as usize);
        }
        if let Some(adapter) = self.decoder.paged.as_ref() {
            limit = limit.min(adapter.max_capacity_tokens() as usize);
        }
        limit
    }

    fn evict_parked_peers_for_ssd_kv(&mut self, keep_seq: SeqId) {
        let peers: Vec<SeqId> = self
            .rows
            .keys()
            .copied()
            .filter(|&id| id != keep_seq)
            .collect();
        self.rows.retain(|&id, _| id == keep_seq);
        self.row_last_used.retain(|&id, _| id == keep_seq);
        self.media_specs.clear();
        self.prefill_runs.clear();
        self.decoder.clear_scheduled_chunk_ple();
        for peer in peers {
            self.invalidate_parked_saved_history(peer);
            self.mtp.release(peer);
            self.reset_draft_lane(peer);
            if self.in_chat_barrier {
                self.evicted_barrier_seqs.push(peer);
            }
        }
    }

    /// Recreate the paged `LayerKVPool` from `self.memory_plan.pool`.
    /// Caller MUST hold `crate::cache_limit::pool_growth_lock()`.
    fn restore_paged_pool_locked(&mut self) -> Result<()> {
        restore_paged_pool_locked_parts(
            &mut self.decoder,
            &self.memory_plan,
            &self._pool_guard,
            &self.disk,
            &mut self.paged_restore_pending,
        )
    }

    fn restore_paged_pool(&mut self) -> Result<()> {
        restore_paged_pool_parts(
            &mut self.decoder,
            &self.memory_plan,
            &self._pool_guard,
            &self.disk,
            &mut self.paged_restore_pending,
        )
    }

    /// If a prior `LayerKVPool` <-> `SsdKvPool` transition left both pools
    /// unallocated (`paged_restore_pending == true`), retry restoring the paged
    /// pool before allowing a turn or cache operation to proceed. Prevents
    /// silent fallback to the unbounded flat KV path.
    pub(super) fn ensure_kv_pool_restored(&mut self) -> Result<()> {
        if !self.paged_restore_pending {
            return Ok(());
        }
        if self.decoder.paged.is_some() || self.decoder.ssd_kv.is_some() {
            self.paged_restore_pending = false;
            return Ok(());
        }
        self.restore_paged_pool().map_err(|err| {
            Error::from_reason(format!(
                "Qwen4 KV pool unavailable: failed to restore paged pool after SSD KV teardown: {}",
                err.reason
            ))
        })
    }

    /// Activate `SsdKvPool` for `(seq, salt)` with zero double-allocation:
    /// when switching from `LayerKVPool`, preflights the swap file, I/O workers,
    /// any live-prefix staging (O(1) host RAM, zero GPU alloc), and net live
    /// memory headroom BEFORE releasing live requests, evicting parked peers,
    /// or dropping `LayerKVPool`, and hydrates migrated index pages + any
    /// partial frontier block OUTSIDE `pool_growth_lock()`.
    pub fn activate_ssd_kv(
        &mut self,
        seq: SeqId,
        salt: u64,
        preserve_live_prefix: bool,
    ) -> Result<()> {
        self.activate_ssd_kv_checked(seq, salt, preserve_live_prefix)
            .map_err(|(err, _)| err)
    }

    /// Inner implementation of [`Self::activate_ssd_kv`] returning
    /// `Err((err, pre_commit_intact))` where `pre_commit_intact` is `true` iff
    /// the live `LayerKVPool` or `SsdKvPool` present on entry was NOT mutated
    /// before failing (no flush errors, no released live requests, no
    /// `prefix_states` reset, no parked-peer eviction, and no pool drop/reset).
    fn activate_ssd_kv_checked(
        &mut self,
        seq: SeqId,
        salt: u64,
        preserve_live_prefix: bool,
    ) -> std::result::Result<(), (Error, bool)> {
        let had_live_paged = self.decoder.paged.is_some();
        let had_live_ssd = self.decoder.ssd_kv.is_some();
        if let Err(err) = self.decoder.check_cancelled() {
            return Err((err, had_live_paged || had_live_ssd));
        }
        let plan = match self.ssd_kv_plan {
            Some(plan) => plan,
            None => {
                return Err((
                    Error::from_reason("Qwen4 SSD KV plan unavailable"),
                    had_live_paged || had_live_ssd,
                ));
            }
        };
        let mut tore_down_broken_ssd_kv = false;
        if self.decoder.ssd_kv.is_some() {
            if preserve_live_prefix && self.ssd_kv_owner == Some((seq, salt)) {
                let health = self.decoder.ssd_kv.as_ref().map_or(Ok(()), |ssd_kv| {
                    ssd_kv.check_writer_health()?;
                    if !ssd_kv.has_normal_kv_planes() {
                        return Err(Error::from_reason(
                            "warm SsdKvPool missing normal KV planes",
                        ));
                    }
                    Ok(())
                });
                if let Err(err) = health {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp::ssd_kv",
                        seq,
                        error = %err,
                        "warm SsdKvPool writer failed prior async write-behind; tearing down dead pool"
                    );
                    self.reset_decoder_preserving_peer_commit_quarantine(
                        Some(seq),
                        "qwen4::ssd_kv::health_reset",
                    );
                    self.clear_saved_history();
                    let _ = self.deactivate_ssd_kv_and_restore_paged();
                    return Err((err, false));
                }
                return Ok(());
            }
            if let Err(err) = self
                .confirm_pending_tree_commit_for_peer(Some(seq), "qwen4::ssd_kv::reset")
                .and_then(|()| self.decoder.settle_metal_pending_gdn())
                .and_then(|()| self.decoder.settle_cuda_pending_gdn())
            {
                return Err((err, false));
            }
            let cancel_flag = self.decoder.cancelled.clone();
            let decode_pass = self.decoder.decode_pass;
            let reset_res = self.decoder.ssd_kv.as_mut().map_or(
                Ok(super::ssd_kv::SsdKvResetOutcome::Reset),
                |ssd_kv| {
                    ssd_kv.reset_cancellable(|| {
                        if !decode_pass
                            && cancel_flag
                                .as_ref()
                                .is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire))
                        {
                            return Err(Error::from_reason("prefill cancelled"));
                        }
                        Ok(())
                    })
                },
            );
            match reset_res {
                Ok(super::ssd_kv::SsdKvResetOutcome::Reset) => {
                    self.clear_ssd_prefix_cells();
                    self.ssd_kv_owner = Some((seq, salt));
                    self.decoder.active_ssd_seq = None;
                    self.evict_parked_peers_for_ssd_kv(seq);
                    return Ok(());
                }
                Ok(super::ssd_kv::SsdKvResetOutcome::Cancelled(cancel_err)) => {
                    return Err((cancel_err, true));
                }
                Err(reset_err) => {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp::ssd_kv",
                        seq,
                        error = %reset_err,
                        "SsdKvPool::reset failed (likely sticky async write-behind error); tearing down broken pool and recreating fresh"
                    );
                    if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                        ssd_kv.discard_pending_gpu_writes();
                        synchronize_gpu_streams();
                        ssd_kv.shutdown_io();
                    }
                    {
                        let _growth_guard = crate::cache_limit::pool_growth_lock()
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        let prev_owner = self.ssd_kv_owner.take();
                        self.clear_ssd_prefix_cells();
                        self.paged_restore_pending = true;
                        self.decoder.ssd_kv = None;
                        if let Some((owner_seq, _)) = prev_owner
                            && self.active_seq != Some(owner_seq)
                        {
                            self.release_scheduled_recurrent_for(owner_seq);
                            if self.in_chat_barrier {
                                self.evicted_barrier_seqs.push(owner_seq);
                            }
                        }
                        self.reset_decoder_preserving_peer_commit_quarantine(
                            Some(seq),
                            "qwen4::ssd_kv::teardown_reset",
                        );
                        self.clear_saved_history();
                        if let Some(guard) = &self._pool_guard {
                            crate::cache_limit::coordinator().update_pool(guard.id(), 0);
                        }
                        crate::array::memory::clear_cache();
                    }
                    tore_down_broken_ssd_kv = true;
                }
            }
        }

        // Case B: switch from `LayerKVPool` (or broken `SsdKvPool` teardown) to
        // a fresh `SsdKvPool` with zero double-allocation via the shared helper.
        let mut evicted_peers = Vec::new();
        let res = {
            let mut ctx = SsdKvMigrationCtx {
                decoder: &mut self.decoder,
                memory_plan: &self.memory_plan,
                pool_guard: &self._pool_guard,
                ssd_kv_owner: &mut self.ssd_kv_owner,
                paged_restore_pending: &mut self.paged_restore_pending,
                rows: &mut self.rows,
                row_last_used: &mut self.row_last_used,
                mtp: &mut self.mtp,
                prefix_states: &mut self.prefix_states,
                disk: &mut self.disk,
                telemetry: &self.telemetry,
                evicted_barrier_seqs: &mut self.evicted_barrier_seqs,
                saved_history: &mut self.saved_history,
                media_specs: &mut self.media_specs,
                prefill_runs: &mut self.prefill_runs,
                in_chat_barrier: self.in_chat_barrier,
            };
            migrate_paged_to_ssd_kv(
                &mut ctx,
                SsdKvMigrationRequest {
                    plan,
                    seq,
                    salt,
                    preserve_live_prefix,
                    had_live_paged,
                    tore_down_broken_ssd_kv,
                },
                &mut evicted_peers,
            )
        };
        for peer in evicted_peers {
            self.reset_draft_lane(peer);
        }
        if res.is_ok() {
            self.clear_ssd_prefix_cells();
        }
        res
    }

    /// Atomic, preflighted teardown of `SsdKvPool` for an incoming short turn in
    /// `prime_prefix_state_inner`.
    ///
    /// When `self.decoder.ssd_kv` is healthy:
    /// 1. Quiesces GPU streams and drains async write-behind OUTSIDE
    ///    `pool_growth_lock()` via [`super::ssd_kv::SsdKvPool::quiesce_for_reset`]
    ///    while keeping `SsdKvPool`, `WriteBehind`, `ReadPool`, Metal planes,
    ///    and `index_array` views completely alive and reusable. If quiesce
    ///    fails (e.g. sticky background `pwrite` error), falls back to
    ///    [`Self::deactivate_ssd_kv_and_restore_paged`] to discard the broken
    ///    pool.
    /// 2. Acquires `pool_growth_lock()` ONCE and atomically checks cancellation
    ///    and projected RAM runway headroom via
    ///    [`check_paged_restore_headroom_parts`]. If a sibling model grew during
    ///    `quiesce_for_reset()` and occupies the ceiling (or cancellation
    ///    tripped), returns `Err` immediately while leaving `SsdKvPool`,
    ///    `ssd_kv_owner`, workers, and parked owner state completely intact.
    /// 3. Still holding the SAME `pool_growth_lock()` guard (zero TOCTOU window),
    ///    detaches I/O workers via [`super::ssd_kv::SsdKvPool::detach_io`]
    ///    (releasing Metal GPU planes immediately with zero thread joins),
    ///    releases any parked owner's recurrent state, zeroes the coordinator
    ///    pool charge, clears MLX's cache, and restores `LayerKVPool`.
    /// 4. Drops `pool_growth_lock()` FIRST, and ONLY THEN drops
    ///    [`super::ssd_kv::SsdKvDetachedIo`] to join `WriteBehind` + `ReadPool`
    ///    strictly OUTSIDE `pool_growth_lock()`.
    ///
    /// Explicit teardown paths (`reset_caches`, `finalize_paged_turn`,
    /// `abort_paged_turn`, `release_owner_resources`) continue calling
    /// [`Self::deactivate_ssd_kv_and_restore_paged`] directly so they still
    /// drop `SsdKvPool` even under sibling pressure.
    fn deactivate_ssd_kv_for_incoming_turn(&mut self) -> Result<()> {
        self.decoder.abort_ssd_kv_prefetch();
        if self.decoder.ssd_kv.is_none() {
            self.ssd_kv_owner = None;
            return self.ensure_kv_pool_restored();
        }
        let healthy = self
            .decoder
            .ssd_kv
            .as_ref()
            .is_some_and(|s| s.check_writer_health().is_ok() && s.has_normal_kv_planes());
        if !healthy {
            return self.deactivate_ssd_kv_and_restore_paged();
        }
        // Step 1 (OUTSIDE `pool_growth_lock()`): quiesce GPU streams and drain
        // async write-behind while keeping `SsdKvPool` and its I/O workers
        // alive and reusable if headroom or cancellation declines.
        if let Some(ssd_kv) = &mut self.decoder.ssd_kv
            && let Err(err) = ssd_kv.quiesce_for_reset()
        {
            tracing::warn!(
                target: "mlx_core::qwen4_exp::ssd_kv",
                error = %err,
                "SsdKvPool::quiesce_for_reset failed before short-turn handoff; tearing down broken pool"
            );
            return self.deactivate_ssd_kv_and_restore_paged();
        }
        // Step 2 (SINGLE `pool_growth_lock()` critical section): declare
        // `detached_io` BEFORE `_growth_guard` so `_growth_guard` is guaranteed
        // to drop first (even on early return or panic), joining `WriteBehind`
        // + `ReadPool` strictly OUTSIDE `pool_growth_lock()`.
        let detached_io;
        let restore_res = {
            let _growth_guard = crate::cache_limit::pool_growth_lock()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.decoder.check_cancelled()?;
            check_paged_restore_headroom_parts(
                &self.decoder.config,
                &self.memory_plan,
                &self._pool_guard,
            )?;
            let old_ssd = self.decoder.ssd_kv.take();
            let old_ssd_seqs: Vec<SeqId> = old_ssd
                .as_ref()
                .map(super::ssd_kv::SsdKvPool::active_seq_ids)
                .unwrap_or_default();
            if let Some(ssd_kv) = old_ssd.as_ref() {
                log_ssd_kv_deactivating(ssd_kv.stats());
            }
            let prev_owner = self.ssd_kv_owner.take();
            self.clear_ssd_prefix_cells();
            self.ssd_kv_no_publish_seqs.clear();
            self.decoder.active_ssd_seq = None;
            self.paged_restore_pending = true;
            detached_io = old_ssd.map(super::ssd_kv::SsdKvPool::detach_io);
            if let Some((owner_seq, _)) = prev_owner
                && self.active_seq != Some(owner_seq)
            {
                self.release_scheduled_recurrent_for(owner_seq);
                if self.in_chat_barrier {
                    self.evicted_barrier_seqs.push(owner_seq);
                }
            }
            for peer_seq in old_ssd_seqs {
                if self.active_seq != Some(peer_seq)
                    && prev_owner.is_none_or(|(owner, _)| owner != peer_seq)
                {
                    self.release_scheduled_recurrent_for(peer_seq);
                    if self.in_chat_barrier {
                        self.evicted_barrier_seqs.push(peer_seq);
                    }
                }
            }
            if let Some(guard) = &self._pool_guard {
                crate::cache_limit::coordinator().update_pool(guard.id(), 0);
            }
            crate::array::memory::clear_cache();
            self.restore_paged_pool_locked()
        };
        drop(detached_io);
        restore_res
    }

    /// Drop `SsdKvPool` and cleanly restore `LayerKVPool` at runway with zero
    /// double-allocation so multi-lane concurrent scheduling resumes.
    pub fn deactivate_ssd_kv_and_restore_paged(&mut self) -> Result<()> {
        self.decoder.abort_ssd_kv_prefetch();
        self.clear_ssd_prefix_cells();
        self.ssd_kv_no_publish_seqs.clear();
        if self.decoder.ssd_kv.is_none() {
            self.ssd_kv_owner = None;
            self.decoder.active_ssd_seq = None;
            return self.ensure_kv_pool_restored();
        }
        // Quiesce GPU streams and join `WriteBehind` + `ReadPool` threads
        // OUTSIDE `pool_growth_lock()` so a slow or stalled swap `pwrite` never
        // blocks concurrent sibling models' pool load/grow/restore paths.
        if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
            log_ssd_kv_deactivating(ssd_kv.stats());
            ssd_kv.discard_pending_gpu_writes();
            synchronize_gpu_streams();
            ssd_kv.shutdown_io();
        }
        let _growth_guard = crate::cache_limit::pool_growth_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev_owner = self.ssd_kv_owner.take();
        let old_ssd_seqs: Vec<SeqId> = self
            .decoder
            .ssd_kv
            .as_ref()
            .map(super::ssd_kv::SsdKvPool::active_seq_ids)
            .unwrap_or_default();
        self.decoder.active_ssd_seq = None;
        self.paged_restore_pending = true;
        self.decoder.ssd_kv = None;
        if let Some((owner_seq, _)) = prev_owner
            && self.active_seq != Some(owner_seq)
        {
            self.release_scheduled_recurrent_for(owner_seq);
            if self.in_chat_barrier {
                self.evicted_barrier_seqs.push(owner_seq);
            }
        }
        for peer_seq in old_ssd_seqs {
            if self.active_seq != Some(peer_seq)
                && prev_owner.is_none_or(|(owner, _)| owner != peer_seq)
            {
                self.release_scheduled_recurrent_for(peer_seq);
                if self.in_chat_barrier {
                    self.evicted_barrier_seqs.push(peer_seq);
                }
            }
        }
        if let Some(guard) = &self._pool_guard {
            crate::cache_limit::coordinator().update_pool(guard.id(), 0);
        }
        crate::array::memory::clear_cache();
        self.restore_paged_pool_locked()
    }

    /// Whether the active `SsdKvPool` is poisoned by a latched GPU sync fault,
    /// missing normal KV planes, or a sticky background writer error.
    pub(super) fn ssd_kv_is_poisoned(&self) -> bool {
        self.decoder.ssd_kv.as_ref().is_some_and(|ssd_kv| {
            ssd_kv.is_gpu_faulted()
                || !ssd_kv.has_normal_kv_planes()
                || ssd_kv.check_writer_health().is_err()
        })
    }

    /// Retry sibling-preserving normal KV plane restoration when `SsdKvPool`
    /// is neither GPU-faulted nor writer-faulted, only waiting in retryable
    /// `WarmIncomplete` after a transient plane allocation failure. Returns
    /// `true` iff normal KV planes were restored and the pool is now healthy.
    fn try_restore_retryable_ssd_kv_planes(&mut self) -> bool {
        let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() else {
            return false;
        };
        if ssd_kv.is_gpu_faulted()
            || ssd_kv.check_writer_health().is_err()
            || !ssd_kv.is_layer_prefill_warm_incomplete()
        {
            return false;
        }
        crate::array::memory::clear_cache();
        if ssd_kv.abort_layer_prefill().is_ok()
            && ssd_kv.has_normal_kv_planes()
            && !ssd_kv.is_gpu_faulted()
            && ssd_kv.check_writer_health().is_ok()
        {
            if let Some(active) = self.decoder.active_ssd_seq
                && !ssd_kv.has_seq(active)
            {
                self.decoder.active_ssd_seq = None;
            }
            self.decoder.abort_ssd_kv_prefetch();
            self.decoder.clear_gather_block_cache();
            return true;
        }
        false
    }

    /// Clear every live recurrent, draft, MTP, prefix-turn, and cached-media
    /// state for `affected_seqs` after their backing KV pool (`LayerKVPool` or
    /// `SsdKvPool`) was dropped or torn down, and publish `affected_seqs` so
    /// `HybridScheduler` rewinds active peers into preemption replay and drops
    /// idle owners' live-table timestamps.
    fn invalidate_peers_after_pool_loss(&mut self, affected_seqs: &[SeqId]) {
        self.decoder.abort_ssd_kv_prefetch();
        self.decoder.clear_ssd_kv_prefetch_history();
        self.decoder.active_ssd_seq = None;
        self.ssd_kv_owner = None;
        self.clear_ssd_prefix_cells();
        self.ssd_kv_no_publish_seqs.clear();
        self.prefill_runs.clear();
        self.media_specs.clear();
        self.decoder.clear_scheduled_chunk_ple();
        self.decoder.clear_gather_block_cache();
        for &seq in affected_seqs {
            self.release_scheduled_recurrent_for(seq);
        }
        self.prefix_states.turns.clear();
        self.prefix_states.decode_tracks.clear();
        self.prefix_states.decode_chains.clear();
        self.decoder.reset();
        self.active_seq = None;
        self.clear_saved_history();
        record_invalidated_ssd_kv_seqs(self, affected_seqs);
    }

    /// Tear down a poisoned `SsdKvPool` (e.g. after a non-OOM GPU sync fault
    /// latches `gpu_fault`), restore a fresh runway `LayerKVPool`, clear all
    /// affected sequences' recurrent/draft/MTP/prefix state, and return every
    /// affected `SeqId` (also queued for [`HybridSchedulerBackend::take_invalidated_ssd_kv_seqs`]).
    pub fn recover_poisoned_ssd_kv_pool(&mut self) -> Vec<SeqId> {
        if !self.ssd_kv_is_poisoned() || self.try_restore_retryable_ssd_kv_planes() {
            return Vec::new();
        }
        let mut affected: Vec<SeqId> = self
            .decoder
            .ssd_kv
            .as_ref()
            .map(super::ssd_kv::SsdKvPool::active_seq_ids)
            .unwrap_or_default();
        if let Some((owner, _)) = self.ssd_kv_owner {
            affected.push(owner);
        }
        affected.extend(self.rows.keys().copied());
        if let Some(active) = self.active_seq {
            affected.push(active);
        }
        affected.extend(self.open_turns.iter().copied());
        affected.extend(self.active_scheduled_seqs.iter().copied());
        affected.sort_unstable();
        affected.dedup();

        let gpu_faulted = self
            .decoder
            .ssd_kv
            .as_ref()
            .is_some_and(super::ssd_kv::SsdKvPool::is_gpu_faulted);
        tracing::warn!(
            target: "mlx_core::qwen4_exp::ssd_kv",
            gpu_faulted,
            affected = ?affected,
            "recovering poisoned SsdKvPool: detaching pool, restoring LayerKVPool, and invalidating affected peers"
        );

        self.decoder.abort_ssd_kv_prefetch();
        self.decoder.clear_ssd_kv_prefetch_history();
        self.decoder.clear_gather_block_cache();
        if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
            log_ssd_kv_deactivating(ssd_kv.stats());
            ssd_kv.discard_pending_gpu_writes();
            synchronize_gpu_streams();
            ssd_kv.shutdown_io();
        }
        {
            let _growth_guard = crate::cache_limit::pool_growth_lock()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.ssd_kv_owner = None;
            self.clear_ssd_prefix_cells();
            self.ssd_kv_no_publish_seqs.clear();
            self.decoder.active_ssd_seq = None;
            self.paged_restore_pending = true;
            self.decoder.ssd_kv = None;
            if let Some(guard) = &self._pool_guard {
                crate::cache_limit::coordinator().update_pool(guard.id(), 0);
            }
            crate::array::memory::clear_cache();
            if let Err(restore_err) = self.restore_paged_pool_locked() {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::ssd_kv",
                    error = %restore_err,
                    "best-effort LayerKVPool restore after poisoned SsdKvPool teardown failed; paged_restore_pending remains armed"
                );
            }
        }
        self.invalidate_peers_after_pool_loss(&affected);
        affected
    }

    /// Verify that an active multi-sequence `SsdKvPool` has enough free
    /// 256-block slabs for `growths` (`(seq_id, target_tokens)`) BEFORE
    /// entering `Decoder` (where a non-`is_paged_allocation_blocked` error
    /// would reset decoder state). Returns a typed slab-exhaustion error when
    /// slabs are insufficient so `HybridScheduler` can reclaim idle owners or
    /// preempt and retry cleanly.
    fn check_ssd_kv_slab_headroom(&self, growths: &[(SeqId, usize)], ctx: &str) -> Result<()> {
        let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() else {
            return Ok(());
        };
        if self.ssd_kv_owner.is_some() || growths.is_empty() {
            return Ok(());
        }
        let mut max_target: Vec<(SeqId, usize)> = Vec::with_capacity(growths.len());
        for &(seq_id, target_tokens) in growths {
            if let Some(entry) = max_target.iter_mut().find(|(s, _)| *s == seq_id) {
                entry.1 = entry.1.max(target_tokens);
            } else {
                max_target.push((seq_id, target_tokens));
            }
        }
        let needed_slabs: usize = max_target
            .iter()
            .map(|&(seq_id, target_tokens)| ssd_kv.slabs_needed_for_len(seq_id, target_tokens))
            .sum();
        let avail_slabs = ssd_kv.free_and_reclaimable_slab_count();
        if needed_slabs > avail_slabs {
            return Err(Error::from_reason(format!(
                "{ctx}: {} (need {needed_slabs} more slabs, {} free + {} cached reclaimable of {})",
                super::ssd_kv::SSD_KV_SLAB_EXHAUSTED_MSG,
                ssd_kv.free_slab_count(),
                ssd_kv.cached_unpinned_slab_count(),
                ssd_kv.total_slab_count(),
            )));
        }
        let new_seqs = max_target
            .iter()
            .filter(|&&(seq_id, _)| !ssd_kv.has_seq(seq_id))
            .count();
        if new_seqs > ssd_kv.free_seq_slot_count() {
            return Err(Error::from_reason(format!(
                "{ctx}: {} ({} {}, need {new_seqs} new seq slots, {} free)",
                super::ssd_kv::SSD_KV_SLAB_EXHAUSTED_MSG,
                super::ssd_kv::SSD_KV_SEQ_SLOT_EXHAUSTED_MSG,
                super::ssd_kv::MAX_CONCURRENT_SEQS,
                ssd_kv.free_seq_slot_count(),
            )));
        }
        Ok(())
    }

    /// Promote a live `LayerKVPool` into a shared-LRU multi-sequence
    /// [`super::ssd_kv::SsdKvPool`] at a clean step boundary, migrating ALL
    /// live sequences in `LayerKVPool` via
    /// [`super::ssd_kv::SsdKvStaging::extract_from_paged_multi`] with **ZERO
    /// active-peer eviction** and **ZERO GPU double-allocation**.
    pub fn promote_paged_to_multi_seq_ssd_kv(&mut self) -> Result<ScheduledSsdKvPromotion> {
        self.promote_paged_to_multi_seq_ssd_kv_for(None)
    }

    fn promote_paged_to_multi_seq_ssd_kv_for(
        &mut self,
        triggering_seq: Option<SeqId>,
    ) -> Result<ScheduledSsdKvPromotion> {
        if self.decoder.ssd_kv.is_some() {
            self.try_restore_retryable_ssd_kv_planes();
            if self.ssd_kv_is_poisoned() {
                let _ = self.recover_poisoned_ssd_kv_pool();
            } else {
                return Ok(if self.ssd_kv_owner.is_none() {
                    ScheduledSsdKvPromotion::Active
                } else {
                    ScheduledSsdKvPromotion::Defer
                });
            }
        }
        if !self.supports_scheduled_ssd_kv() {
            return Ok(ScheduledSsdKvPromotion::NotNeeded);
        }
        let Some(plan) = self.ssd_kv_plan else {
            return Ok(ScheduledSsdKvPromotion::NotNeeded);
        };
        if self.decoder.paged.is_none() {
            return Ok(ScheduledSsdKvPromotion::NotNeeded);
        }
        // Never swap out `LayerKVPool` while any peer is paused mid-layer in a
        // resumable prefill chunk.
        if self
            .prefill_runs
            .values()
            .any(|paused| !paused.is_between_chunks())
        {
            return Ok(ScheduledSsdKvPromotion::Defer);
        }

        // Partition media-holding sequences into:
        // 1. Active / non-evictable media turns -> legitimately `Defer` until
        //    they finish and unblock promotion.
        // 2. Idle completed media rows -> proactively evict them right here so
        //    a parked finished image owner never stalls long text admission.
        let mut media_seqs: Vec<SeqId> = self.media_specs.keys().copied().collect();
        for (&s, turn) in &self.prefix_states.turns {
            if turn.is_media {
                media_seqs.push(s);
            }
        }
        for (&s, state) in &self.rows {
            if state.has_media() {
                media_seqs.push(s);
            }
        }
        if let Some(active) = self.active_seq {
            if self.decoder.has_media_rope() || !self.decoder.media_digests.is_empty() {
                media_seqs.push(active);
            }
        } else if (self.decoder.has_media_rope() || !self.decoder.media_digests.is_empty())
            && !self.open_turns.is_empty()
        {
            return Ok(ScheduledSsdKvPromotion::Defer);
        }
        media_seqs.sort_unstable();
        media_seqs.dedup();

        let keep_seq = triggering_seq.unwrap_or(SeqId::MAX);
        if media_seqs
            .iter()
            .any(|&s| !self.is_evictable_idle_victim(s, keep_seq))
        {
            return Ok(ScheduledSsdKvPromotion::Defer);
        }
        if !media_seqs.is_empty() {
            let mut evicted_idle_media = Vec::with_capacity(media_seqs.len());
            for victim in media_seqs {
                let _ = self.evict_idle_row(victim, false);
                if self.seq_has_media(victim) {
                    if !evicted_idle_media.is_empty() {
                        record_invalidated_ssd_kv_seqs(self, &evicted_idle_media);
                    }
                    return Ok(ScheduledSsdKvPromotion::Defer);
                }
                evicted_idle_media.push(victim);
            }
            record_invalidated_ssd_kv_seqs(self, &evicted_idle_media);
        }
        if self.active_seq.is_none()
            && (self.decoder.has_media_rope() || !self.decoder.media_digests.is_empty())
        {
            self.decoder.reset();
            self.clear_saved_history();
        }

        // Confirm pending tree commits and settle all deferred GDN states
        // across active + parked peers BEFORE reading `LayerKVPool` pages.
        self.confirm_pending_tree_commit_for_peer(None, "qwen4::ssd_kv::promote_multi")?;
        self.decoder.settle_metal_pending_gdn()?;
        self.decoder.settle_cuda_pending_gdn()?;
        let parked_seqs: Vec<SeqId> = self.rows.keys().copied().collect();
        let saved_active = self.active_seq;
        for peer in parked_seqs {
            if self
                .rows
                .get(&peer)
                .is_some_and(|s| s.pending_gdn_count() > 0)
            {
                self.activate_row(peer)?;
                self.decoder.settle_metal_pending_gdn()?;
                self.decoder.settle_cuda_pending_gdn()?;
            }
        }
        if let Some(active) = saved_active
            && self.active_seq != Some(active)
        {
            let _ = self.activate_row(active);
        }
        let _ = self.mtp.sync_open_wave_checked(
            self.decoder.paged.as_mut(),
            "qwen4::mtp::ssd_kv_promote_multi_eval",
            "qwen4::mtp::ssd_kv_promote_multi_sync",
        );

        // Reclaim excess idle parked rows when `LayerKVPool` holds more than
        // `MAX_CONCURRENT_SEQS` live sequences so multi-seq promotion never
        // trips the 64-slot sequence registry cap on idle owners.
        while self
            .decoder
            .paged
            .as_ref()
            .is_some_and(|a| a.live_seq_ids().len() > super::ssd_kv::MAX_CONCURRENT_SEQS)
        {
            let Some(victim) = self.evictable_idle_victim(keep_seq) else {
                break;
            };
            if !self.evict_idle_row(victim, false) {
                break;
            }
        }

        // Collect all live sequences in `LayerKVPool` whose recurrent state
        // is alive in `self.active_seq` / `self.rows`.
        let mut sources_owned: Vec<(u32, u64, Vec<u32>, Vec<u32>)> = Vec::new();
        let mut empty_live_seqs: Vec<(u32, u64)> = Vec::new();
        {
            let adapter =
                self.decoder.paged.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 multi-seq SSD promotion missing paged")
                })?;
            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                "qwen4::ssd_kv::promote_multi_pre_flush",
            )?;
            if let Err(err) = adapter.eval_pending_pool_writes() {
                adapter.discard_pending_pool_writes();
                return Err(Error::from_reason(err));
            }
            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                "qwen4::ssd_kv::promote_multi_sync",
            )?;
            for seq_id in adapter.live_seq_ids() {
                let history_opt: Option<&[u32]> = if self.active_seq == Some(seq_id) {
                    Some(self.decoder.history.as_slice())
                } else {
                    self.rows.get(&seq_id).map(|s| s.history())
                };
                let Some(history) = history_opt else {
                    continue;
                };
                let salt = adapter.request_cache_salt_for(seq_id).unwrap_or(0);
                let Some(table) = adapter.block_table_for(seq_id) else {
                    continue;
                };
                let req_tokens = adapter.request_tokens_for(seq_id).unwrap_or(&[]);
                if history.is_empty() || req_tokens != history {
                    if history.is_empty() && req_tokens.is_empty() {
                        empty_live_seqs.push((seq_id, salt));
                    }
                    continue;
                }
                sources_owned.push((seq_id, salt, table.block_ids(), history.to_vec()));
            }
        }

        let slab_tokens = super::ssd_kv::SSD_KV_SLAB_TOKENS;
        let needed_agg_tokens: usize = sources_owned
            .iter()
            .map(|(_, _, _, toks)| {
                toks.len()
                    .div_ceil(slab_tokens)
                    .max(1)
                    .saturating_mul(slab_tokens)
            })
            .sum();
        let max_aggregate_tokens =
            plan.aggregate_window_tokens
                .max(plan.virtual_window_tokens as usize)
                .max(needed_agg_tokens)
                .min(super::ssd_kv::SSD_KV_MAX_AGGREGATE_TOKENS as usize) as u32;
        let max_per_seq_tokens =
            max_aggregate_tokens.min(super::ssd_kv::SSD_KV_MAX_CONTEXT_TOKENS) as usize;
        let agg_blocks = max_aggregate_tokens.div_ceil(super::ssd_kv::SSD_KV_PAGE_TOKENS as u32);
        let total_slabs = (agg_blocks
            .max(1)
            .next_multiple_of(super::ssd_kv::SSD_KV_SLAB_BLOCKS as u32)
            as usize)
            / super::ssd_kv::SSD_KV_SLAB_BLOCKS;

        // Collect live RAM-resident 1,024-aligned `prefix_states` cells FIRST
        // (ordered by recency then depth, capped at 6 entries and 256 MiB /
        // slab headroom) whose `LayerKVPool` pages are still live and
        // identity-verified in the prefix cache, ONLY when `LayerKVPool` runs
        // in pass-invariant text key mode.
        //
        // Recording ONLY accepted `prefix_candidates`' slabs in
        // `seen_sealed_hashes` enforces the strict invariant that NO orphaned
        // slabs without a backing migrated `SsdPrefixCellStore` `Cell` are
        // ever sealed into `SsdKvPool::hash_to_slabs` during promotion.
        let allow_prefix_migration = self.pass_invariant_text_keys_enabled();
        let pages_per_slab = super::ssd_kv::SSD_KV_SLAB_INDEX_PAGES;
        let mut seen_sealed_hashes: std::collections::HashMap<[u8; 32], (u32, Vec<u32>)> =
            std::collections::HashMap::new();
        let mut used_slabs: usize = sources_owned
            .iter()
            .map(|(_, _, _, toks)| {
                toks.len()
                    .div_ceil(super::ssd_kv::SSD_KV_PAGE_TOKENS)
                    .div_ceil(super::ssd_kv::SSD_KV_SLAB_BLOCKS)
            })
            .sum();

        // Precompute chained 1,024-token slab digests for eligible live
        // sequences so we can both accurately account for slabs already covered
        // by live sequences and attach each live sequence's maximal matching
        // leading prefix to `prefix_candidates`' canonical slabs without
        // duplicating them.
        let live_raw_hashes: Vec<Vec<[u8; 32]>> = sources_owned
            .iter()
            .map(|(seq_id, salt, _, tokens)| {
                if !allow_prefix_migration || self.ssd_kv_no_publish_seqs.contains(seq_id) {
                    Vec::new()
                } else {
                    super::ssd_kv::ssd_kv_slab_hashes_for_tokens(*salt, tokens)
                }
            })
            .collect();

        // Collect 1,024-floored structural/explicit anchor rows across live
        // sequences so migrated anchor cells preserve `is_anchor = true`.
        let mut live_anchor_rows: std::collections::HashSet<usize> =
            std::collections::HashSet::new();
        for (seq_id, _, _, tokens) in &sources_owned {
            if let Some(row) =
                self.ssd_kv_shared_anchor_row(*seq_id, tokens.len(), Some(tokens.as_slice()))
            {
                live_anchor_rows.insert(row);
            }
        }

        const MAX_MIGRATED_PREFIX_CELLS: usize = 6;
        let idx_page_bytes = if super::ssd_kv::default_ssd_kv_index_dtype()
            == mlx_paged_attn::metal::MetalDtype::Fp8E4M3
        {
            super::ssd_kv::SSD_KV_INDEX_PAGE_BYTES_FP8
        } else {
            super::ssd_kv::SSD_KV_INDEX_PAGE_BYTES_BF16
        };
        let prospective_index_bytes = plan.index_bytes.max(
            (plan.num_layers as u64)
                .saturating_mul(total_slabs as u64)
                .saturating_mul(super::ssd_kv::SSD_KV_SLAB_INDEX_PAGES as u64)
                .saturating_mul(idx_page_bytes as u64),
        );
        let prospective_sidecar_bytes = plan.scale_sidecar_bytes.max(
            (plan.num_layers as u64)
                .saturating_mul(total_slabs as u64)
                .saturating_mul(
                    (super::ssd_kv::SSD_KV_SLAB_BLOCKS
                        * super::ssd_kv::SSD_KV_SCALE_BYTES_PER_BLOCK) as u64,
                ),
        );
        let prospective_ssd_bytes = prospective_index_bytes
            .saturating_add(
                (plan.num_layers as u64)
                    .saturating_mul(u64::from(plan.hot_slots_per_layer))
                    .saturating_mul(super::ssd_kv::SSD_KV_RECORD_BYTES as u64),
            )
            .saturating_add(prospective_sidecar_bytes);
        let max_migrated_cell_bytes =
            self.ssd_prefix_cell_budget_bytes_for_plan(prospective_ssd_bytes);
        struct MigratedPrefixCandidate {
            id: EntryId,
            salt: u64,
            row: usize,
            page_ids: Vec<u32>,
            slab_hashes: Vec<[u8; 32]>,
            is_anchor: bool,
        }
        let mut prefix_candidates: Vec<MigratedPrefixCandidate> = Vec::new();
        let grid = self.decoder.prefill_slice_size();
        if allow_prefix_migration
            && max_migrated_cell_bytes > 0
            && let Some(adapter) = self.decoder.paged.as_ref()
        {
            self.prefix_states.prune(adapter, grid);
            let raw_candidates: Vec<(
                EntryId,
                u64,
                usize,
                u64,
                Option<std::time::Instant>,
                Vec<u32>,
                Vec<[u8; 32]>,
                bool,
            )> = adapter.with_prefix_cache_probe(|alloc| {
                self.prefix_states
                    .store
                    .entries()
                    .filter_map(|entry| {
                        let cell = entry.ram()?;
                        let row = entry.depth();
                        if cell.is_media()
                            || !prefix_state::is_pass_invariant_text_keys(entry.extra_keys())
                            || cell.grid != grid
                            || row < slab_tokens
                            || !row.is_multiple_of(slab_tokens)
                            || row > max_per_seq_tokens
                            || entry.tokens().len() != row
                            || entry.chain().len() != row / prefix_state::BLOCK_ROWS
                            || entry.extra_keys().len() > entry.chain().len()
                        {
                            return None;
                        }
                        let tokens = entry.tokens();
                        let extra_keys = entry.extra_keys();
                        let chain = entry.chain();
                        let salt = entry.salt();
                        let mut page_ids = Vec::with_capacity(chain.len());
                        let mut prev_hash = 0u64;
                        for (block_idx, &hash) in chain.iter().enumerate() {
                            let start = block_idx * prefix_state::BLOCK_ROWS;
                            let end = start + prefix_state::BLOCK_ROWS;
                            let block_tokens = tokens.get(start..end)?;
                            let parent_hash = if block_idx == 0 { 0 } else { prev_hash };
                            let block_extra =
                                extra_keys.get(block_idx).map_or(&[][..], Vec::as_slice);
                            let block = alloc.cached_block_verified(
                                hash,
                                block_tokens,
                                parent_hash,
                                block_extra,
                                salt,
                                block_idx,
                            )?;
                            page_ids.push(block.block_id);
                            prev_hash = hash;
                        }
                        let slab_hashes =
                            super::ssd_kv::ssd_kv_slab_hashes_for_tokens(salt, tokens);
                        if slab_hashes.len() != row / slab_tokens {
                            return None;
                        }
                        let is_anchor = row == 10_240
                            || row == 8_192
                            || live_anchor_rows.contains(&row)
                            || self
                                .prefix_states
                                .structural_anchors(tokens)
                                .iter()
                                .any(|&a| (a / slab_tokens) * slab_tokens == row);
                        Some((
                            entry.id(),
                            salt,
                            row,
                            cell.bytes(),
                            self.prefix_states.entry_last_used(entry.id()),
                            page_ids,
                            slab_hashes,
                            is_anchor,
                        ))
                    })
                    .collect()
            });
            let mut sorted = raw_candidates;
            sorted.sort_by(|a, b| b.4.cmp(&a.4).then_with(|| b.2.cmp(&a.2)));
            let mut total_cell_bytes = 0u64;
            for (id, salt, row, cell_bytes, _last_used, page_ids, slab_hashes, is_anchor) in sorted
            {
                if prefix_candidates.len() >= MAX_MIGRATED_PREFIX_CELLS {
                    break;
                }
                if cell_bytes == 0
                    || total_cell_bytes.saturating_add(cell_bytes) > max_migrated_cell_bytes
                {
                    continue;
                }
                // Skip superseded non-anchor ancestor tips when a deeper tip of
                // the same lineage was already selected.
                if !is_anchor
                    && prefix_candidates.iter().any(|acc| {
                        acc.salt == salt
                            && acc.row > row
                            && acc.slab_hashes.starts_with(&slab_hashes)
                    })
                {
                    continue;
                }
                let mut conflict = false;
                let mut new_slabs = 0usize;
                let mut local_seen: std::collections::HashMap<[u8; 32], (u32, &[u32])> =
                    std::collections::HashMap::new();
                for (k, &digest) in slab_hashes.iter().enumerate() {
                    let p_lo = k * pages_per_slab;
                    let p_hi = p_lo + pages_per_slab;
                    let Some(cand_slab_pages) = page_ids.get(p_lo..p_hi) else {
                        conflict = true;
                        break;
                    };
                    if let Some((prev_k, prev_pages)) = seen_sealed_hashes.get(&digest) {
                        if *prev_k != k as u32 || prev_pages.as_slice() != cand_slab_pages {
                            conflict = true;
                            break;
                        }
                    } else if let Some(&(prev_k, prev_pages)) = local_seen.get(&digest) {
                        if prev_k != k as u32 || prev_pages != cand_slab_pages {
                            conflict = true;
                            break;
                        }
                    } else {
                        local_seen.insert(digest, (k as u32, cand_slab_pages));
                        let covered_by_live = sources_owned.iter().zip(live_raw_hashes.iter()).any(
                            |((_, _, live_pages, _), raw_h)| {
                                raw_h.len() > k
                                    && live_pages.len() >= p_hi
                                    && raw_h[..=k] == slab_hashes[..=k]
                                    && live_pages[..p_hi] == page_ids[..p_hi]
                            },
                        );
                        if !covered_by_live {
                            new_slabs += 1;
                        }
                    }
                }
                if conflict || used_slabs.saturating_add(new_slabs) > total_slabs {
                    continue;
                }
                for (k, &digest) in slab_hashes.iter().enumerate() {
                    let p_lo = k * pages_per_slab;
                    let p_hi = p_lo + pages_per_slab;
                    seen_sealed_hashes
                        .entry(digest)
                        .or_insert_with(|| (k as u32, page_ids[p_lo..p_hi].to_vec()));
                }
                used_slabs = used_slabs.saturating_add(new_slabs);
                total_cell_bytes = total_cell_bytes.saturating_add(cell_bytes);
                prefix_candidates.push(MigratedPrefixCandidate {
                    id,
                    salt,
                    row,
                    page_ids,
                    slab_hashes,
                    is_anchor,
                });
            }
        }

        // For each live sequence in `sources_owned`, pass ONLY the maximal
        // leading prefix of `slab_hashes` whose `(local_k, 32-page page_ids)`
        // exactly match an accepted `prefix_candidate`'s canonical slabs. Any
        // un-backed tail slabs (or all slabs when `prefix_candidates` is empty)
        // stay unsealed so promotion NEVER seals orphaned slabs into `hash_to_slabs`.
        let mut seq_slab_hashes_owned: Vec<Vec<[u8; 32]>> = Vec::with_capacity(sources_owned.len());
        for ((_, _, page_ids, _), raw_hashes) in sources_owned.iter().zip(live_raw_hashes.iter()) {
            if raw_hashes.is_empty() || seen_sealed_hashes.is_empty() {
                seq_slab_hashes_owned.push(Vec::new());
                continue;
            }
            let mut accepted: Vec<[u8; 32]> = Vec::with_capacity(raw_hashes.len());
            for (k, &digest) in raw_hashes.iter().enumerate() {
                let p_lo = k * pages_per_slab;
                let p_hi = p_lo + pages_per_slab;
                if p_hi > page_ids.len() {
                    break;
                }
                let slab_pages = &page_ids[p_lo..p_hi];
                let Some((canon_k, canon_pages)) = seen_sealed_hashes.get(&digest) else {
                    break;
                };
                if *canon_k != k as u32 || canon_pages.as_slice() != slab_pages {
                    break;
                }
                accepted.push(digest);
            }
            seq_slab_hashes_owned.push(accepted);
        }

        // Preflight staging & swap file OUTSIDE `pool_growth_lock()` before
        // touching `LayerKVPool` or any peer state. Any failure here leaves
        // `LayerKVPool` and every active peer completely intact.
        let preflight = if !sources_owned.is_empty() || !prefix_candidates.is_empty() {
            let source_pool = self
                .decoder
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 multi-seq SSD promotion missing paged"))?
                .layer_kv_pool();
            let sources: Vec<super::ssd_kv::SsdKvPagedSeqSource<'_>> = sources_owned
                .iter()
                .map(
                    |(seq_id, salt, page_ids, tokens)| super::ssd_kv::SsdKvPagedSeqSource {
                        seq_id: *seq_id,
                        salt: *salt,
                        page_ids: page_ids.as_slice(),
                        tokens: tokens.as_slice(),
                    },
                )
                .collect();
            let seq_hashes_slices: Vec<&[[u8; 32]]> =
                seq_slab_hashes_owned.iter().map(Vec::as_slice).collect();
            let prefix_specs: Vec<super::ssd_kv::StagedPrefixSpec<'_>> = prefix_candidates
                .iter()
                .map(|c| super::ssd_kv::StagedPrefixSpec {
                    page_ids: c.page_ids.as_slice(),
                    slab_hashes: c.slab_hashes.as_slice(),
                })
                .collect();
            // SAFETY: `eval_pending_pool_writes` + `synchronize_gpu_streams_checked`
            // completed every prior GPU write on all streams above, and `&mut self`
            // guarantees exclusive access while staging reads `source_pool`.
            let staging = unsafe {
                super::ssd_kv::SsdKvStaging::extract_from_paged_multi_with_prefixes(
                    source_pool,
                    &sources,
                    &seq_hashes_slices,
                    &prefix_specs,
                    max_aggregate_tokens,
                    || self.decoder.check_cancelled(),
                )?
            };
            super::ssd_kv::SsdKvPreflight::from_staging(staging)?
        } else {
            super::ssd_kv::SsdKvPreflight::prepare_empty_multi(
                plan.num_layers,
                max_aggregate_tokens,
            )?
        };

        let expected_ssd_bytes = prospective_ssd_bytes;
        let alloc_tokens =
            if sources_owned.len() == 1 && sources_owned[0].0 == super::ssd_kv::PRIMARY_SEQ_ID {
                sources_owned[0].3.clone()
            } else {
                Vec::new()
            };

        let mut preflight = Some(preflight);
        let mut affected_seqs: Vec<SeqId> = Vec::new();
        let mut migrated_cells: Vec<(u64, usize, Vec<[u8; 32]>, Arc<prefix_state::Cell>, bool)> =
            Vec::new();
        let alloc_outcome = {
            let _growth_guard = crate::cache_limit::pool_growth_lock()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.decoder.check_cancelled()?;
            if let Some(err) = check_ssd_kv_headroom_parts(
                &self.memory_plan,
                &self._pool_guard,
                expected_ssd_bytes,
            ) {
                return Err(err);
            }

            // Commit boundary: collect every sequence whose KV/recurrent state
            // depends on `LayerKVPool` BEFORE dropping it so post-drop recovery
            // never leaves any peer with stale `rows[seq]` or scheduler state
            // pointing at an empty restored `LayerKVPool`.
            if let Some(adapter) = &self.decoder.paged {
                affected_seqs.extend(adapter.live_seq_ids());
            }
            affected_seqs.extend(self.rows.keys().copied());
            if let Some(active) = self.active_seq {
                affected_seqs.push(active);
            }
            affected_seqs.extend(self.open_turns.iter().copied());
            affected_seqs.extend(self.active_scheduled_seqs.iter().copied());
            affected_seqs.sort_unstable();
            affected_seqs.dedup();

            // Extract shallow handle clones of selected live RAM prefix cells
            // BEFORE `self.prefix_states.reset(...)` drops RAM copies.
            for candidate in &prefix_candidates {
                if !candidate.slab_hashes.is_empty()
                    && let Some(entry) = self.prefix_states.store.get(candidate.id)
                    && let Some(cell) = entry.ram()
                {
                    migrated_cells.push((
                        candidate.salt,
                        candidate.row,
                        candidate.slab_hashes.clone(),
                        Arc::new(cell.clone_handles_without_draft()),
                        candidate.is_anchor,
                    ));
                }
            }

            if let Some(adapter) = &mut self.decoder.paged {
                drain_paged_writes_before_release(adapter);
                let live_seqs = adapter.live_seq_ids();
                if let Some(disk) = self.disk.as_mut() {
                    for s in &live_seqs {
                        disk.close(*s);
                    }
                    for &s in self.prefix_states.turns.keys() {
                        disk.close(s);
                    }
                }
                self.prefix_states.reset(self.disk.is_some());
                self.telemetry.sync(&self.prefix_states);
                for &s in &live_seqs {
                    let _ = adapter.release_request_for(s);
                }
                let _ = adapter.release_request_and_purge_prefix_cache();
                self.decoder
                    .weights
                    .live
                    .sync_prefix_cache_evictions(adapter.prefix_cache_evictions());
            }
            self.paged_restore_pending = true;
            self.decoder.paged = None;
            self.decoder.clear_gather_block_cache();
            self.prefill_runs.clear();
            self.decoder.clear_scheduled_chunk_ple();
            if let Some(guard) = &self._pool_guard {
                crate::cache_limit::coordinator().update_pool(guard.id(), 0);
            }
            synchronize_gpu_streams();
            crate::array::memory::clear_cache();

            #[cfg(any(test, feature = "test-hooks"))]
            let injected_alloc_err =
                take_test_multi_seq_ssd_promote_fault(MultiSeqSsdPromoteFaultStage::PostDropAlloc);
            #[cfg(not(any(test, feature = "test-hooks")))]
            let injected_alloc_err: Option<Error> = None;

            let alloc_res = if let Some(err) = injected_alloc_err {
                Err(err)
            } else if let Some(err) = check_ssd_kv_headroom_parts(
                &self.memory_plan,
                &self._pool_guard,
                expected_ssd_bytes,
            ) {
                Err(err)
            } else if let Some(pf) = preflight.take() {
                super::ssd_kv::SsdKvPool::allocate_from_preflight(
                    pf,
                    plan.hot_slots_per_layer,
                    alloc_tokens,
                )
            } else {
                Err(Error::from_reason(
                    "Qwen4 multi-seq SSD KV preflight missing",
                ))
            };
            match alloc_res {
                Ok((mut ssd_kv, hydration)) => {
                    let allocated = ssd_kv.allocated_bytes();
                    if let Some(guard) = &self._pool_guard {
                        ssd_kv.attach_memory_coordinator(guard, self.memory_plan.ceiling_bytes());
                    }
                    Ok((ssd_kv, hydration, allocated))
                }
                Err(err) => {
                    if let Err(restore_err) = self.restore_paged_pool_locked() {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp::ssd_kv",
                            error = %restore_err,
                            "best-effort LayerKVPool restore after failed multi-seq SSD allocation also failed"
                        );
                    }
                    Err(err)
                }
            }
        };
        let (mut ssd_kv, hydration, allocated) = match alloc_outcome {
            Ok(triple) => triple,
            Err(err) => {
                self.invalidate_peers_after_pool_loss(&affected_seqs);
                return Err(err);
            }
        };

        #[cfg(any(test, feature = "test-hooks"))]
        let injected_hydrate_err =
            take_test_multi_seq_ssd_promote_fault(MultiSeqSsdPromoteFaultStage::PostDropHydrate);
        #[cfg(not(any(test, feature = "test-hooks")))]
        let injected_hydrate_err: Option<Error> = None;

        let post_alloc_err: Option<Error> = if let Some(err) = injected_hydrate_err {
            Some(err)
        } else if let Some(hydration) = hydration
            && let Err(err) = ssd_kv.hydrate_from_staging(hydration)
        {
            Some(err)
        } else {
            let mut begin_err = None;
            for (seq_id, salt) in empty_live_seqs {
                if !ssd_kv.has_seq(seq_id)
                    && let Err(err) = ssd_kv.begin_seq(seq_id, salt, &[])
                {
                    begin_err = Some(err);
                    break;
                }
            }
            begin_err
        };

        if let Some(err) = post_alloc_err {
            ssd_kv.shutdown_io();
            {
                let _growth_guard = crate::cache_limit::pool_growth_lock()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                drop(ssd_kv);
                if let Some(guard) = &self._pool_guard {
                    crate::cache_limit::coordinator().update_pool(guard.id(), 0);
                }
                synchronize_gpu_streams();
                crate::array::memory::clear_cache();
                if let Err(restore_err) = self.restore_paged_pool_locked() {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp::ssd_kv",
                        error = %restore_err,
                        "best-effort LayerKVPool restore after failed multi-seq SSD hydration also failed"
                    );
                }
            }
            self.invalidate_peers_after_pool_loss(&affected_seqs);
            return Err(err);
        }

        let active_seq = self.active_seq;
        let active_in_ssd = active_seq.filter(|&s| ssd_kv.has_seq(s));
        let migrated_count = sources_owned.len();
        self.decoder.ssd_kv = Some(ssd_kv);
        self.decoder.active_ssd_seq = active_in_ssd;
        self.ssd_kv_owner = None;
        self.paged_restore_pending = false;
        self.ssd_prefix_cells.clear();
        if !migrated_cells.is_empty() {
            let max_bytes = self.ssd_prefix_cell_budget_bytes();
            if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
                // Insert oldest-first so the most recent entries stay freshest in LRU.
                for (salt, row, slab_hashes, cell, is_anchor) in migrated_cells.into_iter().rev() {
                    let Some(&last_hash) = slab_hashes.last() else {
                        continue;
                    };
                    let matched_chain = ssd_kv.match_prefix_slabs_with_gens(&slab_hashes);
                    if matched_chain.len() == slab_hashes.len() {
                        let _ = self.ssd_prefix_cells.insert(
                            salt,
                            row,
                            last_hash,
                            matched_chain,
                            cell,
                            is_anchor,
                            max_bytes,
                        );
                    }
                }
            }
        }
        // Unseal any pinned (`refcount >= 1`) or unpinned (`refcount == 0`)
        // slabs that were sealed during hydration without a retained `Cell` in
        // `self.ssd_prefix_cells` (e.g., if actual post-promotion budget
        // rejected or evicted a migrated cell).
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut()
            && ssd_kv.sealed_slab_count() > 0
        {
            let live_chains = self.ssd_prefix_cells.referenced_slabs();
            let unsealed_pinned = ssd_kv.unseal_unbacked_pinned_slabs(&live_chains);
            if unsealed_pinned > 0 {
                tracing::debug!(
                    target: "mlx_core::qwen4_exp::ssd_kv",
                    unsealed_pinned,
                    "unsealed unbacked pinned SsdKvPool slabs after promotion"
                );
            }
        }
        self.prune_orphaned_ssd_kv_slabs();
        let migrated_prefix_cells_count = self.ssd_prefix_cells.len();
        self.prefix_states.bump_probe_generation();
        tracing::info!(
            "Qwen4Exp ssd_kv: promoted LayerKVPool -> multi-seq SsdKvPool (migrated_seqs={}, migrated_prefix_cells={}, agg_window={}, hot_slots={}/layer, allocated={:.1} MiB)",
            migrated_count,
            migrated_prefix_cells_count,
            max_aggregate_tokens,
            plan.hot_slots_per_layer,
            allocated as f64 / (1024.0 * 1024.0),
        );
        Ok(ScheduledSsdKvPromotion::Active)
    }

    /// Whether `entry` is still genuinely durable on SSD (its state object,
    /// full KV block chain, and any required draft segments all remain indexed
    /// on the cold tier). Pure in-memory index check, zero disk I/O.
    pub fn entry_durable_intact(
        &self,
        entry: &crate::disk_tier::store::Entry<prefix_state::Cell>,
    ) -> bool {
        self.disk
            .as_ref()
            .is_some_and(|disk| disk.entry_ssd_intact(entry))
    }

    fn is_evictable_idle_victim(&self, id: SeqId, keep_seq: SeqId) -> bool {
        id != keep_seq
            && !self.open_turns.contains(&id)
            && !self.active_scheduled_seqs.contains(&id)
            && !self.prefill_runs.contains_key(&id)
            && !self.decoder.pending_tree_commit_owns(id)
            && !self.ssd_kv_owner.is_some_and(|(s, _)| s == id)
    }

    fn evictable_idle_victims_lru(&self, keep_seq: SeqId) -> Vec<SeqId> {
        let mut victims: Vec<SeqId> = self
            .rows
            .keys()
            .copied()
            .filter(|&id| self.is_evictable_idle_victim(id, keep_seq))
            .collect();
        victims.sort_by_key(|id| (self.row_last_used.get(id).copied().unwrap_or(0), *id));
        if let Some(active) = self
            .active_seq
            .filter(|&id| self.is_evictable_idle_victim(id, keep_seq))
            && !victims.contains(&active)
        {
            victims.push(active);
        }
        victims
    }

    fn evictable_idle_victim(&self, keep_seq: SeqId) -> Option<SeqId> {
        self.evictable_idle_victims_lru(keep_seq).into_iter().next()
    }

    /// Evict a single idle victim row + live KV table while preserving all
    /// published `prefix_states`, cached KV prefix blocks, and history-only
    /// scheduler owner entries. Records `victim` in `evicted_barrier_seqs`
    /// only when `record_barrier_eviction` is `true` so scheduled-mode
    /// `state_room` eviction never grows `evicted_barrier_seqs` unboundedly
    /// while explicit barrier / `evict_excess_idle_rows` cleanup stays exact.
    /// Returns `false` if `release_request_for` fails so callers never spin on
    /// an unreleasable `live_seq_ids()` entry.
    fn evict_idle_row(&mut self, victim: SeqId, record_barrier_eviction: bool) -> bool {
        let had_table = self
            .decoder
            .paged
            .as_ref()
            .is_some_and(|adapter| adapter.block_table_for(victim).is_some());
        if had_table {
            // Confirm any open in-place-GDN MTP wave via checked GPU sync
            // BEFORE `drain_paged_writes_before_release` runs unchecked
            // `Stream::synchronize()` (which would consume Metal's one-shot
            // error before a surviving peer commits).
            self.sync_open_mtp_wave_before_drain(
                "qwen4::mtp::evict_idle_row_eval",
                "qwen4::mtp::evict_idle_row_sync",
            );
            self.sync_open_metal_multi_lane_tree_before_drain(
                "qwen4::multi_lane_tree_metal::evict_idle_row_sync",
            );
            // If a live peer owns a deferred Metal tree commit, synchronously
            // evaluate and check GPU errors BEFORE `drain_paged_writes_before_release`
            // runs unchecked `Stream::synchronize()` (which would swallow a Metal
            // execution error). Same eval-and-quarantine pattern as
            // `release_scheduled_cache`.
            if self.decoder.pending_tree_commit_only_owner(victim) {
                if self
                    .decoder
                    .flush_pending_tree_commit("qwen4::decoder::evict_idle_row")
                    .is_err()
                {
                    crate::array::synchronize();
                    self.discard_unverified_device_draft_windows_after_gpu_failure(None);
                }
                self.decoder.discard_pending_tree_commit();
            } else if self.decoder.has_pending_tree_commit() {
                let owners = self.decoder.pending_tree_commit_owners().to_vec();
                if let Err(err) = self
                    .decoder
                    .eval_pending_tree_commit("qwen4::decoder::evict_idle_row")
                {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp::prefix",
                        victim,
                        owners = ?owners,
                        error = %err,
                        "live owner's pending Metal tree commit failed during idle row eviction; quarantining surviving owners and continuing eviction"
                    );
                    crate::array::synchronize();
                    self.discard_unverified_device_draft_windows_after_gpu_failure(None);
                    self.decoder.discard_pending_tree_commit();
                    for owner_seq in owners {
                        if owner_seq != victim {
                            self.decoder
                                .mark_tree_commit_failed(owner_seq, err.reason.clone());
                        }
                    }
                }
            }
        }
        let victim_tree_ok = self.decoder.check_tree_commit_failed(victim).is_ok();
        if let Some(adapter) = &mut self.decoder.paged
            && had_table
        {
            if victim_tree_ok
                && !adapter.is_gpu_sync_faulted()
                && let Some(disk) = self.disk.as_mut()
            {
                disk.close(victim);
                if disk.owes_seq(victim) {
                    let _ = disk.drain_seq_now(victim, adapter);
                }
            }
            drain_paged_writes_before_release(adapter);
            if let Err(err) = adapter.release_request_for(victim) {
                tracing::warn!(
                    "qwen4_exp: could not release idle owner {victim} during eviction: {err}"
                );
                if let Some(keep) = self.active_seq
                    && keep != victim
                    && adapter.block_table_for(keep).is_some()
                    && adapter.active_seq_id() != Some(keep)
                {
                    let _ = adapter.activate_request(keep);
                }
                return false;
            }
            if let Some(keep) = self.active_seq
                && keep != victim
                && adapter.block_table_for(keep).is_some()
                && adapter.active_seq_id() != Some(keep)
            {
                let _ = adapter.activate_request(keep);
            }
        }
        let mut had_ssd_seq = false;
        if self.decoder.ssd_kv.is_some()
            && self.ssd_kv_owner.is_none()
            && !self.open_turns.contains(&victim)
            && self
                .decoder
                .ssd_kv
                .as_ref()
                .is_some_and(|ssd_kv| ssd_kv.has_seq(victim))
        {
            had_ssd_seq = true;
            self.decoder.abort_ssd_kv_prefetch();
            self.decoder.clear_ssd_kv_prefetch_for_seq(victim);
            if self.decoder.active_ssd_seq == Some(victim) {
                self.decoder.active_ssd_seq = None;
            }
            let release_res = if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                ssd_kv
                    .eval_pending_gpu_writes()
                    .and_then(|()| ssd_kv.release_seq(victim))
            } else {
                Ok(())
            };
            if let Err(err) = release_res {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::ssd_kv",
                    victim,
                    error = %err,
                    "qwen4_exp: could not release idle SSD KV owner during eviction"
                );
                if self.ssd_kv_is_poisoned() {
                    let _ = self.recover_poisoned_ssd_kv_pool();
                }
                return false;
            }
            self.prune_orphaned_ssd_kv_slabs();
            self.ssd_kv_no_publish_seqs.remove(&victim);
        }
        let had_row = self.rows.contains_key(&victim)
            || self.active_seq == Some(victim)
            || self.media_specs.contains_key(&victim)
            || self.prefix_states.turns.contains_key(&victim);
        self.release_scheduled_recurrent_for(victim);
        if record_barrier_eviction {
            self.evicted_barrier_seqs.push(victim);
        }
        had_table || had_ssd_seq || had_row
    }

    /// Ensure multi-sequence `SsdKvPool` has a free sequence registry slot for
    /// `seq` (out of `MAX_CONCURRENT_SEQS = 64`), reclaiming an idle finished
    /// owner when the registry is full while preserving all of its sealed
    /// 1,024-token prefix slabs warm in `cached_lru`.
    ///
    /// If all 64 slots are genuinely occupied by live/open turns, returns a
    /// typed capacity error matching `is_paged_allocation_blocked` and
    /// `SsdKvPool::is_slab_exhausted_error` so the scheduler defers and retries
    /// cleanly instead of hard-failing.
    fn ensure_ssd_kv_seq_slot_for(&mut self, seq: SeqId) -> Result<()> {
        if self.ssd_kv_owner.is_some() {
            return Ok(());
        }
        loop {
            let (already_registered, has_room, active_ids) = {
                let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() else {
                    return Ok(());
                };
                if ssd_kv.has_seq(seq) {
                    (true, true, Vec::new())
                } else if ssd_kv.free_seq_slot_count() > 0 {
                    (false, true, Vec::new())
                } else {
                    (false, false, ssd_kv.active_seq_ids())
                }
            };
            if already_registered || has_room {
                return Ok(());
            }
            let victim = active_ids
                .into_iter()
                .filter(|&id| self.is_evictable_idle_victim(id, seq))
                .min_by_key(|&id| {
                    let has_row =
                        usize::from(self.rows.contains_key(&id) || self.active_seq == Some(id));
                    let last_used = self.row_last_used.get(&id).copied().unwrap_or(0);
                    (has_row, last_used, id)
                });
            let Some(victim) = victim else {
                return Err(Error::from_reason(format!(
                    "qwen4::ssd_kv::seq_slot: {} ({} {})",
                    super::ssd_kv::SSD_KV_SLAB_EXHAUSTED_MSG,
                    super::ssd_kv::SSD_KV_SEQ_SLOT_EXHAUSTED_MSG,
                    super::ssd_kv::MAX_CONCURRENT_SEQS,
                )));
            };
            if !self.evict_idle_row(victim, false) {
                if self.decoder.ssd_kv.is_none() {
                    return Err(Error::from_reason(
                        "qwen4::ssd_kv::seq_slot: SsdKvPool became unavailable while reclaiming idle sequence slot",
                    ));
                }
                return Err(Error::from_reason(format!(
                    "qwen4::ssd_kv::seq_slot: {} ({} {}, could not release idle owner {victim})",
                    super::ssd_kv::SSD_KV_SLAB_EXHAUSTED_MSG,
                    super::ssd_kv::SSD_KV_SEQ_SLOT_EXHAUSTED_MSG,
                    super::ssd_kv::MAX_CONCURRENT_SEQS,
                )));
            }
        }
    }

    /// Inside an exclusive chat barrier, ensure `keep_seq` has enough free or
    /// evictable KV blocks (accounting for `held_blocks`) to cover
    /// `target_tokens` BEFORE `continue_turn`, `record_tokens`, or
    /// `reserve_rows` can fail and drop `keep_seq`'s live block table.
    /// Zero hot-path overhead when `needed == 0` (31/32 decode tokens).
    /// Never evicts idle peers for an oversize or host-headroom-unfulfillable
    /// request.
    pub(super) fn ensure_barrier_kv_headroom(
        &mut self,
        keep_seq: SeqId,
        target_tokens: usize,
    ) -> Result<()> {
        self.ensure_barrier_kv_headroom_checked(keep_seq, target_tokens)
            .map_err(|(err, _)| err)
    }

    fn ensure_barrier_kv_headroom_checked(
        &mut self,
        keep_seq: SeqId,
        target_tokens: usize,
    ) -> std::result::Result<(), (Error, bool)> {
        self.ensure_kv_pool_restored().map_err(|err| (err, false))?;
        if self.decoder.ssd_kv.is_some() {
            return Ok(());
        }
        if !self.in_chat_barrier || self.decoder.paged.is_none() {
            return Ok(());
        }
        let max_tokens = self.effective_context_limit();
        if target_tokens > max_tokens {
            return Ok(());
        }
        if self.ssd_kv_plan.is_some()
            && target_tokens > self.physical_context_limit()
            && self.open_turns.iter().all(|&id| id == keep_seq)
        {
            let salt = self
                .decoder
                .paged
                .as_ref()
                .and_then(|adapter| adapter.request_cache_salt_for(keep_seq))
                .or_else(|| self.pending_turn_salt.get())
                .unwrap_or(0);
            self.activate_ssd_kv_checked(keep_seq, salt, true)?;
            return Ok(());
        }
        let mut prev_shortfall = None;
        let mut unfulfillable = false;
        loop {
            let required = {
                let adapter = self.decoder.paged.as_ref().ok_or_else(|| {
                    (
                        Error::from_reason("Qwen4 barrier KV check has no paged cache"),
                        false,
                    )
                })?;
                let have = adapter
                    .block_table_for(keep_seq)
                    .map_or(0, |table| table.num_blocks() as u32);
                let total = u32::try_from(target_tokens)
                    .unwrap_or(u32::MAX)
                    .div_ceil(adapter.block_size().max(1));
                let needed = total.saturating_sub(have);
                if needed == 0 {
                    break;
                }
                needed.saturating_add(adapter.held_blocks())
            };
            self.reclaim_prefix_states_for_pool_growth(required);
            let step = {
                let adapter = self.decoder.paged.as_mut().ok_or_else(|| {
                    (
                        Error::from_reason("Qwen4 barrier KV check has no paged cache"),
                        false,
                    )
                })?;
                let victims = collect_idle_kv_victims_lru(
                    adapter,
                    &self.rows,
                    &self.row_last_used,
                    &self.open_turns,
                    self.active_seq,
                    keep_seq,
                );
                plan_barrier_kv_step(adapter, &victims, required, &mut prev_shortfall)
            };
            match step {
                BarrierHeadroom::Ready => break,
                BarrierHeadroom::Unfulfillable => {
                    unfulfillable = true;
                    break;
                }
                BarrierHeadroom::Evict(victim) => {
                    if !self.evict_idle_row(victim, true) {
                        break;
                    }
                    if let Some(adapter) = self.decoder.paged.as_mut()
                        && adapter.block_table_for(keep_seq).is_some()
                    {
                        adapter
                            .activate_request(keep_seq)
                            .map_err(|err| (Error::from_reason(err), false))?;
                    }
                }
            }
        }
        if unfulfillable
            && self.ssd_kv_plan.is_some()
            && self.decoder.paged.is_some()
            && self.open_turns.iter().all(|&id| id == keep_seq)
        {
            let salt = self
                .decoder
                .paged
                .as_ref()
                .and_then(|adapter| adapter.request_cache_salt_for(keep_seq))
                .or_else(|| self.pending_turn_salt.get())
                .unwrap_or(0);
            self.activate_ssd_kv_checked(keep_seq, salt, true)?;
            return Ok(());
        }
        if let Some(adapter) = self.decoder.paged.as_mut()
            && adapter.block_table_for(keep_seq).is_some()
            && adapter.active_seq_id() != Some(keep_seq)
        {
            adapter
                .activate_request(keep_seq)
                .map_err(|err| (Error::from_reason(err), false))?;
        }
        Ok(())
    }

    /// Fast hot-path entry for active-sequence barrier decode / speculative
    /// admission: returns immediately outside a chat barrier or whenever the
    /// current block table already covers `history.len() + extra_tokens`.
    pub(super) fn ensure_barrier_kv_headroom_for_active(
        &mut self,
        extra_tokens: usize,
    ) -> Result<()> {
        if self.paged_restore_pending {
            self.ensure_kv_pool_restored()?;
        }
        if self.decoder.ssd_kv.is_some() || !self.in_chat_barrier || self.decoder.paged.is_none() {
            return Ok(());
        }
        let seq = self.active_seq.unwrap_or(0);
        let target = self.decoder.history.len().saturating_add(extra_tokens);
        self.ensure_barrier_kv_headroom(seq, target)
    }

    /// Handle a failed KV allocation inside `prime_prefix_state`. Returns
    /// `true` iff `self.in_chat_barrier`, `err` is a genuine KV capacity
    /// refusal, and either the dynamic pool grew or an idle peer was evicted
    /// (so the caller should retry).
    fn handle_barrier_kv_refusal(
        &mut self,
        seq: SeqId,
        prompt_tokens: usize,
        err: &str,
        prev_shortfall: &mut Option<u32>,
        retried_ready: &mut bool,
    ) -> bool {
        if !self.in_chat_barrier {
            return false;
        }
        let refusal = self
            .decoder
            .paged
            .as_ref()
            .and_then(|adapter| adapter.take_block_refusal());
        let is_kv_refusal = refusal.is_some()
            || (err.contains("context_length_exceeded") && err.contains("could not reserve"));
        if !is_kv_refusal {
            return false;
        }
        let required = {
            let Some(adapter) = self.decoder.paged.as_ref() else {
                return false;
            };
            let needed = refusal.map_or_else(
                || {
                    u32::try_from(prompt_tokens)
                        .unwrap_or(u32::MAX)
                        .div_ceil(adapter.block_size().max(1))
                },
                |r| r.additional,
            );
            needed.saturating_add(adapter.held_blocks())
        };
        self.reclaim_prefix_states_for_pool_growth(required);
        let (step, before_blocks, after_blocks) = {
            let Some(adapter) = self.decoder.paged.as_mut() else {
                return false;
            };
            let before_blocks = adapter.block_telemetry().map_or(0, |t| t.total_blocks);
            let victims = collect_idle_kv_victims_lru(
                adapter,
                &self.rows,
                &self.row_last_used,
                &self.open_turns,
                self.active_seq,
                seq,
            );
            let step = plan_barrier_kv_step(adapter, &victims, required, prev_shortfall);
            let after_blocks = adapter.block_telemetry().map_or(0, |t| t.total_blocks);
            (step, before_blocks, after_blocks)
        };
        match step {
            BarrierHeadroom::Ready => {
                if after_blocks > before_blocks {
                    *retried_ready = false;
                    return true;
                }
                if !*retried_ready {
                    *retried_ready = true;
                    return true;
                }
                false
            }
            BarrierHeadroom::Evict(victim) => {
                if !self.evict_idle_row(victim, true) {
                    return false;
                }
                *retried_ready = false;
                true
            }
            BarrierHeadroom::Unfulfillable => false,
        }
    }

    /// Evict a previously planned set of idle victims and restore `keep_seq`
    /// as the active paged sequence when `keep_seq` is active.
    fn evict_planned_idle_rows(&mut self, keep_seq: SeqId, victims: &[SeqId]) {
        if victims.is_empty() {
            return;
        }
        let record_barrier = self.in_chat_barrier;
        for &victim in victims {
            let _ = self.evict_idle_row(victim, record_barrier);
        }
        if self.active_seq == Some(keep_seq) {
            let _ = self.activate_paged_seq(keep_seq);
        }
    }

    /// Activate `seq` for an exclusive barrier turn. When `rows + active_seq`
    /// is at capacity, verify that at least one evictable idle victim exists
    /// (`!open_turns.contains(id)`) without evicting it yet; actual eviction is
    /// deferred until `prime_prefix_state`/`prefill` so rejected commands
    /// (invalid media, unknown-owner continuations, cancelled turns) never
    /// destroy an unrelated live session.
    pub fn activate_exclusive_seq(&mut self, seq: SeqId) -> Result<()> {
        if !self.has_scheduled_recurrent(seq)
            && self.rows.len() + usize::from(self.active_seq.is_some()) >= self.scheduler_capacity()
            && self.evictable_idle_victim(seq).is_none()
        {
            return Err(Error::from_reason(
                "Qwen4 exclusive owner capacity reached; releaseCacheOwner or resetCaches before adding another image session",
            ));
        }
        self.activate_paged_seq(seq)
    }

    /// Evict least-recently-used idle rows (`id != keep_seq && !open_turns`)
    /// until `rows + active_seq` fits within `scheduler_capacity()`, preserving
    /// their published prefix states and history-only scheduler owner records.
    pub fn evict_excess_idle_rows(&mut self, keep_seq: SeqId) -> Result<()> {
        let cap = self.scheduler_capacity();
        while self.rows.len() + usize::from(self.active_seq.is_some()) > cap {
            let Some(victim) = self.evictable_idle_victim(keep_seq) else {
                return Err(Error::from_reason(
                    "Qwen4 exclusive owner capacity reached; releaseCacheOwner or resetCaches before adding another image session",
                ));
            };
            if !self.evict_idle_row(victim, true) {
                return Err(Error::from_reason(
                    "Qwen4 exclusive owner capacity reached; releaseCacheOwner or resetCaches before adding another image session",
                ));
            }
        }
        Ok(())
    }

    fn seq_holds_prefill_ckpt(&self, seq: SeqId) -> bool {
        self.prefix_states
            .turns
            .get(&seq)
            .is_some_and(prefix_state::Turn::has_pending_interior_point)
            || self
                .prefill_runs
                .get(&seq)
                .is_some_and(|run| run.prefill_ckpt.is_some())
            || (self.active_seq == Some(seq) && self.decoder.has_prefill_ckpt())
    }

    fn prefill_ckpt_held_bytes_excluding(&self, excluded: &[SeqId]) -> u64 {
        let mut count = 0usize;
        for (&seq, turn) in &self.prefix_states.turns {
            if turn.has_pending_interior_point() && !excluded.contains(&seq) {
                count += 1;
            }
        }
        for (&seq, run) in &self.prefill_runs {
            if run.prefill_ckpt.is_some()
                && !excluded.contains(&seq)
                && !self
                    .prefix_states
                    .turns
                    .get(&seq)
                    .is_some_and(prefix_state::Turn::has_pending_interior_point)
            {
                count += 1;
            }
        }
        if self.decoder.has_prefill_ckpt() {
            match self.active_seq {
                Some(seq) => {
                    if !excluded.contains(&seq)
                        && !self
                            .prefix_states
                            .turns
                            .get(&seq)
                            .is_some_and(prefix_state::Turn::has_pending_interior_point)
                        && !self
                            .prefill_runs
                            .get(&seq)
                            .is_some_and(|run| run.prefill_ckpt.is_some())
                    {
                        count += 1;
                    }
                }
                None => count += 1,
            }
        }
        count as u64 * super::memory::row_state_bytes(&self.decoder.config)
    }

    /// Bytes held or reserved by single-pass `prefill_ckpt` recurrent frontiers
    /// (planned turns with a pending interior checkpoint, paused
    /// `ResumablePrefill::prefill_ckpt`, and an active in-flight
    /// `decoder.prefill_ckpt`, counted once per distinct sequence).
    pub fn prefill_ckpt_held_bytes(&self) -> u64 {
        self.prefill_ckpt_held_bytes_excluding(&[])
    }

    /// Whether the scheduler state budget has headroom for `seq`'s single-pass
    /// `prefill_ckpt` frontier (without double-charging `seq` when it already
    /// holds a planned or live `prefill_ckpt` reservation).
    pub(super) fn has_prefill_ckpt_headroom_for(&self, seq: SeqId) -> bool {
        self.scheduled_state_capacity().is_none_or(|cap| {
            let extra = if self.seq_holds_prefill_ckpt(seq) {
                0
            } else {
                super::memory::row_state_bytes(&self.decoder.config)
            };
            cap.held.saturating_add(extra) <= cap.budget
        })
    }

    /// Exact projected `state_room` after evicting `excluded` idle rows
    /// (without mutating `self.rows`, `self.mtp`, or `self.draft`).
    pub fn projected_state_room_excluding(&self, excluded: &[SeqId]) -> u64 {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(room) = self.prefix_states.room_override {
            return room;
        }
        let c = &self.decoder.config;
        let removed_rows = excluded
            .iter()
            .filter(|id| self.rows.contains_key(id) || self.active_seq == Some(**id))
            .count();
        let remaining_rows =
            (self.rows.len() + usize::from(self.active_seq.is_some())).saturating_sub(removed_rows);
        let removed_mtp: u64 = excluded
            .iter()
            .map(|&id| self.mtp.owner_held_bytes(c, id))
            .sum();
        let held = remaining_rows as u64 * super::memory::row_state_bytes(c)
            + self.mtp.held_bytes(c).saturating_sub(removed_mtp)
            + self.reserved_draft_lane_bytes()
            + self.extra_draft_state_bytes_excluding(excluded)
            + self.prefill_ckpt_held_bytes_excluding(excluded)
            + self
                .prefix_states
                .live_draft_windows_bytes_excluding(excluded);
        super::memory::live_state_room(
            self.memory_plan.dynamic_budget_bytes,
            super::memory::prefill_scratch(
                c,
                self.decoder.prefill_chunk_size,
                self.decoder.context_window,
            ),
            &self.pool_charge(),
            held,
        )
    }

    /// Read-only planner: find the minimal LRU idle non-media parked rows and
    /// `prefix_states` RAM victims needed to fit `need` bytes inside both
    /// `state_room()` and the caller's live-headroom predicate `fits_live`.
    /// Prefers lossless plans (zero non-durable RAM prefix state drops) by
    /// evicting idle text rows before sacrificing non-durable RAM prefix
    /// states, and falls back to the direct RAM-only plan when an idle-row plan
    /// fails live headroom (since idle rows are never speculatively credited
    /// against `state_fits_live_for_store`) while the RAM-only plan passes.
    /// Never evicts parked image/media rows opportunistically. Pre-checks
    /// attainability across ALL eligible idle peers before selecting any victim
    /// so an unattainable capture never evicts a single peer row. Mutates
    /// nothing.
    fn plan_state_room_with_live(
        &self,
        keep_seq: SeqId,
        need: u64,
        retiring_id: Option<EntryId>,
        mut fits_live: impl FnMut(&[EntryId], u64) -> bool,
    ) -> StateRoomPlan {
        let is_durable = |entry: &crate::disk_tier::store::Entry<prefix_state::Cell>| {
            self.entry_durable_intact(entry)
        };
        let all_durable = |states: &[EntryId]| {
            states.iter().all(|&id| {
                retiring_id == Some(id) || self.prefix_states.store.get(id).is_some_and(is_durable)
            })
        };

        let direct = self
            .prefix_states
            .room_for_with(self.state_room(), need, &is_durable);
        let direct_all_durable = direct
            .as_ref()
            .is_some_and(|(states, _)| all_durable(states));
        if let Some((ref states, freed)) = direct
            && direct_all_durable
        {
            return if fits_live(states, freed) {
                StateRoomPlan::Ready {
                    idle_victims: Vec::new(),
                    victims: states.clone(),
                    freed,
                }
            } else {
                StateRoomPlan::RefusedLive
            };
        }

        let finish_direct = |direct: Option<(Vec<EntryId>, u64)>,
                             fits_live: &mut dyn FnMut(&[EntryId], u64) -> bool|
         -> StateRoomPlan {
            match direct {
                Some((states, freed)) => {
                    if fits_live(&states, freed) {
                        StateRoomPlan::Ready {
                            idle_victims: Vec::new(),
                            victims: states,
                            freed,
                        }
                    } else {
                        StateRoomPlan::RefusedLive
                    }
                }
                None => StateRoomPlan::RefusedRoom,
            }
        };

        #[cfg(any(test, feature = "test-hooks"))]
        if self.prefix_states.room_override.is_some() {
            return finish_direct(direct, &mut fits_live);
        }
        // Exclude parked image/media rows from opportunistic `state_room`
        // reclaim so follow-up text turns never lose their live row / KV table
        // without resending images (`evict_excess_idle_rows` enforces hard
        // owner-capacity bounds separately).
        let candidates: Vec<SeqId> = self
            .evictable_idle_victims_lru(keep_seq)
            .into_iter()
            .filter(|&id| !self.seq_has_media(id))
            .collect();
        if candidates.is_empty() {
            return finish_direct(direct, &mut fits_live);
        }

        // Pre-check across ALL eligible idle peers so we only scan prefixes
        // when reclaiming idle rows can achieve a lossless fit (or make an
        // otherwise unattainable capture fit).
        let max_room = self.projected_state_room_excluding(&candidates);
        let max_fit = self
            .prefix_states
            .room_for_with(max_room, need, &is_durable);
        let max_all_durable = max_fit
            .as_ref()
            .is_some_and(|(states, _)| all_durable(states));
        let mut lossless_count = None;
        if max_all_durable {
            for count in 1..=candidates.len() {
                let slice = &candidates[..count];
                let room = self.projected_state_room_excluding(slice);
                if let Some((states, freed)) =
                    self.prefix_states.room_for_with(room, need, &is_durable)
                    && all_durable(&states)
                {
                    if fits_live(&states, freed) {
                        return StateRoomPlan::Ready {
                            idle_victims: slice.to_vec(),
                            victims: states,
                            freed,
                        };
                    }
                    // Further idle-row eviction can only raise `room` and
                    // lower `freed` (never improving live headroom), so stop
                    // scanning lossless idle prefixes and fall back below.
                    lossless_count = Some(count);
                    break;
                }
            }
        }

        // No live-fitting lossless idle plan: take the direct RAM-only plan
        // when it fits both room and live headroom, or refuse live without
        // evicting idle rows (a lossy idle+RAM plan frees <= `direct`'s RAM).
        if direct.is_some() {
            return finish_direct(direct, &mut fits_live);
        }

        // Direct plan did not fit `state_room()`: scan the minimal idle-row
        // prefix that makes `state_room()` attainable and check live headroom
        // using only its actual `ram_freed`.
        if max_fit.is_some() {
            let limit = lossless_count.map_or(candidates.len(), |c| c - 1);
            for count in 1..=limit {
                let slice = &candidates[..count];
                let room = self.projected_state_room_excluding(slice);
                if let Some((states, freed)) =
                    self.prefix_states.room_for_with(room, need, &is_durable)
                {
                    return if fits_live(&states, freed) {
                        StateRoomPlan::Ready {
                            idle_victims: slice.to_vec(),
                            victims: states,
                            freed,
                        }
                    } else {
                        StateRoomPlan::RefusedLive
                    };
                }
            }
            return StateRoomPlan::RefusedLive;
        }

        StateRoomPlan::RefusedRoom
    }

    /// Read-only planner: find the minimal LRU idle non-media parked rows and
    /// `prefix_states` RAM victims needed to fit `need` bytes inside
    /// `state_room()`. Prefers lossless plans (zero non-durable RAM prefix
    /// state drops) by evicting idle text rows before sacrificing non-durable
    /// RAM prefix states, while skipping parked image/media rows. Pre-checks
    /// attainability across ALL eligible idle peers before selecting any victim
    /// so an unattainable capture never evicts a single peer row. Mutates
    /// nothing.
    pub fn plan_state_room_victims(
        &self,
        keep_seq: SeqId,
        need: u64,
    ) -> Option<(Vec<SeqId>, Vec<EntryId>, u64)> {
        match self.plan_state_room_with_live(keep_seq, need, None, |_, _| true) {
            StateRoomPlan::Ready {
                idle_victims,
                victims,
                freed,
            } => Some((idle_victims, victims, freed)),
            StateRoomPlan::RefusedRoom | StateRoomPlan::RefusedLive => None,
        }
    }

    /// The pool's share of the dynamic budget at `total_blocks` blocks.
    fn pool_charge_for_blocks(&self, total_blocks: u32) -> super::memory::PoolCharge {
        if self.decoder.paged.is_none()
            && let Some(ssd_kv) = self.decoder.ssd_kv.as_ref()
        {
            let ssd_bytes = ssd_kv
                .allocated_bytes()
                .saturating_add(ssd_kv.scale_sidecar_bytes());
            return super::memory::PoolCharge {
                total_blocks: 1,
                max_blocks: 1,
                physical_block_bytes: ssd_bytes,
                growth_copy_bytes: 0,
            };
        }
        let c = &self.decoder.config;
        let (max_blocks, physical) = self
            .decoder
            .paged
            .as_ref()
            .and_then(|p| {
                Some((
                    p.block_telemetry().ok()?.max_total_blocks,
                    p.bytes_per_block().ok()?,
                ))
            })
            .unwrap_or_default();
        Self::build_pool_charge(c, total_blocks, max_blocks, physical)
    }

    /// The pool's share of the dynamic budget now.
    fn pool_charge(&self) -> super::memory::PoolCharge {
        if self.decoder.paged.is_none()
            && let Some(ssd_kv) = self.decoder.ssd_kv.as_ref()
        {
            let ssd_bytes = ssd_kv
                .allocated_bytes()
                .saturating_add(ssd_kv.scale_sidecar_bytes());
            return super::memory::PoolCharge {
                total_blocks: 1,
                max_blocks: 1,
                physical_block_bytes: ssd_bytes,
                growth_copy_bytes: 0,
            };
        }
        let c = &self.decoder.config;
        let (telemetry, physical) = self
            .decoder
            .paged
            .as_ref()
            .and_then(|p| Some((p.block_telemetry().ok()?, p.bytes_per_block().ok()?)))
            .unwrap_or_default();
        Self::build_pool_charge(
            c,
            telemetry.total_blocks,
            telemetry.max_total_blocks,
            physical,
        )
    }

    fn build_pool_charge(
        c: &super::config::Config,
        total_blocks: u32,
        max_total_blocks: u32,
        physical_block_bytes: u64,
    ) -> super::memory::PoolCharge {
        let total_blocks = u64::from(total_blocks);
        super::memory::PoolCharge {
            total_blocks,
            max_blocks: u64::from(max_total_blocks),
            physical_block_bytes,
            growth_copy_bytes: total_blocks.saturating_mul(physical_block_bytes)
                / (super::load_plan::full_attention_layers(c) as u64).max(1),
        }
    }

    fn scheduled_state_budget_for_pool(&self, pool: &super::memory::PoolCharge) -> u64 {
        let c = &self.decoder.config;
        super::memory::scheduled_state_budget(
            self.memory_plan.dynamic_budget_bytes,
            super::memory::prefill_scratch(
                c,
                self.decoder.prefill_chunk_size,
                self.decoder.context_window,
            ),
            pool,
        )
        .saturating_sub(self.reserved_draft_lane_bytes())
    }

    pub(super) fn saved_history_slice(&self) -> &[u32] {
        match &self.saved_history {
            super::SavedHistory::DecoderPrefix(len) => {
                let n = (*len).min(self.decoder.history.len());
                &self.decoder.history[..n]
            }
            super::SavedHistory::ParkedSeq { seq, len } => self
                .rows
                .get(seq)
                .map(|state| {
                    let h = state.history();
                    &h[..(*len).min(h.len())]
                })
                .unwrap_or(&[]),
            super::SavedHistory::Override(v) => v.as_slice(),
        }
    }

    pub(super) fn clear_saved_history(&mut self) {
        self.saved_history = super::SavedHistory::DecoderPrefix(0);
    }

    pub(super) fn sync_saved_history_from_decoder(&mut self) {
        self.saved_history = super::SavedHistory::DecoderPrefix(self.decoder.history.len());
    }

    pub(super) fn invalidate_parked_saved_history(&mut self, seq: SeqId) {
        if matches!(
            self.saved_history,
            super::SavedHistory::ParkedSeq { seq: s, .. } if s == seq
        ) {
            self.clear_saved_history();
        }
    }

    pub fn take_active_state(&mut self, seq: SeqId) -> super::decoder::DecoderState {
        self.active_seq = None;
        if let super::SavedHistory::DecoderPrefix(len) = self.saved_history {
            let clamped = len.min(self.decoder.history.len());
            self.saved_history = if clamped == 0 {
                super::SavedHistory::DecoderPrefix(0)
            } else {
                super::SavedHistory::ParkedSeq { seq, len: clamped }
            };
        }
        self.decoder.take_state()
    }
    fn park_row(&mut self) -> Result<()> {
        if let Some(seq) = self.active_seq {
            // If flushing the outgoing sequence's deferred Metal tree commit
            // fails, quarantine ONLY its owner by `SeqId`, sync & discard the
            // failed buffers/pool writes so dirty handles never leak, and allow
            // parking to proceed so switching to a healthy peer never blames
            // that peer for the outgoing owner's failure.
            let owners = self.decoder.pending_tree_commit_owners().to_vec();
            if let Err(err) = self
                .decoder
                .flush_pending_tree_commit("qwen4::decoder::park_row")
            {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    owners = ?owners,
                    error = %err,
                    "deferred Metal tree commit flush failed while parking sequence; quarantining owners and discarding failed writes"
                );
                crate::array::synchronize();
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
                self.decoder.discard_pending_tree_commit();
                if owners.is_empty() {
                    self.decoder.mark_tree_commit_failed(seq, err.reason);
                } else {
                    for owner in owners {
                        self.decoder
                            .mark_tree_commit_failed(owner, err.reason.clone());
                    }
                }
            }
            self.drain_active_taps_to_lane(seq);
            let state = self.take_active_state(seq);
            self.rows.insert(seq, state);
        }
        Ok(())
    }
    fn activate_row(&mut self, seq: SeqId) -> Result<()> {
        let switched = self.active_seq != Some(seq);
        if switched {
            self.park_row()?;
            let pending_owners = self.decoder.pending_tree_commit_owners().to_vec();
            if let Err(err) = self
                .decoder
                .flush_pending_tree_commit("qwen4::decoder::activate_row")
            {
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
                if !pending_owners.is_empty() && !pending_owners.contains(&seq) {
                    crate::array::synchronize();
                    self.decoder.discard_pending_tree_commit();
                    for owner in pending_owners {
                        self.decoder
                            .mark_tree_commit_failed(owner, err.reason.clone());
                    }
                } else {
                    if pending_owners.contains(&seq) {
                        crate::array::synchronize();
                        self.decoder.discard_pending_tree_commit();
                        for owner in pending_owners {
                            if owner != seq {
                                self.decoder
                                    .mark_tree_commit_failed(owner, err.reason.clone());
                            }
                        }
                    }
                    return Err(err);
                }
            }
            if let Some(state) = self.rows.remove(&seq) {
                self.decoder.restore_state(state);
            }
            self.active_seq = Some(seq);
        }
        self.row_access_seq = self.row_access_seq.wrapping_add(1);
        self.row_last_used.insert(seq, self.row_access_seq);
        self.prefix_states.clear_row_idle(seq);
        self.sync_saved_history_from_decoder();
        Ok(())
    }

    /// Synchronously confirm any unconfirmed Metal tree commit via checked GPU
    /// stream sync before entering peer prefill, AR decode, or `decoder.reset()`.
    ///
    /// On failure, ALL owners of that commit are quarantined and pending commit
    /// state is cleared. Propagates the error ONLY when `caller_seq` itself
    /// owned the failed commit (or when ownership was unknown); unrelated
    /// healthy peers continue unaffected.
    pub(super) fn confirm_pending_tree_commit_for_peer(
        &mut self,
        caller_seq: Option<SeqId>,
        ctx: &str,
    ) -> Result<()> {
        let _ = self.confirm_pending_tree_commit_for_peer_inner(caller_seq, ctx, false)?;
        Ok(())
    }

    /// Active-stream variant of [`Self::confirm_pending_tree_commit_for_peer`]
    /// for hot single-stream Metal decode transitions (`Multi -> Solo`).
    /// Returns `Ok(true)` when no commit was pending or confirmation succeeded,
    /// `Ok(false)` when a peer-only commit failed and was quarantined without
    /// affecting `caller_seq`, and `Err` when `caller_seq` owned the fault.
    pub(super) fn confirm_pending_tree_commit_for_peer_active_stream(
        &mut self,
        caller_seq: Option<SeqId>,
        ctx: &str,
    ) -> Result<bool> {
        self.confirm_pending_tree_commit_for_peer_inner(caller_seq, ctx, true)
    }

    fn confirm_pending_tree_commit_for_peer_inner(
        &mut self,
        caller_seq: Option<SeqId>,
        ctx: &str,
        active_stream_only: bool,
    ) -> Result<bool> {
        if !self.decoder.has_pending_tree_commit() {
            return Ok(true);
        }
        let owners = self.decoder.pending_tree_commit_owners().to_vec();
        let fallback = caller_seq.or(self.active_seq).unwrap_or(0);
        let res = if active_stream_only {
            self.decoder
                .eval_and_quarantine_pending_tree_commit_active_stream(fallback, ctx)
        } else {
            self.decoder
                .eval_and_quarantine_pending_tree_commit(fallback, ctx)
        };
        if let Err(err) = res {
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(Stream::default(
                    crate::accelerator::default_stream_device(),
                ));
            if !active_stream_only {
                self.prefix_states
                    .discard_unverified_device_draft_windows_for_stream(Stream::generation());
            }
            if let Some(seq) = caller_seq {
                if owners.is_empty() || owners.contains(&seq) {
                    return Err(err);
                }
                return Ok(false);
            }
            return Err(err);
        }
        Ok(true)
    }

    /// Confirm any unconfirmed Metal tree commit (and quarantine affected
    /// owners on failure) BEFORE `self.decoder.reset()` wipes
    /// `pending_tree_commit_seqs`.
    pub(super) fn reset_decoder_preserving_peer_commit_quarantine(
        &mut self,
        caller_seq: Option<SeqId>,
        ctx: &str,
    ) {
        let _ = self.confirm_pending_tree_commit_for_peer(caller_seq, ctx);
        self.decoder.reset();
    }
}
/// Policy for draining SSD write-behind when closing a prefix turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClosePrefixStepMode {
    /// Run a full synchronous `PrefixDisk::step_now` pass (Metal, shutdown
    /// flush, non-fast CUDA, and unit tests).
    StepNow,
    /// Run `PrefixDisk::step_closed_bounded(max_blocks)` on live CUDA fast mode
    /// (`32` blocks when sibling turns remain active, `256` when idle) so a
    /// closing turn never stalls active peers with an unbounded D2H drain.
    StepClosedBounded(usize),
    /// Defer closed-cursor D2H capture while sibling turns are active AND peer
    /// SSD reads hold `has_read_waiters()`, draining completed landings only.
    DeferPollLandings,
}

#[inline]
pub(super) fn select_close_prefix_step_mode(
    live_cuda_fast: bool,
    closing: bool,
    siblings_active: bool,
    has_read_waiters: bool,
) -> ClosePrefixStepMode {
    if !live_cuda_fast || closing {
        return ClosePrefixStepMode::StepNow;
    }
    if siblings_active {
        if has_read_waiters {
            ClosePrefixStepMode::DeferPollLandings
        } else {
            ClosePrefixStepMode::StepClosedBounded(32)
        }
    } else {
        ClosePrefixStepMode::StepClosedBounded(256)
    }
}

/// Policy for active-turn SSD ticks on live CUDA fast mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ActiveCudaDiskTickMode {
    /// Advance closed owing cursors by at most `max_blocks` blocks (while also
    /// draining completed landings and running `judge_owed` / `due_points`),
    /// leaving open active sibling cursors untouched.
    StepClosedBounded(usize),
    /// Non-blocking landing poll only (used for `Tick::Poll`, between
    /// closed-cursor cadence windows, or while peer SSD reads hold
    /// `has_read_waiters()`).
    PollLandings,
}

#[inline]
pub(super) fn select_active_cuda_disk_tick_mode(
    full_tick: bool,
    closed_step_due: bool,
    has_read_waiters: bool,
) -> ActiveCudaDiskTickMode {
    if full_tick && closed_step_due && !has_read_waiters {
        ActiveCudaDiskTickMode::StepClosedBounded(32)
    } else {
        ActiveCudaDiskTickMode::PollLandings
    }
}

impl Inner {
    /// Opens `seq`'s turn of `tokens`: its pass ends, and when it may publish,
    /// its points past `resume`, with the block of the state it resumed from in
    /// use.
    #[allow(clippy::too_many_arguments)]
    fn open_prefix_turn(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        passes: prefix_state::PassPlan,
        precomputed_chain: Option<Vec<u64>>,
        salt: u64,
        resume: usize,
        resumed: Option<u64>,
        publish: bool,
        is_media: bool,
    ) {
        let grid = self.decoder.prefill_slice_size();
        let states = &mut self.prefix_states;
        let prefix_state::PassPlan {
            cuts,
            anchors,
            ssd_tip_anchor,
            ends,
            mut keys,
            single_pass_ckpt,
        } = passes;
        let points = if publish {
            let replay = prefix_state::replay_row(&cuts, &ends, tokens.len());
            let mut pts = prefix_state::plan_points_with_anchors(
                resume,
                replay,
                &ends,
                grid,
                states.interval,
                &anchors,
            );
            if let Some(tip) = ssd_tip_anchor
                && tip > resume
                && tip < replay
                && tip.is_multiple_of(prefix_state::BLOCK_ROWS)
                && ends.binary_search(&tip).is_ok()
            {
                match pts.binary_search_by_key(&tip, |point| point.row) {
                    Ok(idx) => {
                        if pts[idx].checkpoint {
                            pts[idx].checkpoint = false;
                        }
                    }
                    Err(idx) => pts.insert(
                        idx,
                        prefix_state::Point {
                            row: tip,
                            checkpoint: false,
                            head: false,
                        },
                    ),
                }
            }
            pts
        } else {
            Vec::new()
        };
        if publish && points.is_empty() {
            states.counters.skipped_no_points += 1;
        }
        let last = if publish {
            let deepest_end = ends
                .iter()
                .rev()
                .copied()
                .find(|&end| end < tokens.len() && end.is_multiple_of(prefix_state::BLOCK_ROWS))
                .unwrap_or(0);
            points.last().map_or(0, |point| point.row).max(deepest_end)
        } else {
            0
        };
        let blocks = last / prefix_state::BLOCK_ROWS;
        keys.truncate(blocks);
        let chain = if blocks == 0 || keys.len() < blocks {
            Vec::new()
        } else if let Some(mut precomputed) = precomputed_chain
            && precomputed.len() >= blocks
        {
            precomputed.truncate(blocks);
            #[cfg(debug_assertions)]
            {
                let expected =
                    crate::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes(
                        tokens,
                        last as u32,
                        prefix_state::BLOCK_ROWS as u32,
                        &keys,
                        salt,
                    )
                    .unwrap_or_default();
                debug_assert_eq!(
                    precomputed, expected,
                    "precomputed turn chain must match compute_paged_prefix_block_hashes"
                );
            }
            precomputed
        } else {
            crate::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes(
                tokens,
                last as u32,
                prefix_state::BLOCK_ROWS as u32,
                &keys,
                salt,
            )
            .unwrap_or_default()
        };
        let uses = resumed.into_iter().collect::<Vec<_>>();
        for &block in &uses {
            states.store.use_state(block);
        }
        states.turns.insert(
            seq,
            prefix_state::Turn {
                salt,
                prompt_len: tokens.len(),
                publish,
                is_media,
                resume,
                last_end: resume,
                ends,
                lineage: tokens[..last].to_vec(),
                canonical: chain.len() == blocks,
                chain,
                keys,
                points,
                dynamic_points: std::collections::HashSet::new(),
                cursor: 0,
                reached_replay: false,
                uses,
                checkpoint: None,
                replay: None,
                single_pass_ckpt,
            },
        );
        if publish
            && let Some(disk) = self.disk.as_mut()
            && let Some(turn) = self.prefix_states.turns.get(&seq)
        {
            disk.start(seq, &turn.lineage, &turn.keys, &turn.chain, salt, grid);
        }
    }

    /// Discard unverified `StoredDraftWindow::Device` snapshots on any GPU
    /// stream whose one-shot error may have been consumed or drained after a
    /// checked sync / pending tree-commit failure.
    fn discard_unverified_device_draft_windows_after_gpu_failure(
        &mut self,
        stream: Option<Stream>,
    ) {
        if let Some(stream) = stream {
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(stream);
        }
        self.prefix_states
            .discard_unverified_device_draft_windows_for_stream(Stream::default(
                crate::accelerator::default_stream_device(),
            ));
        self.prefix_states
            .discard_unverified_device_draft_windows_for_stream(Stream::generation());
        self.telemetry.sync(&self.prefix_states);
    }

    /// Ends `seq`'s turn: the states it used become the newest of their
    /// class, then the disk takes what is due.
    pub(super) fn close_prefix_turn(&mut self, seq: SeqId) {
        self.close_prefix_turn_with_final(seq, None);
    }

    /// Check whether `disk` may synchronously verify/pack `Device` draft
    /// windows right now. When `closing` is set during shutdown/close and a
    /// target tree commit is still pending, confirm/quarantine that pending
    /// commit first so shutdown flushes pack valid `Q4DW` trailers instead of
    /// writing target-only records or masking a commit error.
    pub(super) fn resolve_disk_draft_window_sync_ready(&mut self, closing: bool) -> bool {
        if closing
            && self.decoder.has_pending_tree_commit()
            && let Err(err) = self.confirm_pending_tree_commit_for_peer(
                None,
                "qwen4::disk_close::confirm_pending_tree_commit",
            )
        {
            tracing::warn!(
                target: "mlx_core::qwen4_exp::prefix",
                error = %err,
                "pending Metal tree commit failed during SSD cache close; continuing after quarantining owners"
            );
        }
        !self.decoder.has_pending_tree_commit()
    }

    /// Ends `seq`'s turn, optionally expediting its final state (`final_id`)
    /// onto a persistent SSD tier when decode checkpoints are active, while
    /// sibling turns remain open in `self.open_turns`, or on live CUDA fast
    /// mode so concurrent turns never starve `DFlash2State` persistence behind
    /// `DELAY = 10s`.
    fn close_prefix_turn_with_final(&mut self, seq: SeqId, final_id: Option<EntryId>) {
        self.close_prefix_turn_with_final_opts(seq, final_id, false, false);
    }

    fn close_prefix_turn_with_final_opts(
        &mut self,
        seq: SeqId,
        final_id: Option<EntryId>,
        force_expedite: bool,
        drain_seq_before_release: bool,
    ) {
        let persistent_disk_open = self
            .disk
            .as_ref()
            .is_some_and(|disk| disk.is_open() && disk.is_persistent());
        let expedite = final_id.filter(|_| {
            self.decode_checkpoint_enabled()
                || ((force_expedite || !self.open_turns.is_empty()) && persistent_disk_open)
                || (!cfg!(any(test, feature = "test-hooks"))
                    && !crate::accelerator::host_has_metal()
                    && crate::accelerator::cuda_ops_available()
                    && super::cuda_qwen4_fast_enabled())
        });
        let had_turn = self.prefix_states.turns.contains_key(&seq);
        let had_open_cursor = self
            .disk
            .as_ref()
            .is_some_and(|disk| disk.has_open_cursor(seq));
        let mut owed_seq = false;
        if let Some(disk) = self.disk.as_mut() {
            disk.drops(memory_drops(&self.prefix_states.counters));
            if let Some(id) = expedite {
                disk.expedite_point(id);
                self.prefix_states.mark_entry_draft_window_expedited(id);
            }
            disk.close(seq);
            owed_seq = disk.owes_seq(seq);
        }
        self.prefix_states.end_turn(seq);
        let closing = self.disk.as_ref().is_some_and(|disk| {
            disk.closer
                .closing
                .load(std::sync::atomic::Ordering::Acquire)
        });
        let allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(closing);
        if drain_seq_before_release
            && owed_seq
            && allow_gpu_sync
            && let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut())
            && adapter.block_table_for(seq).is_some()
        {
            // When `seq`'s hot KV blocks are about to be released (preemption
            // or cache release), capture all remaining owed blocks and draft
            // segments for `seq` into the bounded host parker queue BEFORE
            // `release_request_for(seq)` frees them for immediate reuse — even
            // while sibling turns remain open or peer SSD reads hold
            // `has_read_waiters()` — without touching open sibling cursors.
            let _ = disk.drain_seq_now(seq, adapter);
        }
        if (had_turn || had_open_cursor || expedite.is_some())
            && let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut())
            && (allow_gpu_sync
                || closing
                || !self.prefix_states.has_unpacked_disk_device_draft_windows())
        {
            let live_cuda_fast = !cfg!(any(test, feature = "test-hooks"))
                && !crate::accelerator::host_has_metal()
                && crate::accelerator::cuda_ops_available()
                && super::cuda_qwen4_fast_enabled();
            let step_mode = select_close_prefix_step_mode(
                live_cuda_fast,
                closing,
                !self.open_turns.is_empty(),
                disk.has_read_waiters(),
            );
            // Run `step_now` (Metal / shutdown / tests) or bounded/deferred
            // closed-cursor drain (live CUDA fast mode) when an active prefix
            // turn/cursor actually closed (or a final state was expedited) so
            // closed cursors, blocks beyond `MAX_PINNED_BLOCKS`, and due state
            // points never strand while avoiding unbounded mid-wave D2H stalls
            // across active CUDA peers.
            match step_mode {
                ClosePrefixStepMode::DeferPollLandings => {
                    disk.with_draft_windows(&mut self.prefix_states, false, |disk, store| {
                        let _ = disk.poll_landings(store, adapter);
                    });
                }
                ClosePrefixStepMode::StepClosedBounded(max_blocks) => {
                    disk.with_draft_windows(
                        &mut self.prefix_states,
                        allow_gpu_sync,
                        |disk, store| {
                            let _ = disk.step_closed_bounded(store, adapter, max_blocks);
                        },
                    );
                }
                ClosePrefixStepMode::StepNow => {
                    disk.with_draft_windows(
                        &mut self.prefix_states,
                        allow_gpu_sync,
                        |disk, store| {
                            disk.step_now(store, adapter);
                        },
                    );
                }
            }
        }
        self.telemetry.sync(&self.prefix_states);
    }

    /// Non-blocking SSD landing poll used on live CUDA fast mode while a turn
    /// is actively streaming so `PrefixDisk::pass` never injects mid-decode
    /// GPU `synchronize()` + D2H stalls.
    pub fn poll_disk_landings(&mut self) -> bool {
        let Some(closing) = self.disk.as_ref().map(|disk| {
            disk.closer
                .closing
                .load(std::sync::atomic::Ordering::Acquire)
        }) else {
            return false;
        };
        let mut allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(closing);
        // Always run landing settlement, eviction cleanup, and closed-cursor
        // draining even when a tree commit is pending (`!allow_gpu_sync`); only
        // defer routine `DuePoints` dispatch below if unpacked `Device` draft
        // windows still need GPU sync so unrelated SSD landings never stall.
        let (landed, pending) = {
            let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut())
            else {
                return false;
            };
            disk.drops(memory_drops(&self.prefix_states.counters));
            disk.begin_poll_landings(&mut self.prefix_states.store, adapter)
        };
        if let Some(mut pending) = pending {
            let is_close_flush = matches!(
                pending,
                crate::disk_tier::prefix_disk::PollLandingsEncode::CloseFlush { .. }
            );
            if !is_close_flush
                && !allow_gpu_sync
                && !closing
                && self.prefix_states.has_unpacked_disk_device_draft_windows()
            {
                self.prefix_states.retain_ram_draft_windows();
                return landed;
            }
            if is_close_flush && !allow_gpu_sync {
                allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(true);
            }
            let Some(delay) = self.disk.as_ref().map(|disk| disk.delay) else {
                return landed;
            };
            // Avoid packing freshly detached `Device` draft windows during active
            // decode polling unless a close flush was requested or `disk.delay`
            // elapsed; closed turns pack their windows in
            // `close_prefix_turn_with_final`.
            let prev_min_age = self.prefix_states.draft_window_pack_min_age;
            self.prefix_states.draft_window_pack_min_age = if is_close_flush || closing {
                None
            } else {
                Some(delay)
            };
            let mut encode_map = self
                .prefix_states
                .build_cell_draft_window_encode_map(allow_gpu_sync);
            // If shutdown arrived while packing routine `DuePoints` draft
            // windows, upgrade to `CloseFlush` and pack remaining close-eligible
            // sidecars BEFORE dispatching so shutdown flushes newest-first
            // without losing the sole staging buffer to a routine write.
            if !is_close_flush
                && let Some(deadline) = self.disk.as_mut().and_then(|d| d.take_close_request())
            {
                pending =
                    crate::disk_tier::prefix_disk::PollLandingsEncode::CloseFlush { deadline };
                if !allow_gpu_sync {
                    allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(true);
                }
                self.prefix_states.draft_window_pack_min_age = None;
                encode_map = self
                    .prefix_states
                    .build_cell_draft_window_encode_map(allow_gpu_sync);
            }
            let late_close = if let (Some(disk), Some(adapter)) =
                (self.disk.as_mut(), self.decoder.paged.as_mut())
            {
                disk.with_prepacked_draft_windows(
                    &mut self.prefix_states,
                    encode_map,
                    |disk, store| disk.finish_poll_landings(store, adapter, pending),
                )
            } else {
                None
            };
            // If shutdown arrived after the pre-dispatch check above,
            // `finish_poll_landings` returned `Some(deadline)` without flushing
            // under the routine age-filtered map. Rebuild with close-flush
            // sidecar policy and flush newest-first now.
            if let Some(deadline) = late_close {
                if !allow_gpu_sync {
                    allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(true);
                }
                self.prefix_states.draft_window_pack_min_age = None;
                if let (Some(disk), Some(adapter)) =
                    (self.disk.as_mut(), self.decoder.paged.as_mut())
                {
                    disk.with_draft_windows(
                        &mut self.prefix_states,
                        allow_gpu_sync,
                        |disk, store| {
                            let _ = disk.finish_poll_landings(
                                store,
                                adapter,
                                crate::disk_tier::prefix_disk::PollLandingsEncode::CloseFlush {
                                    deadline,
                                },
                            );
                        },
                    );
                }
            }
            self.prefix_states.draft_window_pack_min_age = prev_min_age;
        } else {
            self.prefix_states.retain_ram_draft_windows();
        }
        landed
    }

    /// Active-turn SSD tick used on live CUDA fast mode during `Tick::Full`:
    /// polls completed landings without touching open cursors, and on the
    /// `STEP_TOP_UP` closed-cursor cadence when no peer SSD readers are
    /// waiting (`closed_step_due() && !has_read_waiters()`), advances closed
    /// cursors by a bounded 32-block batch (`step_closed_bounded`) so closed
    /// prefixes truncated by the 32-block close cap or deferred during a read
    /// waiter keep draining to SSD while sibling turns remain open.
    pub fn tick_disk_active(&mut self) -> bool {
        let Some(closing) = self.disk.as_ref().map(|disk| {
            disk.closer
                .closing
                .load(std::sync::atomic::Ordering::Acquire)
        }) else {
            return false;
        };
        let allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(closing);
        let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut()) else {
            return false;
        };
        if !allow_gpu_sync
            && !closing
            && self.prefix_states.has_unpacked_disk_device_draft_windows()
        {
            return false;
        }
        disk.drops(memory_drops(&self.prefix_states.counters));
        let prev_min_age = self.prefix_states.draft_window_pack_min_age;
        self.prefix_states.draft_window_pack_min_age = (!closing).then_some(disk.delay);
        let mode = select_active_cuda_disk_tick_mode(
            true,
            disk.closed_step_due(),
            disk.has_read_waiters(),
        );
        let out =
            disk.with_draft_windows(&mut self.prefix_states, allow_gpu_sync, |disk, store| {
                match mode {
                    ActiveCudaDiskTickMode::StepClosedBounded(max_blocks) => {
                        disk.step_closed_bounded(store, adapter, max_blocks)
                    }
                    ActiveCudaDiskTickMode::PollLandings => disk.poll_landings(store, adapter),
                }
            });
        self.prefix_states.draft_window_pack_min_age = prev_min_age;
        out
    }

    /// Immediate SSD pass once all turns are idle on live CUDA fast mode.
    pub(super) fn flush_disk_when_idle(&mut self) {
        let Some(closing) = self.disk.as_ref().map(|disk| {
            disk.closer
                .closing
                .load(std::sync::atomic::Ordering::Acquire)
        }) else {
            return;
        };
        let allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(closing);
        let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut()) else {
            return;
        };
        if !allow_gpu_sync
            && !closing
            && self.prefix_states.has_unpacked_disk_device_draft_windows()
        {
            return;
        }
        disk.drops(memory_drops(&self.prefix_states.counters));
        disk.with_draft_windows(&mut self.prefix_states, allow_gpu_sync, |disk, store| {
            disk.step_now(store, adapter);
        });
    }

    /// Demote inactive text prefix states to the model's SSD tier once every
    /// open turn has been closed for the idle delay and no GPU/tree commit,
    /// pending pool write, disk write, or open disk cursor remains. A state
    /// whose whole chain (and draft segments) is intact on the SSD tier drops
    /// only its RAM copy; its hot KV blocks are then freed from the prefix
    /// cache and the pool shrinks back toward its runway. A later request
    /// restores the state and its KV chain through `prefix_disk`.
    ///
    /// Disposable checkpoints never reach the SSD tier: one is retired only
    /// when a deeper intact text state covers its prefix, so the
    /// conversation's durable replay state still restores it.
    /// Release completely free tail CUDA VMM extents above `runway_blocks`
    /// once all turns have closed, independent of `self.disk`.
    ///
    /// Never evicts warm cached prefix blocks (`evict_cached = false`), so
    /// warm-prefix hits stay 100% intact with zero overhead. Fast-paths to a
    /// no-op without GPU sync when no tail extents are free.
    pub(super) fn release_idle_vmm_pool_extents(&mut self) -> u64 {
        if !self.open_turns.is_empty()
            || self.exclusive_turn
            || !self.prefix_states.decode_tracks.is_empty()
            || !self.prefill_runs.is_empty()
            || !self.media_specs.is_empty()
            || !self.active_scheduled_seqs.is_empty()
            || self.decoder.has_pending_tree_commit()
            || self.decoder.ssd_kv.is_some()
            || self.paged_restore_pending
        {
            return 0;
        }
        let Some(adapter) = self.decoder.paged.as_mut() else {
            return 0;
        };
        if !adapter.layer_kv_pool().is_zero_copy_resizable() {
            return 0;
        }
        let want = adapter.pool_allocated_bytes().unwrap_or(0);
        if want == 0 {
            return 0;
        }
        let freed = adapter.try_release_pool_extents(want, false);
        if freed > 0 {
            tracing::debug!(
                target: "mlx_core::qwen4_exp::prefix",
                released_pool_bytes = freed,
                "unmapped free tail CUDA VMM KV extents on idle"
            );
        }
        freed
    }

    pub(super) fn maybe_demote_idle_prefixes(&mut self) -> bool {
        let Some(since) = self.prefix_states.idle_since() else {
            return false;
        };
        let delay = self.prefix_states.idle_demote_delay();
        let now = std::time::Instant::now();
        let due = since.checked_add(delay).unwrap_or(now);
        if now < due {
            if let Some(disk) = self.disk.as_ref() {
                disk.set_wake_at(Some(due));
            }
            return false;
        }
        // `idle_since` is set only once the scheduler has no open turn; the
        // rest are independent guards against work that may still be in
        // flight while no turn is open.
        if !self.open_turns.is_empty()
            || self.exclusive_turn
            || !self.prefix_states.decode_tracks.is_empty()
            || !self.prefill_runs.is_empty()
            || !self.media_specs.is_empty()
            || !self.active_scheduled_seqs.is_empty()
            || self.decoder.has_pending_tree_commit()
            || self.paged_restore_pending
        {
            return false;
        }
        if self.decoder.ssd_kv.is_some() {
            if self.ssd_kv_owner.is_none()
                && self
                    .decoder
                    .ssd_kv
                    .as_ref()
                    .is_some_and(|ssd_kv| ssd_kv.active_seq_count() == 0)
            {
                let _ = self.deactivate_ssd_kv_and_restore_paged();
                self.prefix_states.clear_idle();
                if let Some(disk) = self.disk.as_ref() {
                    disk.set_wake_at(None);
                }
                return true;
            }
            return false;
        }
        let Some(disk) = self.disk.as_ref() else {
            if crate::array::cuda_memory_pressure_is_tight_now() {
                self.release_idle_vmm_pool_extents();
            }
            self.prefix_states.clear_idle();
            return false;
        };
        if !disk.is_open() {
            self.prefix_states.clear_idle();
            disk.set_wake_at(None);
            return false;
        }
        if !disk.quiescent() || !disk.drain_writer(std::time::Duration::from_millis(50)) {
            disk.set_wake_at(Some(now + std::time::Duration::from_millis(250)));
            return false;
        }
        if self
            .decoder
            .paged
            .as_ref()
            .is_some_and(|adapter| !adapter.pending_pool_write_arrays_for_eval().is_empty())
        {
            let eval_ok = self
                .decoder
                .paged
                .as_mut()
                .is_none_or(|adapter| adapter.eval_pending_pool_writes().is_ok());
            if !eval_ok
                || self
                    .decoder
                    .paged
                    .as_ref()
                    .is_some_and(|adapter| !adapter.pending_pool_write_arrays_for_eval().is_empty())
            {
                self.prefix_states.clear_idle();
                disk.set_wake_at(None);
                return false;
            }
        }
        let plan = self
            .prefix_states
            .plan_idle_demotion(&|entry| disk.entry_ssd_intact(entry));
        if plan.durable.is_empty() && plan.checkpoints.is_empty() {
            if crate::array::cuda_memory_pressure_is_tight_now() {
                self.release_idle_vmm_pool_extents();
            }
            self.prefix_states.clear_idle();
            if let Some(disk) = self.disk.as_ref() {
                disk.set_wake_at(None);
            }
            return false;
        }
        for id in &plan.durable {
            self.prefix_states.release(*id);
        }
        for id in &plan.checkpoints {
            let _ = self.prefix_states.retire_checkpoint(*id);
        }
        let mut evicted = 0u32;
        let mut freed = 0u64;
        if let Some(adapter) = self.decoder.paged.as_mut() {
            evicted = adapter.evict_cached_prefix_blocks_outside(&plan.keep);
            let want = adapter.pool_allocated_bytes().unwrap_or(0);
            if want > 0 {
                freed = adapter.try_release_pool_extents(want, false);
            }
        }
        self.prefix_states.clear_idle();
        if let Some(disk) = self.disk.as_ref() {
            disk.set_wake_at(None);
        }
        self.telemetry.sync(&self.prefix_states);
        tracing::info!(
            target: "mlx_core::qwen4_exp::prefix",
            durable_states = plan.durable.len(),
            disposable_checkpoints = plan.checkpoints.len(),
            evicted_blocks = evicted,
            released_pool_bytes = freed,
            "demoted inactive prefix states to the SSD tier"
        );
        true
    }

    /// Pure in-memory check whether `seq`'s latest block boundary already has
    /// an SSD-intact non-media prefix entry covering its committed tokens.
    fn seq_prefix_ssd_intact(&self, seq: SeqId) -> bool {
        let Some(disk) = self.disk.as_ref() else {
            return false;
        };
        let Some(adapter) = self.decoder.paged.as_ref() else {
            return false;
        };
        let tokens: &[u32] = if let Some(req_tokens) = adapter.request_tokens_for(seq) {
            req_tokens
        } else if self.active_seq == Some(seq) {
            &self.decoder.history
        } else if let Some(state) = self.rows.get(&seq) {
            state.history()
        } else {
            return false;
        };
        let min_required_depth =
            (tokens.len().saturating_sub(1) / prefix_state::BLOCK_ROWS) * prefix_state::BLOCK_ROWS;
        if min_required_depth == 0 {
            return false;
        }
        let salt = adapter.request_cache_salt_for(seq).unwrap_or(0);
        let grid = self.decoder.prefill_slice_size();
        self.prefix_states.store.entries().any(|entry| {
            let is_media = entry.ram().is_some_and(prefix_state::Cell::is_media)
                || prefix_state::is_media_extra_keys(entry.extra_keys());
            !is_media
                && entry.salt() == salt
                && entry.depth() >= min_required_depth
                && entry.depth() <= tokens.len()
                && entry.ram().is_none_or(|cell| cell.grid == grid)
                && entry.tokens() == &tokens[..entry.depth()]
                && disk.entry_ssd_intact(entry)
        })
    }

    /// Rate-limited, non-blocking per-owner idle demotion while sibling turns
    /// remain open in `self.open_turns`.
    ///
    /// - **Step 1**: Unpins any closed idle non-media owner whose per-owner
    ///   idle delay elapsed, whose disk cursor owes no blocks, and whose latest
    ///   block boundary is already SSD-intact (`entry_ssd_intact`) — releasing
    ///   its `BlockTable`, `rows[seq]`, `DraftLane`, and `mtp` state while
    ///   leaving history-only scheduler owner entries intact.
    /// - **Step 2**: Releases durable RAM `prefix_states` (and covered
    ///   disposable checkpoints) whose `entry_last_used_at` elapsed, then
    ///   evicts `ref_count == 1` cached KV prefix blocks outside the active
    ///   keep set (remaining RAM states, media entries, `chain_owed` entries,
    ///   and open/owing disk cursor chains) so freed blocks return directly to
    ///   `free_blocks` for active siblings.
    ///
    /// Strictly non-blocking: never calls `disk.drain_writer`,
    /// `adapter.try_release_pool_extents`, or `adapter.eval_pending_pool_writes`.
    pub fn maybe_demote_idle_owners_while_active(&mut self) -> bool {
        if self.exclusive_turn
            || self.decoder.ssd_kv.is_some()
            || self.paged_restore_pending
            || self.decoder.has_pending_tree_commit()
            || self.mtp.needs_checked_wave_sync()
        {
            return false;
        }
        let Some(disk) = self.disk.as_ref() else {
            return false;
        };
        if !disk.is_open() {
            return false;
        }
        let Some(adapter) = self.decoder.paged.as_ref() else {
            return false;
        };
        if !adapter.pending_pool_write_arrays_for_eval().is_empty() {
            return false;
        }
        let now = std::time::Instant::now();
        if !self.prefix_states.should_run_per_owner_demote_check(now) {
            return false;
        }
        let delay = self.prefix_states.per_owner_idle_demote_delay();

        // Step 1: Unpin idle closed subagents whose prefix is SSD-intact.
        let mut candidate_seqs: Vec<SeqId> = self.rows.keys().copied().collect();
        if let Some(active) = self.active_seq
            && !candidate_seqs.contains(&active)
        {
            candidate_seqs.push(active);
        }
        for seq in adapter.live_seq_ids() {
            if !candidate_seqs.contains(&seq) {
                candidate_seqs.push(seq);
            }
        }
        let idle_owners: Vec<SeqId> = candidate_seqs
            .into_iter()
            .filter(|&seq| {
                self.is_evictable_idle_victim(seq, u32::MAX)
                    && !self.seq_has_media(seq)
                    && !self.prefix_states.turns.contains_key(&seq)
                    && !self.prefix_states.decode_tracks.contains_key(&seq)
                    && self
                        .prefix_states
                        .row_idle_since(seq)
                        .is_some_and(|since| now.saturating_duration_since(since) >= delay)
                    && !disk.owes_seq(seq)
                    && !disk.has_open_cursor(seq)
                    && self.seq_prefix_ssd_intact(seq)
            })
            .collect();

        let mut unpinned_owners = 0usize;
        for seq in idle_owners {
            let mut released_ok = true;
            if let Some(adapter) = self.decoder.paged.as_mut()
                && adapter.block_table_for(seq).is_some()
            {
                if let Err(err) = adapter.release_request_for(seq) {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp::prefix",
                        seq,
                        error = %err,
                        "could not release idle owner block table during active per-owner demotion"
                    );
                    released_ok = false;
                }
                if let Some(keep) = self.active_seq
                    && keep != seq
                    && adapter.block_table_for(keep).is_some()
                    && adapter.active_seq_id() != Some(keep)
                {
                    let _ = adapter.activate_request(keep);
                }
            }
            if released_ok {
                self.release_scheduled_recurrent_for(seq);
                unpinned_owners += 1;
            }
        }

        // Step 2: Drop durable RAM prefix_states (and covered disposable
        // checkpoints) whose per-entry idle time elapsed, then evict
        // ref_count == 1 cached KV blocks outside the active keep set.
        let (durable, checkpoints) = {
            let Some(disk) = self.disk.as_ref() else {
                return unpinned_owners > 0;
            };
            self.prefix_states
                .plan_per_owner_ram_demotion(now, delay, &|entry| disk.entry_ssd_intact(entry))
        };
        for &id in &durable {
            self.prefix_states.release(id);
        }
        for &id in &checkpoints {
            let _ = self.prefix_states.retire_checkpoint(id);
        }

        if unpinned_owners == 0 && durable.is_empty() && checkpoints.is_empty() {
            return false;
        }

        let mut keep = std::collections::HashSet::new();
        for entry in self.prefix_states.store.entries() {
            let is_media = entry.ram().is_some_and(prefix_state::Cell::is_media)
                || prefix_state::is_media_extra_keys(entry.extra_keys());
            let chain_owed = entry.disk().is_some_and(|copy| copy.chain_owed);
            if entry.ram().is_some() || is_media || chain_owed {
                keep.extend(entry.chain().iter().copied());
            }
        }
        if let Some(disk) = self.disk.as_ref() {
            disk.extend_active_cursor_hot_hashes(&mut keep);
        }
        let evicted = self.decoder.paged.as_mut().map_or(0, |adapter| {
            adapter.evict_cached_prefix_blocks_outside(&keep)
        });

        self.telemetry.sync(&self.prefix_states);
        tracing::info!(
            target: "mlx_core::qwen4_exp::prefix",
            unpinned_owners,
            durable_states = durable.len(),
            disposable_checkpoints = checkpoints.len(),
            evicted_blocks = evicted,
            "demoted idle owner(s) and durable prefix states to SSD while siblings remain active"
        );
        true
    }

    /// After a decode step and on every drive pass: the disk's landings,
    /// and at most every few steps its due states and block copies.
    pub fn top_up_disk(&mut self) -> bool {
        let Some(closing) = self.disk.as_ref().map(|disk| {
            disk.closer
                .closing
                .load(std::sync::atomic::Ordering::Acquire)
        }) else {
            return false;
        };
        let allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(closing);
        let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut()) else {
            return false;
        };
        if !allow_gpu_sync
            && !closing
            && self.prefix_states.has_unpacked_disk_device_draft_windows()
        {
            return false;
        }
        disk.drops(memory_drops(&self.prefix_states.counters));
        disk.with_draft_windows(&mut self.prefix_states, allow_gpu_sync, |disk, store| {
            disk.step(store, adapter)
        })
    }

    /// The disk's pass now, without its interval.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn step_disk_now(&mut self) {
        let closing = self.disk.as_ref().is_some_and(|disk| {
            disk.closer
                .closing
                .load(std::sync::atomic::Ordering::Acquire)
        });
        let allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(closing);
        if let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut()) {
            disk.with_draft_windows(&mut self.prefix_states, allow_gpu_sync, |disk, store| {
                disk.step_now(store, adapter);
            });
        }
    }

    /// Writes the waiting states newest first and drains the copies, until
    /// `deadline`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn flush_disk(&mut self, deadline: std::time::Instant) {
        let allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(true);
        if let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut()) {
            disk.with_draft_windows(&mut self.prefix_states, allow_gpu_sync, |disk, store| {
                disk.flush_points(store, adapter, deadline);
            });
        }
    }

    /// Verify-snapshot bytes charged to a speculative DFlash2 candidate.
    ///
    /// On direct paged BF16 CUDA (SM 8.0+) with `cuda_qwen4_fast_enabled()`
    /// and without native MTP, both solo tree verify (`verify_tree_deferred`)
    /// and multi-lane verify (`verify_lanes` -> `gdn_verify_batch_deferred_lanes_cuda`)
    /// use zero-clone deferred GDN rollback/commit tickets and never clone
    /// `DRAFT_VERIFY_ROWS` full `DecoderState` snapshots (`4 * 110.29 MiB` on
    /// Flash Next). Metal, `MLX_QWEN4_CUDA_FAST=0`, pre-Ampere, non-BF16, and
    /// non-paged/non-direct paths keep the conservative
    /// `DRAFT_VERIFY_ROWS * row_state_bytes` charge.
    pub fn draft_verify_snapshot_bytes(&self) -> u64 {
        if !crate::accelerator::host_has_metal()
            && super::cuda_paged_qsa_sm_supported()
            && super::cuda_qwen4_fast_enabled()
            && self.decoder.weights.plan.direct
            && self.decoder.paged.is_some()
            && matches!(
                self.decoder.config.kv_format,
                crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
            )
            && super::decoder::gdn_verify_batch_config_eligible(&self.decoder.config)
            && !self.has_mtp
            && self.draft.is_some()
        {
            0
        } else {
            super::decoder::DRAFT_VERIFY_ROWS as u64
                * super::memory::row_state_bytes(&self.decoder.config)
        }
    }

    /// Live-memory check for storing or promoting a prefix state.
    ///
    /// - `active_need`: bytes added to MLX `anonymous_active_memory()` while
    ///   the new state is live (always enforced against `active_limit`).
    /// - `host_net`: net steady-state total growth (`need - freed`), including
    ///   CPU token/chain lineage metadata.
    /// - `cell_net`: net GPU cell growth (`cell_bytes - freed`), excluding
    ///   tiny lineage metadata.
    ///
    /// Metal keeps [`super::memory::state_fits_live`] behavior-identical.
    /// On CUDA (`!host_has_metal()`), we never call `clear_cache()` mid-prefill
    /// (`cudaStreamSynchronize` on free streams + `cudaMemPoolTrimTo(0)` while
    /// compute kernels are in-flight can deadlock Windows WDDM CUDA). Instead,
    /// we enforce a hard `1 GiB` physical-RAM floor (`CUDA_LIVE_MIN_FREE`) and
    /// credit MLX's reusable CUDA freelist (`cache_memory_bytes()`) directly
    /// without trimming, since new `Cell` allocations reuse cached pool blocks
    /// without growing OS commit:
    /// - 1-for-1 cell replacements (`cell_net == 0`, e.g., rolling decode
    ///   checkpoint replacement or RAM-victim swap) pass when
    ///   `host.available() >= CUDA_LIVE_MIN_FREE + host_net`;
    /// - positive cell growth (`cell_net > 0`) passes when
    ///   `host.available() >= CUDA_LIVE_MIN_FREE` and
    ///   `host.available() + cache_bytes >= floor + host_net`.
    pub fn state_fits_live_for_store(
        &self,
        active_need: u64,
        host_net: u64,
        cell_net: u64,
    ) -> bool {
        self.state_fits_live_for_store_with_host_extra(active_need, host_net, cell_net, 0)
    }

    /// Variant of [`Self::state_fits_live_for_store`] that separates a
    /// host-only allocation (`host_only_extra`, such as a transient `Vec<u8>`
    /// SSD read-staging buffer) from `host_net`.
    ///
    /// On CUDA (`!host_has_metal()`), `host_only_extra` cannot reuse MLX's
    /// allocator cache (`cache_memory_bytes()`), so it is deducted from raw
    /// `host.available()` before applying the CUDA cache credit and must not
    /// cross `state_live_floor`.
    pub fn state_fits_live_for_store_with_host_extra(
        &self,
        active_need: u64,
        host_net: u64,
        cell_net: u64,
        host_only_extra: u64,
    ) -> bool {
        const CUDA_LIVE_MIN_FREE: u64 = 1 << 30;

        let active = crate::array::memory::anonymous_active_memory();
        let limit = self
            .decoder
            .weights
            .active_limit(crate::cache_limit::coordinator().registered_pool_bytes());
        if limit.is_some_and(|lim| active + active_need as f64 > lim as f64) {
            return false;
        }
        if super::memory::ignores_other_apps_host_memory() {
            return true;
        }
        let Ok(host) = super::memory::host_memory() else {
            return false;
        };
        let direct_gate = self.decoder.weights.plan.use_direct_turn_floor();
        let total_host_net = host_net.saturating_add(host_only_extra);
        if super::memory::state_fits_live(&host, active, limit, total_host_net, direct_gate) {
            return true;
        }
        if crate::accelerator::host_has_metal() {
            return false;
        }
        let Some(avail_after_extra) = host.available().checked_sub(host_only_extra) else {
            return false;
        };
        let floor = super::memory::state_live_floor(&host, direct_gate);
        if host_only_extra > 0 && avail_after_extra < floor {
            return false;
        }
        if cell_net == 0 {
            return avail_after_extra >= CUDA_LIVE_MIN_FREE.saturating_add(host_net);
        }
        if avail_after_extra < CUDA_LIVE_MIN_FREE {
            return false;
        }
        let cache_bytes = crate::array::memory::cache_memory_bytes();
        avail_after_extra.saturating_add(cache_bytes) >= floor.saturating_add(host_net)
    }

    /// Read-only room + live-memory check for a state of `row` rows. When
    /// `record_refusal` is `true`, counts refusals (`refused_room` /
    /// `refused_live`) without evicting any idle peer row or RAM state.
    /// `extra_staging` is any transient host read-staging buffer required while
    /// a background state write holds `lane.staging`.
    fn plan_room_for_state_checked(
        &mut self,
        seq: SeqId,
        row: usize,
        is_media: bool,
        extra_staging: u64,
        record_refusal: bool,
    ) -> Option<u64> {
        use crate::models::qwen3_5::dflash2_state::store::lineage_bytes;
        let grid = self.decoder.prefill_slice_size();
        let expect_draft = self.has_mtp && !is_media;
        let cell_bytes =
            super::memory::state_bytes(&self.decoder.config, row as u64, grid as u64, expect_draft);
        let dw_bytes = self.expected_draft_window_bytes(is_media);
        let need = cell_bytes
            .saturating_add(lineage_bytes(row, row / prefix_state::BLOCK_ROWS))
            .saturating_add(dw_bytes);
        let live_need = need.saturating_add(extra_staging);
        // SSD staging materializes the full `Cell` (plus any transient overflow
        // read-staging buffer when a state write holds the write lane's buffer)
        // in `read_state()` BEFORE `commit_staged_disk_resume()` evicts any
        // idle row or RAM state, so preflight must fit `live_need` with zero
        // credit for pending evictions. Return the retained `need` so
        // `commit_staged_disk_resume()` only evicts victims for retained bytes.
        match self.plan_state_room_with_live(seq, live_need, None, |_, _| {
            self.state_fits_live_for_store_with_host_extra(
                live_need,
                need,
                cell_bytes,
                extra_staging,
            )
        }) {
            StateRoomPlan::Ready { .. } => Some(need),
            StateRoomPlan::RefusedRoom => {
                if record_refusal {
                    self.prefix_states.counters.refused_room += 1;
                }
                None
            }
            StateRoomPlan::RefusedLive => {
                if record_refusal {
                    self.prefix_states.counters.refused_live += 1;
                }
                None
            }
        }
    }

    /// Stage Splash's restore from disk BEFORE any peer eviction or ViT
    /// fallback decision: verifies the chain is whole, checks room and live
    /// memory read-only, and reads the SSD state into a temporary `Cell`
    /// without evicting any parked peer row or RAM state yet.
    #[allow(clippy::too_many_arguments)]
    fn stage_resume_from_disk(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        hit: Option<StoreHit>,
        is_media: bool,
        min_depth: usize,
        required_digests: Option<&[super::media::MediaDigest]>,
    ) -> Option<StagedDiskResume> {
        let grid = self.decoder.prefill_slice_size();
        let floor = hit
            .map_or(0, |hit| hit.depth)
            .max(min_depth.saturating_sub(1));
        let found = self
            .prefix_states
            .disk_only_above_with_chain(tokens, keys, chain, salt, floor);
        for found in found.into_iter().take(2) {
            let id = found.id;
            let row = found.depth;
            if row < min_depth {
                continue;
            }
            let (key, extra_keys) = {
                let entry = self.prefix_states.store.get(id)?;
                (entry.disk()?.key, entry.extra_keys().to_vec())
            };
            let lineage_is_media = prefix_state::is_media_extra_keys(&extra_keys);
            if !is_media && lineage_is_media {
                continue;
            }
            let expected_cell_media = is_media && lineage_is_media;
            let expect_draft = self.has_mtp && !expected_cell_media;
            let segments = {
                let disk = self.disk.as_ref()?;
                let adapter = self.decoder.paged.as_ref()?;
                disk.chain_whole(
                    tokens,
                    keys,
                    salt,
                    row,
                    adapter,
                    expect_draft.then_some(grid),
                )
            };
            let Some(segments) = segments else {
                self.disk
                    .as_mut()?
                    .discard(&mut self.prefix_states.store, id);
                self.prefix_states.remove_entry_draft_window(id);
                continue;
            };
            let extra_staging = self.disk.as_mut().map_or(0, |d| {
                d.read_staging_extra_bytes(&mut self.prefix_states.store)
            });
            let (need, overflow_budget) = if extra_staging > 0 {
                if let Some(need) = self.plan_room_for_state_checked(
                    seq,
                    row,
                    expected_cell_media,
                    extra_staging,
                    false,
                ) {
                    (need, extra_staging)
                } else {
                    // Overflow staging does not fit right now: fall back to
                    // checking retained `need` alone and passing
                    // `overflow_budget = 0` so `read_state` waits up to
                    // `SLOT_WAIT` for `lane.staging` without allocating an
                    // unbudgeted second buffer.
                    (
                        self.plan_room_for_state_checked(seq, row, expected_cell_media, 0, true)?,
                        0,
                    )
                }
            } else {
                (
                    self.plan_room_for_state_checked(seq, row, expected_cell_media, 0, true)?,
                    0,
                )
            };
            let read = self.disk.as_mut()?.read_state(
                &mut self.prefix_states.store,
                key,
                row,
                &extra_keys,
                &segments,
                (self.decoder.caches.len(), grid, self.has_mtp),
                need.saturating_mul(2).saturating_add(1 << 20),
                overflow_budget,
            );
            let (cell, draft_window) = match read {
                super::prefix_disk::Read::Cell(cell, draft_window) => (cell, draft_window),
                super::prefix_disk::Read::Busy => {
                    self.prefix_states.counters.disk_read_busy += 1;
                    return None;
                }
                super::prefix_disk::Read::Failed => {
                    self.prefix_states.counters.disk_read_failed += 1;
                    self.prefix_states.store.remove(id);
                    self.prefix_states.remove_entry_draft_window(id);
                    self.prefix_states.remove_entry_timestamp(id);
                    continue;
                }
            };
            if cell.is_media() != expected_cell_media {
                self.disk
                    .as_mut()?
                    .discard(&mut self.prefix_states.store, id);
                self.prefix_states.remove_entry_draft_window(id);
                continue;
            }
            if let Some(digests) = required_digests
                && cell.media_digests != digests
            {
                continue;
            }
            let retained_need = {
                use crate::models::qwen3_5::dflash2_state::store::lineage_bytes;
                let cell_bytes = super::memory::state_bytes(
                    &self.decoder.config,
                    row as u64,
                    grid as u64,
                    expect_draft,
                );
                let dw_bytes = draft_window.as_ref().map_or(0, |w| w.nbytes());
                cell_bytes
                    .saturating_add(lineage_bytes(row, row / prefix_state::BLOCK_ROWS))
                    .saturating_add(dw_bytes)
            };
            return Some(StagedDiskResume {
                id,
                depth: row,
                cell,
                draft_window,
                need: retained_need,
            });
        }
        None
    }

    /// Commit a previously staged SSD state restore at the turn commit point:
    /// evict only the minimal remaining idle rows / RAM states needed, promote
    /// the decoded cell into `prefix_states`, grow the KV pool for any cold
    /// blocks, and bump `disk_restored`.
    fn commit_staged_disk_resume(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        mut staged: StagedDiskResume,
    ) -> Option<(StoreHit, EntryId)> {
        // `plan_room_for_state` already verified the full staged `need` against
        // live memory with zero pending-eviction credit before `read_state()`.
        // Promoting the already-materialized `staged.cell` allocates zero new
        // device memory, so only `state_room` eviction planning runs here.
        let Some((idle_victims, victims, _)) = self.plan_state_room_victims(seq, staged.need)
        else {
            self.prefix_states.counters.refused_room += 1;
            return None;
        };
        let is_media = staged.cell.is_media();
        let row = staged.depth;
        let id = staged.id;
        if is_media
            && let Some(media) = self.media_prefill.as_ref()
            && let Some((_, _, _, splits_image)) = media.media_metadata_at(row)
        {
            staged.cell.media_splits_image = splits_image;
        }
        self.grow_for_restore(tokens, keys, chain, salt, row)?;
        self.evict_planned_idle_rows(seq, &idle_victims);
        for victim in victims {
            self.prefix_states.release(victim);
        }
        if !self.prefix_states.store.promote(id, staged.cell) {
            return None;
        }
        self.prefix_states
            .touch_entry(id, std::time::Instant::now());
        if let Some(draft_window) = staged.draft_window {
            self.prefix_states.set_entry_draft_window(id, draft_window);
        }
        self.prefix_states.bump_probe_generation();
        if let Some(disk) = self.disk.as_ref() {
            disk.note_restored();
        }
        tracing::debug!(
            target: "mlx_core::qwen4_exp::prefix",
            row,
            is_media,
            prompt = tokens.len(),
            "read a stored state back from disk"
        );
        Some((StoreHit { id, depth: row }, id))
    }

    /// The pool grows for the blocks of `tokens`' first `row` rows the
    /// prefix cache does not hold, which the adapter's cold walk restores.
    fn grow_for_restore(
        &mut self,
        tokens: &[u32],
        keys: &[Vec<u64>],
        chain: &[u64],
        salt: u64,
        row: usize,
    ) -> Option<()> {
        let blocks = row / prefix_state::BLOCK_ROWS;
        if keys.len() < blocks {
            return None;
        }
        let adapter = self.decoder.paged.as_mut()?;
        let cached = if let Some(hot) = chain.get(..blocks) {
            adapter.prefix_cached_len(hot)
        } else {
            let hot =
                crate::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes(
                    tokens,
                    row as u32,
                    prefix_state::BLOCK_ROWS as u32,
                    &keys[..blocks],
                    salt,
                )
                .unwrap_or_default();
            adapter.prefix_cached_len(&hot)
        };
        let additional = u32::try_from(blocks - cached.min(blocks)).unwrap_or(u32::MAX);
        self.reclaim_prefix_states_for_pool_growth(additional);
        let adapter = self.decoder.paged.as_mut()?;
        adapter.grow_for(additional);
        Some(())
    }

    fn live_state_held_bytes(&self) -> u64 {
        let c = &self.decoder.config;
        (self.rows.len() + usize::from(self.active_seq.is_some())) as u64
            * super::memory::row_state_bytes(c)
            + self.mtp.held_bytes(c)
            + self.reserved_draft_lane_bytes()
            + self.extra_draft_state_bytes()
            + self.prefill_ckpt_held_bytes()
            + self.prefix_states.live_draft_windows_bytes()
    }

    /// Reclaim durable RAM `prefix_states` ahead of growing the KV pool by
    /// `additional_blocks` blocks so projected `live_state_room` and active
    /// memory headroom stay within budget before `adapter.grow_for` /
    /// `try_grow_pool` probes active memory.
    pub fn reclaim_prefix_states_for_pool_growth(&mut self, additional_blocks: u32) -> u64 {
        let held = self.live_state_held_bytes();
        let Some(adapter) = self.decoder.paged.as_ref() else {
            return 0;
        };
        reclaim_prefix_states_for_pool_growth_parts(
            &self.decoder.config,
            self.decoder.prefill_chunk_size,
            self.decoder.context_window,
            &self.memory_plan,
            adapter,
            held,
            additional_blocks,
            &mut self.prefix_states,
            self.disk.as_ref(),
            &self.telemetry,
        )
    }

    /// What stored states may hold now (see [`super::memory::live_state_room`]).
    pub fn state_room(&self) -> u64 {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(room) = self.prefix_states.room_override {
            return room;
        }
        let c = &self.decoder.config;
        let held = self.live_state_held_bytes();
        super::memory::live_state_room(
            self.memory_plan.dynamic_budget_bytes,
            super::memory::prefill_scratch(
                c,
                self.decoder.prefill_chunk_size,
                self.decoder.context_window,
            ),
            &self.pool_charge(),
            held,
        )
    }

    /// A pass of `seq` ended at row `end`; `cut_ok` tells whether it was the
    /// pass a cold prefill runs there. A planned point there is published
    /// while every pass so far was. Returns `true` if `cell_from_caches` /
    /// `Decoder::cell*` submitted GPU work.
    fn reach_prefix_point(&mut self, seq: SeqId, end: usize, cut_ok: bool) -> bool {
        let Some(turn) = self.prefix_states.turns.get_mut(&seq) else {
            return false;
        };
        let Some(point) = turn.reach(end, cut_ok) else {
            return false;
        };
        if !turn.canonical {
            self.prefix_states.counters.refused_off_grid += 1;
            return false;
        }
        self.publish_prefix_point(seq, point)
    }

    /// An interior point of `seq` captured in-kernel during a single-pass
    /// prefill (`row < pass_end`) is published using `ckpt_caches`.
    /// Returns `true` if `cell_from_caches` submitted GPU work.
    fn reach_interior_prefix_point(
        &mut self,
        seq: SeqId,
        row: usize,
        cut_ok: bool,
        ckpt_caches: Vec<super::decoder::LayerCache>,
    ) -> bool {
        let Some(turn) = self.prefix_states.turns.get_mut(&seq) else {
            return false;
        };
        let Some(point) = turn.reach(row, cut_ok) else {
            return false;
        };
        if !turn.canonical {
            self.prefix_states.counters.refused_off_grid += 1;
            return false;
        }
        self.publish_prefix_point_with_caches(seq, point, Some(&ckpt_caches))
    }

    /// Splash `Engine::publishReachedStateBoundaries` for one point: the
    /// states to drop for room are chosen (checkpoints first), the request's
    /// blocks below the point are registered, then those states go and the
    /// cell is stored. A refusal drops nothing, costs reuse and never fails
    /// the turn. A checkpoint retires the turn's previous one; the replay
    /// point is in use until the turn ends. A block already cached under its
    /// pass key came from the same pass over the same tokens, so the cache
    /// keeping the first one gives this state the rows it was computed on.
    fn publish_prefix_point(&mut self, seq: SeqId, point: prefix_state::Point) -> bool {
        self.publish_prefix_point_with_caches(seq, point, None)
    }

    fn publish_prefix_point_with_caches(
        &mut self,
        seq: SeqId,
        point: prefix_state::Point,
        pre_captured: Option<&[super::decoder::LayerCache]>,
    ) -> bool {
        use crate::models::qwen3_5::dflash2_state::store::{Lineage, StateClass, lineage_bytes};
        let row = point.row;
        let blocks = row / prefix_state::BLOCK_ROWS;
        let grid = self.decoder.prefill_slice_size();
        let Some(adapter) = self.decoder.paged.as_ref() else {
            return false;
        };
        // Prune before registering: a state whose chain lost a block must
        // be gone before that hash can be registered again by another run.
        self.prefix_states.prune(adapter, grid);
        let Some(turn) = self.prefix_states.turns.get_mut(&seq) else {
            return false;
        };
        let is_media = turn.is_media;
        if turn.chain.len() < blocks || turn.keys.len() < blocks {
            self.prefix_states.counters.refused_register += 1;
            turn.canonical = false;
            return false;
        }
        // Under pass-invariant media keys, a checkpoint strictly before the
        // first image block carries pure-text `extra_keys` (all empty), so its
        // stored `Cell` MUST be pure-text (`is_media = false`) to preserve the
        // `is_media_extra_keys(&lineage.extra_keys) == cell.is_media()` invariant
        // across RAM and SSD adoption.
        let cell_is_media = is_media && prefix_state::is_media_extra_keys(&turn.keys[..blocks]);
        let pre_image_text_on_media_turn = is_media && !cell_is_media;
        let expect_draft = self.has_mtp && !cell_is_media;
        let cell_bytes =
            super::memory::state_bytes(&self.decoder.config, row as u64, grid as u64, expect_draft);
        let has_live_draft_window = !cell_is_media
            && self
                .prefix_states
                .draft_windows
                .get(&seq)
                .is_some_and(|w| w.end() as usize == row && w.end() > w.begin());
        let dw_bytes = if has_live_draft_window {
            self.expected_draft_window_bytes(false)
        } else {
            0
        };
        let need = cell_bytes
            .saturating_add(lineage_bytes(row, blocks))
            .saturating_add(dw_bytes);
        let (idle_victims, victims) =
            match self.plan_state_room_with_live(seq, need, None, |_, ram_freed| {
                let net = need.saturating_sub(ram_freed);
                let cell_net = cell_bytes.saturating_sub(ram_freed);
                self.state_fits_live_for_store(net, net, cell_net)
            }) {
                StateRoomPlan::Ready {
                    idle_victims,
                    victims,
                    ..
                } => (idle_victims, victims),
                StateRoomPlan::RefusedRoom => {
                    self.prefix_states.counters.refused_room += 1;
                    return false;
                }
                StateRoomPlan::RefusedLive => {
                    self.prefix_states.counters.refused_live += 1;
                    return false;
                }
            };
        // On a load with the MTP head a text state never goes without the draft
        // history the cold prefill has there. Image turns do not use native MTP.
        let draft = if expect_draft {
            match self
                .mtp
                .capture(seq, row, grid, self.decoder.config.indexer_compress_ratio)
            {
                Ok(Some(draft)) => Some(draft),
                Ok(None) | Err(_) => {
                    self.prefix_states.counters.refused_draft += 1;
                    return false;
                }
            }
        } else {
            None
        };
        if pre_image_text_on_media_turn {
            let valid_pre_image = pre_captured.is_none()
                && self.decoder.history.len() == row
                && if let Some(media) = self.media_prefill.as_ref() {
                    media.image_runs.iter().all(|&(start, _)| start >= row)
                        && media.media_metadata_at(row).is_some_and(
                            |(delta, digests, prompt_len, splits)| {
                                delta == 0 && digests.is_empty() && prompt_len == 0 && !splits
                            },
                        )
                } else if let Some(spec) = self.media_specs.get(&seq) {
                    spec.image_runs.iter().all(|&(start, _)| start >= row)
                        && self.decoder.rope_delta == 0
                        && self.decoder.media_digests.is_empty()
                } else {
                    false
                };
            if !valid_pre_image {
                self.prefix_states.counters.refused_register += 1;
                return false;
            }
        }
        let media_meta = if cell_is_media {
            if self.media_prefill.is_none() && row < self.decoder.media_prompt_len {
                return false;
            }
            let meta = self
                .media_prefill
                .as_ref()
                .and_then(|media| media.media_metadata_at(row))
                .or_else(|| {
                    (!self.decoder.media_digests.is_empty() && row >= self.decoder.media_prompt_len)
                        .then(|| {
                            (
                                self.decoder.rope_delta,
                                self.decoder.media_digests.clone(),
                                self.decoder.media_prompt_len,
                                false,
                            )
                        })
                });
            let Some(meta) = meta else {
                self.prefix_states.counters.refused_register += 1;
                return false;
            };
            Some(meta)
        } else {
            None
        };
        {
            let Some(adapter) = self.decoder.paged.as_mut() else {
                return false;
            };
            let states = &mut self.prefix_states;
            let Some(turn) = states.turns.get_mut(&seq) else {
                return false;
            };
            if !register_committed_blocks_incremental(
                adapter,
                row,
                &turn.keys[..blocks],
                turn.salt,
                &turn.chain[..blocks],
            ) {
                states.counters.refused_register += 1;
                turn.canonical = false;
                return false;
            }
        }
        // Commit point: room, live headroom, draft/media capture, and KV block
        // registration all succeeded, so evict only the planned minimal idle
        // rows and RAM states now.
        self.evict_planned_idle_rows(seq, &idle_victims);
        for id in victims {
            self.prefix_states.release(id);
        }
        let draft_capture = if has_live_draft_window {
            self.draft_window_geometry()
                .and_then(|(w, s)| self.current_draft_fusion_fingerprint().map(|fp| (w, s, fp)))
        } else {
            None
        };
        let states = &mut self.prefix_states;
        let Some(turn) = states.turns.get_mut(&seq) else {
            return false;
        };
        let mut submitted_cell_gpu = false;
        let cell_res = match (pre_captured, media_meta) {
            (Some(caches), None) => {
                if self.decoder.paged.is_none()
                    || self.decoder.has_media_rope()
                    || !self.decoder.media_digests.is_empty()
                    || caches.len() != self.decoder.config.num_hidden_layers
                {
                    Ok(None)
                } else {
                    submitted_cell_gpu = true;
                    super::decoder::Decoder::cell_from_caches(
                        caches,
                        grid,
                        false,
                        0,
                        Vec::new(),
                        0,
                        false,
                    )
                }
            }
            (Some(caches), Some((rope_delta, digests, media_prompt_len, media_splits_image))) => {
                if self.decoder.paged.is_none()
                    || !self.decoder.positions.is_empty()
                    || media_splits_image
                    || caches.len() != self.decoder.config.num_hidden_layers
                {
                    Ok(None)
                } else {
                    submitted_cell_gpu = true;
                    super::decoder::Decoder::cell_from_caches(
                        caches,
                        grid,
                        true,
                        rope_delta,
                        digests,
                        media_prompt_len,
                        false,
                    )
                }
            }
            (None, Some((rope_delta, digests, media_prompt_len, media_splits_image))) => {
                submitted_cell_gpu = true;
                self.decoder.cell_with_media(
                    grid,
                    rope_delta,
                    digests,
                    media_prompt_len,
                    media_splits_image,
                )
            }
            (None, None) if pre_image_text_on_media_turn => {
                submitted_cell_gpu = true;
                self.decoder.cell_pre_image_text(grid)
            }
            (None, None) => {
                submitted_cell_gpu = true;
                self.decoder.cell(grid)
            }
        };
        let cell = match cell_res {
            Ok(Some(cell)) => prefix_state::Cell { draft, ..cell },
            Ok(None) => {
                states.counters.refused_register += 1;
                return submitted_cell_gpu;
            }
            Err(err) => {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    row,
                    error = %err,
                    "prefix cell capture failed; discarding live draft window and unverified device snapshots"
                );
                states.draft_windows.remove(&seq);
                states.discard_unverified_device_draft_windows_for_stream(Stream::default(
                    crate::accelerator::default_stream_device(),
                ));
                states.discard_unverified_device_draft_windows_for_stream(Stream::generation());
                states.counters.refused_register += 1;
                return submitted_cell_gpu;
            }
        };
        let class = if point.checkpoint {
            StateClass::Checkpoint
        } else {
            StateClass::Ordinary
        };
        let lineage = Lineage {
            tokens: &turn.lineage[..row],
            extra_keys: &turn.keys[..blocks],
            salt: turn.salt,
        };
        // A state on disk only at this block takes its RAM copy back and is
        // not written again.
        let (_, on_block) = states.store.locate(lineage);
        let disk_only = on_block.filter(|&id| {
            states
                .store
                .get(id)
                .is_some_and(|entry| entry.ram().is_none())
        });
        let id = if let Some(id) = disk_only {
            states.store.promote(id, cell);
            states.store.reuse(id, point.checkpoint);
            id
        } else {
            match states.store.insert(lineage, cell, class) {
                Ok(inserted) => inserted.id,
                Err(_) => {
                    states.counters.refused_register += 1;
                    return submitted_cell_gpu;
                }
            }
        };
        states.counters.published += 1;
        let is_replay = !turn.dynamic_points.contains(&row)
            && turn
                .points
                .iter()
                .rev()
                .find(|p| !turn.dynamic_points.contains(&p.row))
                .is_some_and(|last| last.row == row);
        let mut retired_old = None;
        if point.checkpoint {
            if let Some(old) = turn.checkpoint.replace(id)
                && old != id
                && states.store.checkpoint_state(old).is_some()
                && states.store.remove(old)
            {
                retired_old = Some(old);
                states.counters.retired += 1;
            }
        } else if !is_replay {
            if let Some(old) = turn.checkpoint.take()
                && old != id
                && states.store.checkpoint_state(old).is_some()
                && states.store.remove(old)
            {
                retired_old = Some(old);
                states.counters.retired += 1;
            }
        } else if let Some(mark) = states.store.get(id).map(|entry| entry.mark()) {
            states.store.use_state(mark);
            turn.uses.push(mark);
            turn.replay = Some((id, row));
        }
        states.touch_entry(id, std::time::Instant::now());
        if let Some(old) = retired_old {
            states.remove_entry_draft_window(old);
            states.remove_entry_timestamp(old);
        }
        if let Some((width, slots, fusion_fp)) = draft_capture
            && let Some((stored_dw, submitted_dw)) =
                detach_stored_draft_window_at(states, seq, row, width, slots, fusion_fp)
        {
            states.set_entry_stored_draft_window(id, stored_dw);
            submitted_cell_gpu |= submitted_dw;
        }
        if let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut()) {
            let draft = states
                .store
                .get(id)
                .and_then(|entry| entry.ram())
                .and_then(|cell| cell.draft.as_ref());
            disk.drops(memory_drops(&states.counters));
            let replay = (!point.checkpoint).then_some(id);
            disk.published(&states.store, seq, row, draft, replay, point.head);
            // On live macOS Metal (`StorageModeShared`) and live CUDA fast mode,
            // defer mid-prefill `top_up` until turn close
            // (`close_prefix_turn_with_final`) / idle `step` so mid-prefill
            // checkpoints never trigger `PoolBlocks::begin` synchronous GPU
            // stream drains while prefill chunks are in flight. `seq`'s KV
            // blocks stay pinned in its active block table until turn close.
            let defer_mid_prefill_top_up = !cfg!(any(test, feature = "test-hooks"))
                && ((crate::accelerator::host_has_metal()
                    && adapter.layer_kv_pool().is_all_shared())
                    || (!crate::accelerator::host_has_metal()
                        && crate::accelerator::cuda_ops_available()
                        && super::cuda_qwen4_fast_enabled()));
            if !defer_mid_prefill_top_up {
                if adapter.layer_kv_pool().is_all_shared() {
                    // On macOS `StorageModeShared`, pin `Arc<PhysicalBlock>` descriptors
                    // and offload `read_block_all_layers_into` onto `qwen4-prefix-parker`.
                    // Pass `gpu_already_synced = false`: Metal `DirectIdentity` and
                    // `write_window_kv` use `async_eval` and clear dirty flags before GPU
                    // completion, so `PoolBlocks::begin` must run one checked stream sync
                    // whenever an uncached block is newly pinned.
                    disk.top_up_shared(seq, adapter, false);
                } else {
                    disk.top_up(seq, adapter);
                }
            }
        }
        self.telemetry.sync(states);
        states.bump_probe_generation();
        tracing::debug!(
            target: "mlx_core::qwen4_exp::prefix",
            seq,
            row,
            checkpoint = point.checkpoint,
            head = point.head,
            is_media = cell_is_media,
            states = states.store.bytes().entries,
            bytes = states.store.bytes().state_bytes,
            "published a stored state"
        );
        submitted_cell_gpu
    }

    /// Whether Design B (pass-invariant BF16 block keys + rolling decode
    /// checkpoint capture + turn-end promotion to RAM/SSD) is active.
    ///
    /// Enabled on direct BF16 paged CUDA (`!host_has_metal() && cuda_ops_available()`)
    /// when native MTP is off (`!self.has_mtp`). Metal prefill checkpoints are
    /// separate (see [`Self::metal_single_pass_prefix_enabled`]), and Metal
    /// INT8 + DFlash2 rolling decode checkpoints have their own gate.
    pub fn design_b_bf16_enabled(&self) -> bool {
        !crate::accelerator::host_has_metal()
            && crate::accelerator::cuda_ops_available()
            && self.decoder.paged.is_some()
            && self.decoder.weights.plan.direct
            && !self.decoder.weights.plan.partial_direct_gate
            && self
                .decoder
                .weights
                .live
                .promotions
                .load(std::sync::atomic::Ordering::Acquire)
                == 0
            && self.decoder.host_prefill_scratch.is_none()
            && matches!(
                self.decoder.config.kv_format,
                crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
            )
            && !self.has_mtp
    }

    /// Whether the loaded model is structurally eligible for Metal INT8
    /// decode-prefix checkpoints (load-invariant: independent of per-turn
    /// `exclusive_turn` and active-row media metadata so prefix block keys
    /// stay consistent across concurrent, exclusive, and media turns).
    fn metal_int8_decode_prefix_capable(&self) -> bool {
        crate::accelerator::host_has_metal()
            && self.decoder.paged.is_some()
            && self.decoder.weights.plan.direct
            && !self.decoder.weights.plan.partial_direct_gate
            && self
                .decoder
                .weights
                .live
                .promotions
                .load(std::sync::atomic::Ordering::Acquire)
                == 0
            && self.decoder.host_prefill_scratch.is_none()
            && !self.has_mtp
            && self.draft.is_some()
            && matches!(
                self.decoder.config.kv_format,
                crate::transformer::KvFormat::Int8
            )
            && self.decoder.prefill_slice_size() > 0
            && self
                .decoder
                .prefill_slice_size()
                .is_multiple_of(prefix_state::BLOCK_ROWS)
            && self.decoder.config.indexer_compress_ratio > 0
            && prefix_state::BLOCK_ROWS.is_multiple_of(self.decoder.config.indexer_compress_ratio)
    }

    /// Whether the Metal INT8 decode-prefix checkpoints are active.
    ///
    /// This is the direct Metal counterpart of the Design B rolling decode
    /// checkpoint path. It is intentionally text/DFlash2-only, requires an
    /// intact paged direct store, uses pass-invariant token block keys (the
    /// target block keys must match a future prompt that contains the
    /// generated tokens). Ineligible loads keep the prompt-only reuse path.
    pub(super) fn metal_int8_decode_prefix_enabled(&self) -> bool {
        self.metal_int8_decode_prefix_capable()
            && !self.exclusive_turn
            && self.decoder.media_digests.is_empty()
            && !self.decoder.has_media_rope()
    }

    /// Union of the CUDA Design B gate and the Metal INT8 decode-prefix gate.
    /// All rolling-checkpoint store/preflight/capture/promote sites use this
    /// predicate; the two gates themselves stay mutually exclusive by backend
    /// and KV format.
    pub(super) fn decode_checkpoint_enabled(&self) -> bool {
        self.design_b_bf16_enabled() || self.metal_int8_decode_prefix_enabled()
    }

    /// Whether single-pass Metal prefill checkpointing is active: omits
    /// `<|im_start|>assistant` cuts from pass boundaries, walks pass ends from
    /// `cached`, uses pass-invariant block keys, and captures any interior
    /// `replay` checkpoint in-kernel via versioned `*_ckpt` Metal entrypoints.
    ///
    /// Metal `KvFormat::Int8` quantizes each token/head independently (no
    /// cross-token block quantization), so pass-invariant prefix reuse across
    /// kernel widths has bounded ~1 BF16-ULP equivalence (matching `qwen3_5`,
    /// `inkling2`, and CUDA Design B; verified by
    /// `metal_int8_cross_width_shared_leading_block_restore_parity`).
    pub fn metal_single_pass_prefix_enabled(&self) -> bool {
        let c = &self.decoder.config;
        crate::accelerator::host_has_metal()
            && crate::engine::persistence::compiled_forward_backend_available()
            && crate::kernels::qwen4::metal::qwen4_metal_prefill_ckpt_supported()
            && self.decoder.paged.is_some()
            && self.decoder.weights.plan.direct
            && !self.decoder.weights.plan.partial_direct_gate
            && self
                .decoder
                .weights
                .live
                .promotions
                .load(std::sync::atomic::Ordering::Acquire)
                == 0
            && self.decoder.host_prefill_scratch.is_none()
            && !self.has_mtp
            && self.decoder.gguf()
            && self.decoder.weights.embedding_is_bf16()
            && self.decoder.prefill_slice_size() > 0
            && self
                .decoder
                .prefill_slice_size()
                .is_multiple_of(prefix_state::BLOCK_ROWS)
            && c.linear_conv_kernel_dim == 4
            && c.gdn_metal_heads_supported()
            && c.hc_count == 4
            && c.ple_conv_kernel_size == 4
            && c.ngram_size == 3
            && c.hidden_size > 0
            && c.hidden_size <= 4096
            && c.hidden_size.is_multiple_of(64)
            && c.indexer_compress_ratio > 0
            && prefix_state::BLOCK_ROWS.is_multiple_of(c.indexer_compress_ratio)
    }

    /// Whether single-pass CUDA Design B prefill checkpointing is active: omits
    /// `<|im_start|>assistant` cuts from pass boundaries, walks pass ends from
    /// `cached`, uses pass-invariant block keys, and captures any interior
    /// `replay` checkpoint in-kernel via CUDA GDN + PLE checkpoint paths.
    pub fn cuda_single_pass_prefix_enabled(&self) -> bool {
        let c = &self.decoder.config;
        self.design_b_bf16_enabled()
            && super::cuda_qwen4_fast_enabled()
            && self.decoder.weights.embedding_is_bf16()
            && self.decoder.prefill_slice_size() > 0
            && self
                .decoder
                .prefill_slice_size()
                .is_multiple_of(prefix_state::BLOCK_ROWS)
            && c.linear_conv_kernel_dim == 4
            && c.linear_key_head_dim == 128
            && c.linear_value_head_dim == 128
            && c.linear_num_key_heads > 0
            && c.linear_num_value_heads > 0
            && c.linear_num_value_heads
                .is_multiple_of(c.linear_num_key_heads)
            && c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.0
            && c.indexer_compress_ratio > 0
            && prefix_state::BLOCK_ROWS.is_multiple_of(c.indexer_compress_ratio)
    }

    /// Whether single-pass interior-checkpoint prefill is active (Metal or
    /// CUDA Design B).
    pub fn single_pass_prefix_enabled(&self) -> bool {
        self.metal_single_pass_prefix_enabled() || self.cuda_single_pass_prefix_enabled()
    }

    pub fn pass_invariant_text_keys_enabled(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(v) = TEST_PASS_INVARIANT_TEXT_KEYS_OVERRIDE.with(std::cell::Cell::get) {
            return v
                && self.decoder.paged.is_some()
                && !self.has_mtp
                && self
                    .decoder
                    .weights
                    .live
                    .promotions
                    .load(std::sync::atomic::Ordering::Acquire)
                    == 0;
        }
        self.design_b_bf16_enabled()
            || self.metal_single_pass_prefix_enabled()
            || self.metal_int8_decode_prefix_capable()
    }

    /// Whether an active multi-sequence `SsdKvPool` is eligible to publish and
    /// reuse pass-invariant 1,024-token content-addressed prefix slabs & cells.
    ///
    /// Note: [`Self::pass_invariant_text_keys_enabled`] requires
    /// `self.decoder.paged.is_some()` (for `LayerKVPool` keying and migration),
    /// whereas an active `SsdKvPool` has `decoder.paged == None` and runs on
    /// Metal `KvFormat::Int8` (per-token/per-head quantization). Fails closed
    /// when weight residency was degraded/promoted, `host_prefill_scratch` is
    /// active, native MTP is enabled, or KV format is not Metal `Int8`.
    fn ssd_kv_prefix_publish_capable(&self) -> bool {
        crate::accelerator::host_has_metal()
            && self.decoder.ssd_kv.is_some()
            && self.ssd_kv_owner.is_none()
            && !self.has_mtp
            && matches!(
                self.decoder.config.kv_format,
                crate::transformer::KvFormat::Int8
            )
            && !self.decoder.weights.plan.partial_direct_gate
            && self
                .decoder
                .weights
                .live
                .promotions
                .load(std::sync::atomic::Ordering::Acquire)
                == 0
            && self.decoder.host_prefill_scratch.is_none()
            && self.decoder.prefill_slice_size() > 0
            && self
                .decoder
                .prefill_slice_size()
                .is_multiple_of(prefix_state::BLOCK_ROWS)
            && self.decoder.config.indexer_compress_ratio > 0
            && prefix_state::BLOCK_ROWS.is_multiple_of(self.decoder.config.indexer_compress_ratio)
    }

    fn rolling_checkpoint_referenced(
        &self,
        id: EntryId,
        publication: u64,
        skip_seq: Option<SeqId>,
    ) -> bool {
        self.prefix_states
            .decode_tracks
            .iter()
            .any(|(&seq, track)| {
                Some(seq) != skip_seq
                    && track
                        .checkpoint
                        .is_some_and(|(cid, cpub, _)| cid == id && cpub == publication)
            })
            || self
                .prefix_states
                .turns
                .values()
                .any(|turn| turn.checkpoint == Some(id))
    }

    fn retirable_rolling_checkpoint(&self, seq: SeqId) -> Option<(EntryId, u64)> {
        self.prefix_states
            .decode_tracks
            .get(&seq)
            .and_then(|t| t.checkpoint)
            .and_then(|(old_id, old_pub, _)| {
                if self.rolling_checkpoint_referenced(old_id, old_pub, Some(seq)) {
                    return None;
                }
                self.prefix_states
                    .store
                    .get(old_id)
                    .filter(|e| {
                        e.publication() == old_pub
                            && e.checkpoint()
                            && e.ram().is_some()
                            && !self.prefix_states.store.in_use(e.mark())
                    })
                    .map(|e| {
                        let dw = self.prefix_states.entry_draft_window_bytes(old_id);
                        (old_id, e.state_bytes().saturating_add(dw))
                    })
            })
    }

    fn retire_rolling_decode_checkpoint(&mut self, id: EntryId, publication: u64) {
        if self.rolling_checkpoint_referenced(id, publication, None) {
            return;
        }
        let had_ram = self
            .prefix_states
            .store
            .get(id)
            .is_some_and(|entry| entry.ram().is_some());
        let should_remove = self.prefix_states.store.get(id).is_some_and(|entry| {
            entry.publication() == publication
                && entry.checkpoint()
                && !self.prefix_states.store.in_use(entry.mark())
        });
        if should_remove && self.prefix_states.store.remove(id) {
            self.prefix_states.remove_entry_draft_window(id);
            self.prefix_states.remove_entry_timestamp(id);
            if had_ram {
                self.prefix_states.counters.ram_dropped =
                    self.prefix_states.counters.ram_dropped.saturating_add(1);
            }
            self.prefix_states.counters.retired += 1;
            self.prefix_states.bump_probe_generation();
        }
    }

    /// Drop `seq`'s rolling decode tracker and retire any unpromoted rolling
    /// `StateClass::Checkpoint` without touching published prefill / `BP1` /
    /// `BP2` anchors.
    pub fn discard_bf16_decode_checkpoint(&mut self, seq: SeqId) {
        self.prefix_states.decode_chains.remove(&seq);
        if let Some(track) = self.prefix_states.decode_tracks.remove(&seq)
            && let Some((cp_id, cp_pub, _)) = track.checkpoint
        {
            self.retire_rolling_decode_checkpoint(cp_id, cp_pub);
            self.telemetry.sync(&self.prefix_states);
        }
    }

    /// Incrementally build or extend the text-only block-hash chain for `seq`
    /// up to `depth` tokens (`depth` must be a non-zero multiple of
    /// `BLOCK_ROWS` with `self.decoder.history.len() >= depth`).
    ///
    /// - Requires `self.active_seq == Some(seq)` so `self.decoder.history`
    ///   belongs to `seq`.
    /// - Only reuses a cached prefix in `self.prefix_states.decode_chains[seq]`
    ///   while it matches `adapter.request_tokens()` (preventing stale hashes
    ///   across rollbacks or uncommitted speculative probes).
    /// - Only writes back to `self.prefix_states.decode_chains[seq]` when
    ///   `commit == true` AND `adapter.request_tokens()[..depth]` matches
    ///   `self.decoder.history[..depth]`.
    fn compute_decode_checkpoint_chain(
        &mut self,
        seq: SeqId,
        depth: usize,
        salt: u64,
        commit: bool,
    ) -> Option<Vec<u64>> {
        let bs = prefix_state::BLOCK_ROWS;
        if self.active_seq != Some(seq)
            || depth == 0
            || !depth.is_multiple_of(bs)
            || self.decoder.history.len() < depth
        {
            return None;
        }
        let blocks = depth / bs;
        let history = &self.decoder.history[..depth];
        let req_tokens = self
            .decoder
            .paged
            .as_ref()
            .filter(|a| a.active_seq_id() == Some(seq))
            .map(|a| a.request_tokens())?;
        if commit && (req_tokens.len() < depth || req_tokens[..depth] != *history) {
            return None;
        }
        let turn_seed: Option<Vec<u64>> = self
            .prefix_states
            .turns
            .get(&seq)
            .filter(|turn| {
                !turn.is_media
                    && turn.salt == salt
                    && !turn.chain.is_empty()
                    && turn.chain.len() <= blocks
                    && turn.keys.iter().all(Vec::is_empty)
                    && turn.lineage.len() >= turn.chain.len() * bs
                    && history[..turn.chain.len() * bs] == turn.lineage[..turn.chain.len() * bs]
            })
            .map(|turn| turn.chain.clone());

        let mut chain = match self.prefix_states.decode_chains.get(&seq) {
            Some((cached_salt, cached_chain))
                if *cached_salt == salt
                    && !cached_chain.is_empty()
                    && cached_chain.len() <= blocks
                    && cached_chain.len() * bs <= req_tokens.len()
                    && req_tokens[..cached_chain.len() * bs]
                        == history[..cached_chain.len() * bs] =>
            {
                cached_chain.clone()
            }
            _ => Vec::new(),
        };
        if chain.is_empty() {
            if let Some(seed) = turn_seed {
                chain = seed;
            } else {
                chain = mlx_paged_attn::chain_hashes(history, bs as u32, &[], salt);
            }
        }
        if chain.len() < blocks {
            let prev_blocks = chain.len();
            chain.reserve(blocks - prev_blocks);
            let mut parent = chain.last().copied().unwrap_or(0);
            for block_tokens in history[prev_blocks * bs..].chunks_exact(bs) {
                let hash = mlx_paged_attn::hash_tokens(block_tokens, parent, &[]);
                chain.push(hash);
                parent = hash;
            }
        }
        if chain.len() != blocks {
            return None;
        }
        if commit {
            self.prefix_states
                .decode_chains
                .insert(seq, (salt, chain.clone()));
        }
        Some(chain)
    }

    /// Confirm that every GPU operation backing a Metal INT8 rolling decode
    /// checkpoint `Cell` (quantization, deep copies, or GDN replay-settle) has
    /// executed and completed cleanly before registering its KV blocks in
    /// `BlockAllocator` or publishing it into `prefix_states.store`.
    ///
    /// Leaves CUDA Design B untouched.
    fn confirm_metal_decode_checkpoint_cell(&self, cell: &prefix_state::Cell) -> Result<()> {
        if !self.metal_int8_decode_prefix_enabled() {
            return Ok(());
        }
        let refs: Vec<&MxArray> = cell.arrays().collect();
        if !refs.is_empty() {
            MxArray::eval_arrays_with_context(&refs, "qwen4::prefix::decode_checkpoint")?;
        }
        // Decode checkpoints execute exclusively on the active GPU stream
        // (`default(Gpu)`): checked-sync only the active stream instead of
        // also emitting an empty `Stream::generation()` synchronize CB.
        crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked(
            "qwen4::prefix::decode_checkpoint::sync",
        )?;
        Ok(())
    }

    /// Transient FP32 GDN replay peak bytes allocated on Metal when confirming
    /// a lazy INT8 decode checkpoint cell whose graph includes an unsettled
    /// Metal deferred GDN replay (`metal_pending_gdn` armed, unevaluated lazy
    /// `caches[i].recurrent` from `settle_metal_pending_gdn`, or a partial-
    /// boundary `cell_from_prepared_commit_with_flush` replay).
    ///
    /// Returns `0` on CUDA Design B so CUDA admission stays untouched.
    fn metal_checkpoint_replay_peak_bytes(&self, assume_replay: bool) -> u64 {
        if !self.metal_int8_decode_prefix_enabled() {
            return 0;
        }
        let has_replay = assume_replay
            || self.decoder.has_any_metal_pending_gdn()
            || self
                .decoder
                .caches
                .iter()
                .any(|c| c.recurrent().is_some_and(|r| !r.is_available()));
        if has_replay {
            super::memory::row_state_bytes(&self.decoder.config)
        } else {
            0
        }
    }

    /// Checked variant of [`Self::store_bf16_decode_checkpoint`]: confirms any
    /// Metal INT8 checkpoint `Cell` GPU work before registering committed KV
    /// blocks or inserting into `prefix_states.store`, returning `Err` so
    /// callers can quarantine the sequence without publishing unconfirmed state.
    pub(super) fn store_bf16_decode_checkpoint_checked(
        &mut self,
        seq: SeqId,
        depth: usize,
        cell: prefix_state::Cell,
    ) -> Result<()> {
        self.store_bf16_decode_checkpoint_checked_inner(seq, depth, cell, false)
    }

    pub(super) fn store_bf16_decode_checkpoint_checked_inner(
        &mut self,
        seq: SeqId,
        depth: usize,
        cell: prefix_state::Cell,
        assume_replay: bool,
    ) -> Result<()> {
        use crate::models::qwen3_5::dflash2_state::store::{Lineage, StateClass, lineage_bytes};
        if !self.decode_checkpoint_enabled()
            || depth == 0
            || !depth.is_multiple_of(prefix_state::BLOCK_ROWS)
        {
            return Ok(());
        }
        let Some(track) = self.prefix_states.decode_tracks.get(&seq).copied() else {
            return Ok(());
        };
        if !track.reuse
            || track.is_media
            || track
                .checkpoint
                .is_some_and(|(_, _, prev_depth)| depth <= prev_depth)
        {
            return Ok(());
        }
        let blocks = depth / prefix_state::BLOCK_ROWS;
        let grid = self.decoder.prefill_slice_size();
        if self.active_seq != Some(seq) || self.decoder.history.len() < depth {
            return Ok(());
        }
        {
            let Some(adapter) = self.decoder.paged.as_ref() else {
                return Ok(());
            };
            if adapter.active_seq_id() != Some(seq)
                || adapter.request_tokens().len() < depth
                || adapter.request_tokens()[..depth] != self.decoder.history[..depth]
            {
                return Ok(());
            }
            self.prefix_states.prune(adapter, grid);
        }
        let Some(chain) = self.compute_decode_checkpoint_chain(seq, depth, track.salt, true) else {
            return Ok(());
        };
        // Check for an existing RAM entry on this lineage BEFORE evicting any
        // victims so a duplicate lineage never evicts useful peer/cached state
        // or the shared checkpoint itself.
        let lineage = Lineage {
            tokens: &self.decoder.history[..depth],
            extra_keys: &[],
            salt: track.salt,
        };
        let (_, on_block) = self.prefix_states.store.locate_with_chain(lineage, &chain);
        if let Some(existing_id) = on_block
            && let Some((existing_pub, is_cp)) = self
                .prefix_states
                .store
                .get(existing_id)
                .filter(|e| e.ram().is_some())
                .map(|e| (e.publication(), e.checkpoint()))
        {
            if !is_cp {
                return Ok(());
            }
            if self.metal_int8_decode_prefix_enabled()
                && let Err(err) =
                    crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                        "qwen4::prefix::decode_checkpoint::sync",
                    )
            {
                self.prefix_states
                    .discard_unverified_device_draft_windows_for_stream(Stream::default(
                        crate::accelerator::default_stream_device(),
                    ));
                self.prefix_states
                    .discard_unverified_device_draft_windows_for_stream(Stream::generation());
                return Err(err);
            }
            let registered = self.decoder.paged.as_mut().is_some_and(|adapter| {
                register_committed_blocks_incremental(adapter, depth, &[], track.salt, &chain)
            });
            if !registered {
                self.prefix_states.counters.refused_register += 1;
                return Ok(());
            }
            drop(cell);
            self.prefix_states.store.reuse(existing_id, true);
            self.prefix_states
                .touch_entry(existing_id, std::time::Instant::now());
            let old = self
                .prefix_states
                .decode_tracks
                .get_mut(&seq)
                .and_then(|t| t.checkpoint.replace((existing_id, existing_pub, depth)));
            if let Some((old_id, old_pub, _)) = old
                && old_id != existing_id
            {
                self.retire_rolling_decode_checkpoint(old_id, old_pub);
            }
            self.telemetry.sync(&self.prefix_states);
            return Ok(());
        }
        let cell_bytes =
            super::memory::state_bytes(&self.decoder.config, depth as u64, grid as u64, false);
        let has_live_draft_window = self
            .prefix_states
            .draft_windows
            .get(&seq)
            .is_some_and(|w| w.end() as usize == depth && w.end() > w.begin());
        let dw_bytes = if has_live_draft_window {
            self.expected_draft_window_bytes(false)
        } else {
            0
        };
        let need = cell_bytes
            .saturating_add(lineage_bytes(depth, blocks))
            .saturating_add(dw_bytes);
        let retirable = self.retirable_rolling_checkpoint(seq);
        let retiring_id = retirable.map(|(id, _)| id);
        let own_retired_for = |victims: &[EntryId]| -> u64 {
            retirable
                .filter(|(old_id, _)| !victims.contains(old_id))
                .map_or(0, |(_, bytes)| bytes)
        };
        let metal_lazy_cell = self.metal_int8_decode_prefix_enabled();
        let replay_peak = self.metal_checkpoint_replay_peak_bytes(assume_replay);
        let (idle_victims, victims) =
            match self.plan_state_room_with_live(seq, need, retiring_id, |victims, ram_freed| {
                if metal_lazy_cell {
                    // On Metal, `cell` is lazy and has not allocated GPU memory
                    // yet; price both peak active need (including unsettled FP32
                    // GDN replay outputs kept live beside the quantized cell)
                    // and steady-state net growth before confirming it so late
                    // refusal drops `cell` without submitting any GPU work.
                    let total_freed = ram_freed.saturating_add(own_retired_for(victims));
                    let peak_need = need.saturating_add(replay_peak);
                    let host_net = need.saturating_sub(total_freed).saturating_add(replay_peak);
                    let cell_net = cell_bytes.saturating_sub(total_freed);
                    self.state_fits_live_for_store(peak_need, host_net, cell_net)
                } else {
                    true
                }
            }) {
                StateRoomPlan::Ready {
                    idle_victims,
                    victims,
                    ..
                } => (idle_victims, victims),
                StateRoomPlan::RefusedRoom => {
                    self.prefix_states.counters.refused_room += 1;
                    return Ok(());
                }
                StateRoomPlan::RefusedLive => {
                    self.prefix_states.counters.refused_live += 1;
                    return Ok(());
                }
            };
        if !metal_lazy_cell && !self.state_fits_live_for_store(0, 0, 0) {
            // On CUDA, `cell` is already allocated in `anonymous_active_memory()`
            // (and preflighted before allocation); verify current live headroom
            // without double-charging `need`.
            self.prefix_states.counters.refused_live += 1;
            return Ok(());
        }
        if let Err(err) = self.confirm_metal_decode_checkpoint_cell(&cell) {
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(Stream::default(
                    crate::accelerator::default_stream_device(),
                ));
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(Stream::generation());
            return Err(err);
        }
        {
            let Some(adapter) = self.decoder.paged.as_mut() else {
                return Ok(());
            };
            let registered =
                register_committed_blocks_incremental(adapter, depth, &[], track.salt, &chain);
            if !registered {
                self.prefix_states.counters.refused_register += 1;
                return Ok(());
            }
        }
        self.evict_planned_idle_rows(seq, &idle_victims);
        let draft_capture = if has_live_draft_window {
            self.draft_window_geometry()
                .and_then(|(w, s)| self.current_draft_fusion_fingerprint().map(|fp| (w, s, fp)))
        } else {
            None
        };
        let states = &mut self.prefix_states;
        for victim in victims {
            states.release(victim);
        }
        let lineage = Lineage {
            tokens: &self.decoder.history[..depth],
            extra_keys: &[],
            salt: track.salt,
        };
        let (_, on_block) = states.store.locate_with_chain(lineage, &chain);
        let disk_only =
            on_block.filter(|&id| states.store.get(id).is_some_and(|e| e.ram().is_none()));
        let (id, is_new) = if let Some(id) = disk_only {
            states.store.promote(id, cell);
            states.store.reuse(id, true);
            (id, true)
        } else {
            match states
                .store
                .insert_with_chain(lineage, chain, cell, StateClass::Checkpoint)
            {
                Ok(inserted) => (inserted.id, inserted.new),
                Err(_) => {
                    states.counters.refused_register += 1;
                    return Ok(());
                }
            }
        };
        states.touch_entry(id, std::time::Instant::now());
        if let Some((width, slots, fusion_fp)) = draft_capture
            && let Some((stored_dw, _)) =
                detach_stored_draft_window_at(states, seq, depth, width, slots, fusion_fp)
        {
            states.set_entry_stored_draft_window(id, stored_dw);
        }
        let Some((pub_id, is_cp)) = states
            .store
            .get(id)
            .map(|e| (e.publication(), e.checkpoint()))
        else {
            return Ok(());
        };
        if is_new {
            states.counters.published += 1;
            states.bump_probe_generation();
        }
        let old = states.decode_tracks.get_mut(&seq).and_then(|t| {
            if is_cp {
                t.checkpoint.replace((id, pub_id, depth))
            } else {
                t.checkpoint.take()
            }
        });
        if let Some((old_id, old_pub, _)) = old
            && old_id != id
        {
            self.retire_rolling_decode_checkpoint(old_id, old_pub);
        }
        self.telemetry.sync(&self.prefix_states);
        Ok(())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn store_bf16_decode_checkpoint_checked_for_test(
        &mut self,
        seq: SeqId,
        depth: usize,
        cell: prefix_state::Cell,
    ) -> Result<()> {
        self.store_bf16_decode_checkpoint_checked(seq, depth, cell)
    }

    /// Store a pre-captured rolling decode `Cell` (Design B BF16 CUDA or the
    /// Metal INT8 decode-prefix feature) at `depth` (must be a positive
    /// multiple of `BLOCK_ROWS = 32`) as a disposable
    /// `StateClass::Checkpoint`, registering blocks `0..depth/32` and retiring
    /// only this turn's previous rolling decode checkpoint.
    pub(super) fn store_bf16_decode_checkpoint(
        &mut self,
        seq: SeqId,
        depth: usize,
        cell: prefix_state::Cell,
    ) {
        if let Err(err) = self.store_bf16_decode_checkpoint_checked(seq, depth, cell) {
            if self.metal_int8_decode_prefix_enabled() {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    depth,
                    error = %err,
                    "failed to confirm decode checkpoint GPU work; skipping publication and quarantining seq"
                );
                crate::array::synchronize();
                self.decoder.mark_tree_commit_failed(seq, err.reason);
            } else {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    depth,
                    error = %err,
                    "failed to store Design B decode checkpoint; skipping optional checkpoint"
                );
            }
        }
    }

    /// Mid-decode rolling decode-checkpoint stride: 512 tokens
    /// (`16 * BLOCK_ROWS`, matching one prefill slice) on both live CUDA and
    /// live Metal to cut mid-decode checkpoint captures and syncs by 16x vs
    /// `BLOCK_ROWS = 32` (4x vs 128) while bounding cold post-eviction tail
    /// replay to <512 tokens. Tests and turn-close exact captures keep
    /// `BLOCK_ROWS = 32`.
    #[inline]
    pub(super) fn bf16_decode_checkpoint_stride() -> usize {
        if !cfg!(any(test, feature = "test-hooks")) {
            16 * prefix_state::BLOCK_ROWS
        } else {
            prefix_state::BLOCK_ROWS
        }
    }

    /// Preflight room & live memory headroom BEFORE allocating a ~115 MiB
    /// Design B `Cell` (`decoder.cell`, `cell_from_tree_prefix`, or
    /// `cell_from_prepared_commit`). Accounts for any existing rolling
    /// checkpoint still held live while the new cell is allocated.
    pub fn preflight_bf16_decode_checkpoint(&mut self, seq: SeqId, depth: usize) -> bool {
        self.preflight_bf16_decode_checkpoint_inner(seq, depth, false)
    }

    pub(super) fn preflight_bf16_decode_checkpoint_inner(
        &mut self,
        seq: SeqId,
        depth: usize,
        assume_replay: bool,
    ) -> bool {
        use crate::models::qwen3_5::dflash2_state::store::lineage_bytes;
        if !self.decode_checkpoint_enabled()
            || depth == 0
            || !depth.is_multiple_of(prefix_state::BLOCK_ROWS)
        {
            return false;
        }
        let Some(track) = self.prefix_states.decode_tracks.get(&seq).copied() else {
            return false;
        };
        if !track.reuse
            || track.is_media
            || track
                .checkpoint
                .is_some_and(|(_, _, prev_depth)| depth <= prev_depth)
        {
            return false;
        }
        let grid = self.decoder.prefill_slice_size();
        if let Some(adapter) = self.decoder.paged.as_ref() {
            self.prefix_states.prune(adapter, grid);
        } else {
            return false;
        }
        let blocks = depth / prefix_state::BLOCK_ROWS;
        if let Some(chain) = self.compute_decode_checkpoint_chain(seq, depth, track.salt, false) {
            use crate::models::qwen3_5::dflash2_state::store::Lineage;
            let lineage = Lineage {
                tokens: &self.decoder.history[..depth],
                extra_keys: &[],
                salt: track.salt,
            };
            let (_, on_block) = self.prefix_states.store.locate_with_chain(lineage, &chain);
            if on_block.is_some_and(|id| {
                self.prefix_states
                    .store
                    .get(id)
                    .is_some_and(|e| e.ram().is_some() && !e.checkpoint())
            }) {
                return false;
            }
        }
        let cell_bytes =
            super::memory::state_bytes(&self.decoder.config, depth as u64, grid as u64, false);
        let dw_bytes = if self
            .prefix_states
            .draft_windows
            .get(&seq)
            .is_some_and(|w| w.end() as usize == depth && w.end() > w.begin())
        {
            self.expected_draft_window_bytes(false)
        } else {
            0
        };
        let need = cell_bytes
            .saturating_add(lineage_bytes(depth, blocks))
            .saturating_add(dw_bytes);
        let replay_peak = self.metal_checkpoint_replay_peak_bytes(assume_replay);
        let retirable = self.retirable_rolling_checkpoint(seq);
        let retiring_id = retirable.map(|(id, _)| id);
        let own_retired_for = |victims: &[EntryId]| -> u64 {
            retirable
                .filter(|(old_id, _)| !victims.contains(old_id))
                .map_or(0, |(_, bytes)| bytes)
        };
        // Check transient MLX active peak (`need`, plus unsettled Metal FP32
        // GDN replay outputs when a lazy replay is pending) before allocating
        // `Cell`, while pricing steady-state host and GPU cell growth net of
        // planned RAM victims and same-turn rolling checkpoint retirement.
        match self.plan_state_room_with_live(seq, need, retiring_id, |victims, ram_freed| {
            let total_freed = ram_freed.saturating_add(own_retired_for(victims));
            let peak_need = need.saturating_add(replay_peak);
            let host_net = need.saturating_sub(total_freed).saturating_add(replay_peak);
            let cell_net = cell_bytes.saturating_sub(total_freed);
            self.state_fits_live_for_store(peak_need, host_net, cell_net)
        }) {
            StateRoomPlan::Ready { .. } => true,
            StateRoomPlan::RefusedRoom => {
                self.prefix_states.counters.refused_room += 1;
                self.telemetry.sync(&self.prefix_states);
                false
            }
            StateRoomPlan::RefusedLive => {
                self.prefix_states.counters.refused_live += 1;
                self.telemetry.sync(&self.prefix_states);
                false
            }
        }
    }

    fn seq_needs_rolling_decode_checkpoint(&self, seq: SeqId) -> bool {
        if !self.decode_checkpoint_enabled() {
            return false;
        }
        let depth = if self.active_seq == Some(seq) {
            self.decoder.history.len()
        } else if let Some(state) = self.rows.get(&seq) {
            state.history().len()
        } else {
            return false;
        };
        if depth == 0 || !depth.is_multiple_of(Self::bf16_decode_checkpoint_stride()) {
            return false;
        }
        self.prefix_states.decode_tracks.get(&seq).is_some_and(|t| {
            t.reuse && !t.is_media && t.checkpoint.is_none_or(|(_, _, prev)| depth > prev)
        })
    }

    fn maybe_capture_bf16_decode_checkpoint_with_stride_checked(
        &mut self,
        seq: SeqId,
        stride: usize,
    ) -> Result<()> {
        if !self.decode_checkpoint_enabled() || self.active_seq != Some(seq) {
            return Ok(());
        }
        let depth = self.decoder.history.len();
        if depth == 0 || !depth.is_multiple_of(stride) {
            return Ok(());
        }
        let assume_replay = self.metal_checkpoint_replay_peak_bytes(false) > 0;
        if !self.preflight_bf16_decode_checkpoint_inner(seq, depth, assume_replay) {
            return Ok(());
        }
        let grid = self.decoder.prefill_slice_size();
        let Some(cell) = (if self.metal_int8_decode_prefix_enabled() {
            self.decoder.cell_lazy(grid)?
        } else {
            self.decoder.cell(grid)?
        }) else {
            return Ok(());
        };
        self.store_bf16_decode_checkpoint_checked_inner(seq, depth, cell, assume_replay)
    }

    pub(super) fn maybe_capture_bf16_decode_checkpoint_checked(
        &mut self,
        seq: SeqId,
    ) -> Result<()> {
        self.maybe_capture_bf16_decode_checkpoint_with_stride_checked(
            seq,
            Self::bf16_decode_checkpoint_stride(),
        )
    }

    fn maybe_capture_bf16_decode_checkpoint_with_stride(&mut self, seq: SeqId, stride: usize) {
        if let Err(err) = self.maybe_capture_bf16_decode_checkpoint_with_stride_checked(seq, stride)
        {
            if self.metal_int8_decode_prefix_enabled() {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    error = %err,
                    "failed to capture or confirm decode checkpoint; skipping publication and quarantining seq"
                );
                crate::array::synchronize();
                self.decoder.mark_tree_commit_failed(seq, err.reason);
            } else {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    error = %err,
                    "failed to capture Design B decode checkpoint; skipping optional checkpoint"
                );
            }
        }
    }

    /// Fast O(1) decode-step hook: if `seq` is currently right on a rolling
    /// checkpoint boundary deeper than its previous rolling decode checkpoint,
    /// capture a standalone `Cell` and store it as `StateClass::Checkpoint`.
    pub fn maybe_capture_bf16_decode_checkpoint(&mut self, seq: SeqId) {
        self.maybe_capture_bf16_decode_checkpoint_with_stride(
            seq,
            Self::bf16_decode_checkpoint_stride(),
        );
    }

    /// Exact 32-token (`BLOCK_ROWS`) boundary capture used at turn close so
    /// turns ending on any 32-token multiple publish their deepest block.
    fn maybe_capture_bf16_decode_checkpoint_exact(&mut self, seq: SeqId) {
        self.maybe_capture_bf16_decode_checkpoint_with_stride(seq, prefix_state::BLOCK_ROWS);
    }

    /// Turn-end promotion for rolling decode checkpoints: validates the deepest
    /// rolling `StateClass::Checkpoint`, promotes it to durable
    /// `StateClass::Ordinary`,
    /// ensures its KV blocks are registered, and extends SSD write-behind
    /// (`disk.start` + `disk.published` + `disk.top_up`). Retires unpromoted
    /// checkpoints on `reuse == false` or stale mismatch.
    ///
    /// Returns `(promoted_id, capture_failed)` where `capture_failed` is `true`
    /// when the turn-close exact-boundary capture/GPU confirmation failed and
    /// live state must be invalidated rather than parked warm.
    fn promote_bf16_decode_checkpoint_on_close(
        &mut self,
        seq: SeqId,
        reuse: bool,
    ) -> (Option<EntryId>, bool) {
        let mut capture_failed = false;
        if reuse
            && self.decode_checkpoint_enabled()
            && let Err(err) = self.maybe_capture_bf16_decode_checkpoint_with_stride_checked(
                seq,
                prefix_state::BLOCK_ROWS,
            )
        {
            if self.metal_int8_decode_prefix_enabled() {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    error = %err,
                    "failed to capture or confirm exact decode checkpoint on turn close; retiring rolling checkpoint and invalidating live state"
                );
                crate::array::synchronize();
                capture_failed = true;
            } else {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    error = %err,
                    "failed to capture exact Design B decode checkpoint on turn close; preserving live state and promoting any prior rolling checkpoint"
                );
            }
        }
        self.prefix_states.decode_chains.remove(&seq);
        let Some(track) = self.prefix_states.decode_tracks.remove(&seq) else {
            return (None, capture_failed);
        };
        let Some((cp_id, cp_pub, depth)) = track.checkpoint else {
            return (None, capture_failed);
        };
        if capture_failed
            || !reuse
            || !track.reuse
            || track.is_media
            || !self.decode_checkpoint_enabled()
        {
            self.retire_rolling_decode_checkpoint(cp_id, cp_pub);
            self.telemetry.sync(&self.prefix_states);
            return (None, capture_failed);
        }
        let valid_meta = (|| {
            let entry = self.prefix_states.store.get(cp_id)?;
            if entry.publication() != cp_pub
                || entry.salt() != track.salt
                || entry.depth() != depth
                || entry.ram().is_none()
            {
                return None;
            }
            if depth == 0 || !depth.is_multiple_of(prefix_state::BLOCK_ROWS) {
                return None;
            }
            let adapter = self.decoder.paged.as_ref()?;
            let req_tokens = adapter.request_tokens();
            if req_tokens.len() < depth || &req_tokens[..depth] != entry.tokens() {
                return None;
            }
            let blocks = depth / prefix_state::BLOCK_ROWS;
            // `HybridStateStore::push_entry` trims trailing empty per-block
            // extra keys, so Design B BF16 text entries store `extra_keys == &[]`.
            // Re-pad to `blocks` before registering committed KV blocks and
            // handing the chain to `PrefixDisk`.
            let mut extra_keys = entry.extra_keys().to_vec();
            if extra_keys.len() > blocks {
                return None;
            }
            extra_keys.resize(blocks, Vec::new());
            Some((
                entry.tokens().to_vec(),
                extra_keys,
                entry.chain().to_vec(),
                entry.salt(),
            ))
        })();
        let Some((tokens, extra_keys, chain, salt)) = valid_meta else {
            self.retire_rolling_decode_checkpoint(cp_id, cp_pub);
            self.telemetry.sync(&self.prefix_states);
            return (None, false);
        };
        let registered = self.decoder.paged.as_mut().is_some_and(|adapter| {
            register_committed_blocks_incremental(adapter, depth, &extra_keys, salt, &chain)
        });
        if !registered {
            self.retire_rolling_decode_checkpoint(cp_id, cp_pub);
            self.telemetry.sync(&self.prefix_states);
            return (None, false);
        }
        // Promote disposable Checkpoint -> durable Ordinary RAM state.
        self.prefix_states.store.reuse(cp_id, false);
        self.prefix_states
            .touch_entry(cp_id, std::time::Instant::now());
        self.prefix_states.bump_probe_generation();
        let grid = self.decoder.prefill_slice_size();
        if let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut()) {
            disk.drops(memory_drops(&self.prefix_states.counters));
            disk.start(seq, &tokens, &extra_keys, &chain, salt, grid);
            disk.published(
                &self.prefix_states.store,
                seq,
                depth,
                None,
                Some(cp_id),
                false,
            );
            disk.top_up(seq, adapter);
        }
        self.telemetry.sync(&self.prefix_states);
        tracing::debug!(
            target: "mlx_core::qwen4_exp::prefix",
            seq,
            depth,
            "promoted rolling decode checkpoint on turn close"
        );
        (Some(cp_id), false)
    }

    /// The groups the scheduler pins a prompt's prefill to as whole slices
    /// (`prompt_tokens`, `cached_prefix` of them cached): a direct fill's
    /// one group; capped groups on a store whose slots can miss only while
    /// the turn is the only one open, so other turns' prefill rows keep
    /// alternating pass by pass.
    pub(super) fn scheduled_group(
        &self,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> Option<super::decoder::GroupLimit> {
        if self.media_prefill.is_some()
            || self.decoder.has_media_rope()
            || !self.decoder.media_digests.is_empty()
        {
            return None;
        }
        let limit = self.decoder.group_limit(
            cached_prefix as usize,
            prompt_tokens.saturating_sub(cached_prefix) as usize,
        )?;
        let lone = self.open_turns.len() <= 1 && !self.exclusive_turn;
        lone.then_some(limit)
    }

    /// Whether a lone scheduled multi-seq `SsdKvPool` turn (`seq`) can run
    /// zero-extra-RAM whole-prompt layer-grouped prefill.
    pub(super) fn eligible_scheduled_ssd_kv_layer_prefill(
        &self,
        seq: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> bool {
        if cached_prefix != 0 || prompt_tokens == 0 {
            return false;
        }
        let lone = !self.exclusive_turn && self.open_turns.iter().all(|&id| id == seq);
        if !lone || self.ssd_kv_owner.is_some() {
            return false;
        }
        let seq_history_empty = if self.active_seq == Some(seq) {
            self.decoder.history.is_empty()
        } else {
            self.rows
                .get(&seq)
                .is_none_or(|state| state.history().is_empty())
        };
        if !seq_history_empty {
            return false;
        }
        if self.media_prefill.is_some()
            || self.media_specs.contains_key(&seq)
            || self.mtp_tracking(seq)
            || self.mtp.has_owner(seq)
            || self.prefix_states.turns.contains_key(&seq)
        {
            return false;
        }
        self.decoder
            .ssd_kv_layer_prefill_eligible_for(seq, prompt_tokens as usize)
    }

    fn flush_ssd_kv_final_dirty(
        &mut self,
        seq: SeqId,
        flush_policy: SsdKvFinalFlushPolicy,
    ) -> Result<()> {
        if self.ssd_kv_owner.is_none()
            && let Some(ssd_kv) = &mut self.decoder.ssd_kv
            && ssd_kv.has_seq(seq)
        {
            match flush_policy {
                SsdKvFinalFlushPolicy::Unbounded => {
                    ssd_kv.flush_completed_dirty_aligned_for_seq(seq)?;
                }
                SsdKvFinalFlushPolicy::BudgetedNonBlocking { deadline } => {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    if !remaining.is_zero() {
                        ssd_kv.flush_completed_dirty_aligned_for_seq_budgeted(
                            seq,
                            Some(remaining),
                            true,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn paged_prefill_with_options(
        &mut self,
        tokens: &[u32],
        next_hint: &[u32],
        project_final: bool,
        total_prompt_len: usize,
        stream: Stream,
        flush_policy: SsdKvFinalFlushPolicy,
    ) -> Result<Option<MxArray>> {
        record_base_gpu_stream(Stream::default(DeviceType::Gpu));
        self.confirm_pending_tree_commit_for_peer(
            self.active_seq,
            "qwen4::decoder::paged_prefill",
        )?;
        if let Some(active) = self.active_seq {
            self.decoder.check_tree_commit_failed(active)?;
        }
        let base = self.decoder.history.len();
        if let Some(cache_salt) = self.media_prefill.as_ref().map(|media| media.cache_salt) {
            if let Err(err) = self.prepare_media_suffix_embeddings(base, tokens, cache_salt) {
                stream.synchronize();
                if let Some(adapter) = &mut self.decoder.paged {
                    drain_paged_writes_before_release(adapter);
                } else {
                    if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                        ssd_kv.discard_pending_gpu_writes();
                    }
                    synchronize_gpu_streams();
                }
                stream.synchronize();
                return Err(err);
            }
            if let Some(media) = self.media_prefill.as_mut() {
                media.raw_images.clear();
            }
        }
        let seq = self.active_seq.unwrap_or(0);
        let skip_before =
            self.draft_tap_skip_before_row_for_range(seq, base, Some(total_prompt_len));
        self.decoder.set_hidden_taps_skip_before_row(skip_before);
        let capture_mode = if self.mtp_tracking(seq) {
            super::decoder::ChunkHiddenCapture::ContiguousWindow
        } else {
            super::decoder::ChunkHiddenCapture::Off
        };
        let prev_capture = self.decoder.set_capture_chunk_hidden(capture_mode);
        let result = {
            let _cuda_graphs_guard = (tokens.len() > 1 && super::cuda_qwen4_fast_enabled())
                .then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
            let _context = crate::stream::StreamContext::new(stream);
            (|| -> Result<Option<MxArray>> {
                let base = self.decoder.history.len();
                let grid = self.decoder.prefill_slice_size();
                let limit = self
                    .decoder
                    .group_limit(base, tokens.len())
                    .unwrap_or(super::decoder::GroupLimit::Windows(1));
                let text_group_ok = self.media_prefill.is_none()
                    && !self.decoder.has_media_rope()
                    && self.decoder.media_digests.is_empty();
                let runs = self
                    .prefix_states
                    .turns
                    .get(&seq)
                    .filter(|turn| text_group_ok && !turn.is_media)
                    .map(|turn| turn.runs(base, base + tokens.len(), grid, limit));
                let logits = if let Some(runs) = runs {
                    // Group mode follows the direct-fill state at execution time; a
                    // group holds only whole windows of the turn's passes.
                    let mut logits = None;
                    for run in runs {
                        let (from, to) = (run[0].0, run[run.len() - 1].1);
                        let is_final_run = to == base + tokens.len();
                        let group =
                            run.len() > 1 && self.decoder.group_limit(from, to - from).is_some();
                        logits = Some(if group {
                            let group_skip = self.draft_tap_skip_before_row_for_range(
                                seq,
                                from,
                                Some(total_prompt_len),
                            );
                            self.decoder.set_hidden_taps_skip_before_row(group_skip);
                            let windows: Vec<&[u32]> = run
                                .iter()
                                .map(|&(start, end)| &tokens[start - base..end - base])
                                .collect();
                            let logits = self.prefill_group_run(
                                seq,
                                &windows,
                                project_final && is_final_run,
                            )?;
                            let cut_ok = self
                                .prefix_states
                                .turns
                                .get(&seq)
                                .is_some_and(|turn| turn.cold_pass(from, to));
                            if self.should_capture_draft_window(seq) {
                                let passes = self.decoder.take_hidden_taps();
                                let queued =
                                    self.record_taps_range_to_draft_window(seq, &passes, from, to);
                                if !self.stream_prefill_taps_to_draft_archive(seq, &passes) {
                                    self.record_earlier_draft_taps(seq, passes);
                                }
                                self.reach_prefix_point(seq, to, cut_ok);
                                if queued {
                                    self.flush_live_draft_window_async(seq);
                                }
                            } else {
                                if self.draft_archive_streaming_enabled(seq) {
                                    let passes = self.decoder.take_hidden_taps();
                                    if !passes.is_empty()
                                        && !self.stream_prefill_taps_to_draft_archive(seq, &passes)
                                    {
                                        self.record_earlier_draft_taps(seq, passes);
                                    }
                                }
                                self.reach_prefix_point(seq, to, cut_ok);
                            }
                            logits
                        } else {
                            let run_next = if is_final_run { next_hint } else { &[] };
                            self.prefill_windows(
                                seq,
                                tokens,
                                from - base,
                                to - base,
                                run_next,
                                project_final,
                                total_prompt_len,
                                flush_policy,
                            )?
                        });
                    }
                    logits.ok_or_else(|| Error::from_reason("Qwen4 empty paged prefill"))?
                } else if text_group_ok
                    && let Some(limit) = self.decoder.group_limit(base, tokens.len())
                {
                    self.prefill_group_part(seq, tokens, limit, project_final)?
                } else {
                    self.prefill_windows(
                        seq,
                        tokens,
                        0,
                        tokens.len(),
                        next_hint,
                        project_final,
                        total_prompt_len,
                        flush_policy,
                    )?
                };
                self.close_prefill_owner(seq);
                if project_final {
                    Ok(Some(logits.squeeze(Some(&[1]))?))
                } else {
                    Ok(None)
                }
            })()
        };
        self.decoder.set_capture_chunk_hidden(prev_capture);
        self.decoder.set_hidden_taps_skip_before_row(None);
        if result.is_err() {
            let _ = self.decoder.take_prefill_ckpt();
            if let Some(turn) = self.prefix_states.turns.get_mut(&seq) {
                turn.single_pass_ckpt = false;
            }
            if let Some(adapter) = &mut self.decoder.paged {
                stream.synchronize();
                drain_paged_writes_before_release(adapter);
                stream.synchronize();
            } else if self.decoder.ssd_kv.is_some() {
                if let Err(sync_err) =
                    crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                        stream,
                        "qwen4::paged_prefill::error_cleanup_stream",
                    )
                    .and_then(|()| {
                        crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                            "qwen4::paged_prefill::error_cleanup",
                        )
                    })
                {
                    if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                        ssd_kv.latch_gpu_fault(&sync_err);
                    }
                    self.clear_ssd_prefix_cells();
                }
                if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                    ssd_kv.discard_pending_gpu_writes();
                }
                synchronize_gpu_streams();
                stream.synchronize();
            } else {
                stream.synchronize();
                synchronize_gpu_streams();
                stream.synchronize();
            }
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(stream);
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(Stream::default(
                    crate::accelerator::default_stream_device(),
                ));
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(Stream::generation());
        } else if !crate::accelerator::host_has_metal()
            && !crate::engine::persistence::compiled_forward_backend_available()
            && super::cuda_qwen4_fast_enabled()
        {
            // On Windows WDDM CUDA, when `CacheLimitCoordinator` already caps
            // MLX's `BufferCache` to the steady working ceiling (<= 4 GiB),
            // `CudaAllocator::free()` evicts stale entries incrementally into
            // the warm CUDA mempool; skip intermediate mid-prefill trims and
            // run the safety-backstop trim at the final prefill slice.
            let skip_mid_prefill_wddm_trim = cfg!(target_os = "windows")
                && !project_final
                && crate::cache_limit::coordinator()
                    .active_cap_bytes()
                    .is_some_and(|cap| {
                        cap > 0
                            && (cap as u64) <= crate::array::memory::WIN_WDDM_CUDA_WORKING_CAP_BYTES
                    });
            if !skip_mid_prefill_wddm_trim {
                crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
            }
        }
        result
    }

    /// Routes either a single contiguous `[1, tokens.len(), 4H]` window or a
    /// slice of per-row `[1, 1, 4H]` views to the MTP observer.
    fn observe_mtp_chunk(&mut self, seq: SeqId, tokens: &[u32], hidden: &[MxArray]) -> Result<()> {
        if hidden.len() == 1
            && hidden[0].ndim()? == 3
            && hidden[0].shape_at(0)? == 1
            && hidden[0].shape_at(1)? as usize == tokens.len()
        {
            self.observe_mtp_window(seq, tokens, &hidden[0])
        } else {
            self.observe_mtp(seq, tokens, hidden)
        }
    }

    /// Layer-major groups of at most `limit`'s windows over `tokens`, the
    /// last with the tail, observed by the MTP owner per window: a prompt
    /// without a text turn.
    fn prefill_group_part(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        limit: super::decoder::GroupLimit,
        project_final: bool,
    ) -> Result<MxArray> {
        let (windows, tail) = self.decoder.group_windows(tokens);
        let groups: Vec<_> = windows.chunks(limit.per_group()).collect();
        let tracking = self.mtp_tracking(seq);
        let mut logits = None;
        for (k, group) in groups.iter().enumerate() {
            let last = k + 1 == groups.len();
            let group_tail = if last { tail } else { &[] };
            let (group_logits, views) =
                self.decoder
                    .prefill_group(group, group_tail, project_final && last, tracking)?;
            logits = Some(group_logits);
            if tracking {
                for (window, hidden) in group.iter().zip(&views) {
                    self.observe_mtp_chunk(seq, window, hidden)?;
                }
            }
            if self.draft_archive_streaming_enabled(seq) {
                let passes = self.decoder.take_hidden_taps();
                if !passes.is_empty() && !self.stream_prefill_taps_to_draft_archive(seq, &passes) {
                    self.record_earlier_draft_taps(seq, passes);
                }
            }
        }
        if tracking && !tail.is_empty() {
            let hidden = std::mem::take(&mut self.decoder.last_chunk_hidden);
            self.observe_mtp_chunk(seq, tail, &hidden)?;
        }
        logits.ok_or_else(|| Error::from_reason("Qwen4 empty paged prefill"))
    }

    /// One layer-major group over a run of the turn's passes, observed by
    /// the MTP owner per pass.
    fn prefill_group_run(&mut self, seq: SeqId, windows: &[&[u32]], last: bool) -> Result<MxArray> {
        let tracking = self.mtp_tracking(seq);
        let (logits, views) = self.decoder.prefill_group(windows, &[], last, tracking)?;
        if tracking {
            for (window, hidden) in windows.iter().zip(&views) {
                self.observe_mtp_chunk(seq, window, hidden)?;
            }
        }
        Ok(logits)
    }

    /// Clear `ssd_prefix_cells` and bump `probe_generation` if any entry went.
    fn clear_ssd_prefix_cells(&mut self) {
        if !self.ssd_prefix_cells.is_empty() {
            self.ssd_prefix_cells.clear();
            self.prefix_states.bump_probe_generation();
        }
    }

    /// RAM budget for `SsdPrefixCellStore`: up to `state_room().min(256 MiB)`.
    /// `state_room()` already excludes weights, prefill scratch, `SsdKvPool`,
    /// and all active lanes' recurrent states (while `prefix_states` is empty
    /// whenever `SsdKvPool` is active), so `--max-memory 31G` with 4 concurrent
    /// lanes fits all 4 subagent tips + 1 shared anchor simultaneously while
    /// `reclaim_for_scheduled_state` still reclaims on demand.
    pub fn ssd_prefix_cell_budget_bytes(&self) -> u64 {
        let room = self.state_room();
        if room == 0 {
            return 0;
        }
        room.min(256 << 20)
    }

    /// Prospective RAM budget for `SsdPrefixCellStore` under the target
    /// `SsdKvPool` plan before `LayerKVPool` is swapped out. Mirrors
    /// [`Self::ssd_prefix_cell_budget_bytes`] (including honoring test
    /// `room_override`), capped at `256 MiB`.
    fn ssd_prefix_cell_budget_bytes_for_plan(&self, expected_ssd_total_bytes: u64) -> u64 {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(room) = self.prefix_states.room_override {
            return room.min(256 << 20);
        }
        let c = &self.decoder.config;
        let held = self.live_state_held_bytes();
        let pool = super::memory::PoolCharge {
            total_blocks: 1,
            max_blocks: 1,
            physical_block_bytes: expected_ssd_total_bytes,
            growth_copy_bytes: 0,
        };
        super::memory::live_state_room(
            self.memory_plan.dynamic_budget_bytes,
            super::memory::prefill_scratch(
                c,
                self.decoder.prefill_chunk_size,
                self.decoder.context_window,
            ),
            &pool,
            held,
        )
        .min(256 << 20)
    }

    /// Unseal any sealed slabs in `SsdKvPool` (both unpinned cached slabs AND
    /// pinned slabs whose cell was evicted under memory reclaim) that are no
    /// longer referenced by any live entry in `ssd_prefix_cells`.
    /// Prunes dead cells FIRST so orphaned tail slabs of a partially-reclaimed
    /// chain are not shielded by a dead multi-slab cell.
    /// O(1) fast path with zero GPU syncs when no sealed slabs exist.
    fn prune_orphaned_ssd_kv_slabs(&mut self) {
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref()
            && self.ssd_prefix_cells.prune_dead(ssd_kv) > 0
        {
            self.prefix_states.bump_probe_generation();
        }
        let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() else {
            return;
        };
        if ssd_kv.sealed_slab_count() == 0
            || ssd_kv.is_gpu_faulted()
            || ssd_kv.in_layer_prefill()
            || !ssd_kv.has_normal_kv_planes()
        {
            return;
        }
        let live_slabs = self.ssd_prefix_cells.referenced_slabs();
        let unsealed_pinned = ssd_kv.unseal_unbacked_pinned_slabs(&live_slabs);
        if unsealed_pinned > 0 {
            tracing::debug!(
                target: "mlx_core::qwen4_exp::ssd_kv",
                unsealed_pinned,
                "unsealed pinned SsdKvPool slabs with no backing prefix cell"
            );
            self.prefix_states.bump_probe_generation();
        }
        if ssd_kv.cached_unpinned_slab_count() == 0 {
            return;
        }
        match ssd_kv.unseal_orphaned_cached_slabs(&live_slabs) {
            Ok(unsealed) if unsealed > 0 => {
                tracing::debug!(
                    target: "mlx_core::qwen4_exp::ssd_kv",
                    unsealed,
                    "unsealed orphaned cached SsdKvPool slabs with no backing prefix cell"
                );
                self.prefix_states.bump_probe_generation();
            }
            Ok(_) => {}
            Err(err) => {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::ssd_kv",
                    error = %err,
                    "failed to unseal orphaned cached SsdKvPool slabs"
                );
            }
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn prune_orphaned_ssd_kv_slabs_for_test(&mut self) {
        self.prune_orphaned_ssd_kv_slabs();
    }

    /// Whether an active idle multi-sequence `SsdKvPool` has neither live
    /// sequences nor usable cached prefix slabs+cells and should tear down back
    /// to `LayerKVPool`.
    fn should_deactivate_idle_multi_seq_ssd_kv(&mut self) -> bool {
        if self.ssd_kv_owner.is_some() || !self.open_turns.is_empty() {
            return false;
        }
        let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() else {
            return false;
        };
        if self.ssd_prefix_cells.prune_dead(ssd_kv) > 0 {
            self.prefix_states.bump_probe_generation();
        }
        ssd_kv.active_seq_count() == 0
            && (ssd_kv.cached_unpinned_slab_count() == 0 || self.ssd_prefix_cells.is_empty())
    }

    /// Pure in-memory read-only lookup returning the deepest intact durable
    /// non-media text prefix entry in `self.disk` (`prefix_disk`) covering a
    /// strict prefix of `tokens` under `salt` (`0` if none matches). Used when
    /// an idle multi-seq `SsdKvPool` misses so we only deactivate `SsdKvPool`
    /// back to `LayerKVPool` when an intact `ssd_state` match strictly deeper
    /// than `self.ssd_prefix_cells.max_cached_row()` awaits.
    fn intact_disk_text_match_depth(&self, seq: SeqId, tokens: &[u32], salt: u64) -> usize {
        let Some(disk) = self.disk.as_ref() else {
            return 0;
        };
        if !disk.is_open() || disk.skips() || tokens.len() <= prefix_state::BLOCK_ROWS {
            return 0;
        }
        let mut best_depth = 0usize;
        let mut pass_keys_lazy: Option<Vec<Vec<u64>>> = None;
        for entry in self.prefix_states.store.entries() {
            let depth = entry.depth();
            if depth <= best_depth
                || entry.salt() != salt
                || entry.ram().is_some()
                || entry.disk().is_none()
                || depth >= tokens.len()
                || prefix_state::is_media_extra_keys(entry.extra_keys())
                || !disk.entry_ssd_intact(entry)
                || !tokens.starts_with(entry.tokens())
            {
                continue;
            }
            if entry.extra_keys().iter().all(Vec::is_empty) {
                best_depth = depth;
                continue;
            }
            let keys = pass_keys_lazy.get_or_insert_with(|| {
                let grid = self.decoder.prefill_slice_size();
                let cuts = prefix_state::boundaries(tokens, &self.prefix_states.open);
                let anchors = self.prefix_states.anchors_for_seq(Some(seq), tokens);
                let pass_cuts = prefix_state::merge_cuts(&cuts, &anchors);
                let ends = prefix_state::pass_ends(tokens.len(), &pass_cuts, |row| {
                    self.decoder.prefill_rows_at(row)
                });
                prefix_state::pass_keys(tokens, &ends, grid)
            });
            let blocks = depth / prefix_state::BLOCK_ROWS;
            if keys.len() >= blocks && keys[..blocks] == entry.extra_keys()[..blocks] {
                best_depth = depth;
            }
        }
        best_depth
    }

    /// Single shared 1,024-token-aligned anchor row for multi-seq `SsdKvPool`:
    /// deepest explicit/structural prefix breakpoint floored to 1,024 strictly
    /// below `aligned_end` (or equal to `aligned_end` if none lies below),
    /// else `10_240` when `aligned_end >= 10_240`, else `8_192` when
    /// `8_192 <= aligned_end < 10_240`.
    fn ssd_kv_shared_anchor_row(
        &self,
        seq: SeqId,
        total_prompt_len: usize,
        full_prompt: Option<&[u32]>,
    ) -> Option<usize> {
        let slab = super::ssd_kv::SSD_KV_SLAB_TOKENS;
        let aligned_end = (total_prompt_len.saturating_sub(1) / slab) * slab;
        if aligned_end < slab {
            return None;
        }
        let mut best_below_end: Option<usize> = None;
        let mut has_at_end = false;
        let mut consider = |row: usize| {
            let floored = (row / slab) * slab;
            if floored >= slab && floored < aligned_end {
                best_below_end = Some(best_below_end.map_or(floored, |cur| cur.max(floored)));
            } else if floored == aligned_end {
                has_at_end = true;
            }
        };
        for &bp in self.prefix_states.seq_prefix_breakpoints(seq) {
            consider(bp as usize);
        }
        if let Some(full) = full_prompt {
            for anchor in self.prefix_states.structural_anchors(full) {
                consider(anchor);
            }
        }
        if let Some(row) = best_below_end {
            return Some(row);
        }
        if has_at_end {
            return Some(aligned_end);
        }
        if aligned_end >= 10_240 {
            Some(10_240)
        } else if aligned_end >= 8_192 {
            Some(8_192)
        } else {
            None
        }
    }

    /// Collect the next 1,024-token slab-aligned publish cut in `(base, aligned_end]`
    /// for multi-seq `SsdKvPool` prefill: at most ONE shared early anchor plus
    /// `aligned_end` (the turn's latest tip).
    fn ssd_kv_next_publish_cut(
        &self,
        seq: SeqId,
        base: usize,
        total_prompt_len: usize,
        full_prompt: Option<&[u32]>,
    ) -> Option<usize> {
        if !self.ssd_kv_prefix_publish_capable()
            || self.ssd_kv_no_publish_seqs.contains(&seq)
            || self.media_prefill.is_some()
            || self.media_specs.contains_key(&seq)
        {
            return None;
        }
        let slab = super::ssd_kv::SSD_KV_SLAB_TOKENS;
        let aligned_end = (total_prompt_len.saturating_sub(1) / slab) * slab;
        if aligned_end < slab || base >= aligned_end {
            return None;
        }
        let mut next = aligned_end;
        if let Some(anchor) = self.ssd_kv_shared_anchor_row(seq, total_prompt_len, full_prompt)
            && anchor > base
            && anchor < next
        {
            next = anchor;
        }
        Some(next)
    }

    fn should_publish_ssd_kv_prefix_at(
        &self,
        seq: SeqId,
        reached: usize,
        total_prompt_len: usize,
        full_prompt: Option<&[u32]>,
    ) -> bool {
        if !self.ssd_kv_prefix_publish_capable()
            || self.ssd_kv_no_publish_seqs.contains(&seq)
            || self.media_prefill.is_some()
            || self.media_specs.contains_key(&seq)
        {
            return false;
        }
        let slab = super::ssd_kv::SSD_KV_SLAB_TOKENS;
        if reached < slab || !reached.is_multiple_of(slab) {
            return false;
        }
        let aligned_end = (total_prompt_len.saturating_sub(1) / slab) * slab;
        if reached > aligned_end {
            return false;
        }
        reached == aligned_end
            || self.ssd_kv_shared_anchor_row(seq, total_prompt_len, full_prompt) == Some(reached)
    }

    fn ssd_kv_layer_prefill_capture_rows(&self, seq: SeqId, tokens: &[u32]) -> Vec<usize> {
        if !self.ssd_kv_prefix_publish_capable()
            || self.ssd_kv_no_publish_seqs.contains(&seq)
            || self.media_prefill.is_some()
            || self.media_specs.contains_key(&seq)
        {
            return Vec::new();
        }
        let budget = self.ssd_prefix_cell_budget_bytes();
        let est_cell_bytes = self.decoder.estimated_ssd_prefix_cell_bytes().max(1);
        if budget < est_cell_bytes {
            return Vec::new();
        }
        // Bound transient captured cells during layer-grouped prefill by both
        // the 2-point cap (`[shared_anchor, aligned_end]`) AND remaining
        // `ssd_prefix_cell_budget_bytes` headroom (since transient captures
        // coexist in RAM alongside existing `self.ssd_prefix_cells` right
        // through `exit_layer_prefill_and_warm()`).
        const MAX_LAYER_PREFILL_CAPTURES: usize = 2;
        let transient_room = budget.saturating_sub(self.ssd_prefix_cells.bytes());
        let max_captures =
            (transient_room / est_cell_bytes).min(MAX_LAYER_PREFILL_CAPTURES as u64) as usize;
        if max_captures == 0 {
            return Vec::new();
        }
        let slab = super::ssd_kv::SSD_KV_SLAB_TOKENS;
        let aligned_end = (tokens.len().saturating_sub(1) / slab) * slab;
        if aligned_end < slab {
            return Vec::new();
        }
        let mut rows = Vec::with_capacity(2);
        if let Some(anchor) = self.ssd_kv_shared_anchor_row(seq, tokens.len(), Some(tokens))
            && anchor < aligned_end
            && max_captures >= 2
        {
            rows.push(anchor);
        }
        rows.push(aligned_end);
        rows
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn ssd_kv_layer_prefill_capture_rows_for_test(
        &self,
        seq: SeqId,
        tokens: &[u32],
    ) -> Vec<usize> {
        self.ssd_kv_layer_prefill_capture_rows(seq, tokens)
    }

    /// Seal `0..row` complete 1,024-token prefix slabs of `seq` in multi-seq
    /// `SsdKvPool` and capture its exact recurrent [`prefix_state::Cell`] into
    /// `self.ssd_prefix_cells` ONLY AFTER both the KV/index GPU writes and the
    /// captured `Cell` arrays have completed a checked GPU sync.
    ///
    /// Returns `Ok(true)` iff slabs/cell were newly published (already
    /// synchronously verified on GPU), `Ok(false)` when skipped or already
    /// cached, or `Err(err)` if GPU eval/checked sync failed (after latching
    /// `ssd_kv.gpu_fault` and clearing `ssd_prefix_cells` without sealing or
    /// inserting).
    fn publish_ssd_kv_prefix_point(
        &mut self,
        seq: SeqId,
        row: usize,
        is_anchor: bool,
    ) -> Result<bool> {
        if !self.ssd_kv_prefix_publish_capable()
            || self.ssd_kv_no_publish_seqs.contains(&seq)
            || self.media_prefill.is_some()
            || self.media_specs.contains_key(&seq)
            || row < super::ssd_kv::SSD_KV_SLAB_TOKENS
            || !row.is_multiple_of(super::ssd_kv::SSD_KV_SLAB_TOKENS)
            || self.decoder.history.len() != row
            || self.decoder.has_media_rope()
            || !self.decoder.media_digests.is_empty()
        {
            return Ok(false);
        }
        let Some(salt) = self
            .decoder
            .ssd_kv
            .as_ref()
            .and_then(|ssd_kv| ssd_kv.seq_salt(seq))
        else {
            return Ok(false);
        };
        let hashes =
            super::ssd_kv::ssd_kv_slab_hashes_for_tokens(salt, &self.decoder.history[..row]);
        let Some(&last_hash) = hashes.last() else {
            return Ok(false);
        };
        let max_bytes = self.ssd_prefix_cell_budget_bytes();
        let est_cell_bytes = self.decoder.estimated_ssd_prefix_cell_bytes().max(1);
        if max_bytes < est_cell_bytes {
            return Ok(false);
        }
        if self
            .decoder
            .ssd_kv
            .as_ref()
            .is_some_and(|s| s.cached_unpinned_slab_count() > 0)
        {
            self.prune_orphaned_ssd_kv_slabs();
        }
        let expected_chain = if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
            if ssd_kv.is_gpu_faulted()
                || !ssd_kv.has_normal_kv_planes()
                || ssd_kv.check_writer_health().is_err()
            {
                return Ok(false);
            }
            if self.ssd_prefix_cells.prune_dead(ssd_kv) > 0 {
                self.prefix_states.bump_probe_generation();
            }
            if self
                .ssd_prefix_cells
                .touch_if_live(salt, row, last_hash, &hashes, ssd_kv, is_anchor)
            {
                return Ok(false);
            }
            let Some((_, expected_chain)) = ssd_kv.seq_prefix_slab_lineage(seq, &hashes) else {
                return Ok(false);
            };
            expected_chain
        } else {
            return Ok(false);
        };
        let mut evicted_or_retired = false;
        let needed_total = self.ssd_prefix_cells.bytes().saturating_add(est_cell_bytes);
        if needed_total > max_bytes {
            // Retire THIS sequence's own superseded non-anchor tip FIRST so
            // advancing a subagent reuses its own slot instead of evicting
            // sibling subagents or the shared anchor.
            let retired = self.ssd_prefix_cells.retire_strict_non_anchor_ancestors(
                salt,
                row,
                &expected_chain,
            );
            if retired > 0 {
                self.prefix_states.bump_probe_generation();
                evicted_or_retired = true;
            }
            let remaining_total = self.ssd_prefix_cells.bytes().saturating_add(est_cell_bytes);
            if remaining_total > max_bytes {
                let freed = self.ssd_prefix_cells.reclaim(remaining_total - max_bytes);
                if freed > 0 {
                    self.prefix_states.bump_probe_generation();
                    evicted_or_retired = true;
                }
            }
        }
        let grid = self.decoder.prefill_slice_size();
        let cell = match self.decoder.cell_for_ssd_kv(grid) {
            Ok(Some(cell)) => cell,
            Ok(None) => {
                if evicted_or_retired {
                    self.prune_orphaned_ssd_kv_slabs();
                }
                return Ok(false);
            }
            Err(err) => {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::ssd_kv",
                    seq,
                    row,
                    error = %err,
                    "failed to capture SsdKvPool recurrent prefix cell; latching GPU fault"
                );
                if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                    ssd_kv.latch_gpu_fault(&err);
                }
                self.clear_ssd_prefix_cells();
                return Err(err);
            }
        };
        let cell_refs: Vec<&MxArray> = cell.arrays().collect();
        if !cell_refs.is_empty()
            && let Err(err) =
                MxArray::eval_arrays_with_context(&cell_refs, "qwen4::ssd_kv::publish_prefix_cell")
        {
            if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                ssd_kv.latch_gpu_fault(&err);
            }
            self.clear_ssd_prefix_cells();
            return Err(err);
        }
        let commit_sync_res = if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
            ssd_kv.sync_all_layers_for_commit("qwen4::ssd_kv::publish_prefix")
        } else {
            return Ok(false);
        };
        if let Err(err) = commit_sync_res {
            if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                ssd_kv.latch_gpu_fault(&err);
            }
            self.clear_ssd_prefix_cells();
            return Err(err);
        }
        let slab_chain = if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
            if ssd_kv.check_writer_health().is_err() {
                return Ok(false);
            }
            match ssd_kv.seal_seq_prefix_slabs(seq, &hashes) {
                Ok(Some(chain)) => chain,
                Ok(None) => {
                    if evicted_or_retired {
                        self.prune_orphaned_ssd_kv_slabs();
                    }
                    return Ok(false);
                }
                Err(err) => {
                    tracing::debug!(
                        target: "mlx_core::qwen4_exp::ssd_kv",
                        seq,
                        row,
                        error = %err,
                        "skipping SsdKvPool prefix slab seal"
                    );
                    if evicted_or_retired {
                        self.prune_orphaned_ssd_kv_slabs();
                    }
                    return Ok(false);
                }
            }
        } else {
            return Ok(false);
        };
        let retired =
            self.ssd_prefix_cells
                .retire_strict_non_anchor_ancestors(salt, row, &slab_chain);
        if retired > 0 {
            evicted_or_retired = true;
        }
        let len_before = self.ssd_prefix_cells.len();
        let inserted = self.ssd_prefix_cells.insert(
            salt,
            row,
            last_hash,
            slab_chain,
            Arc::new(cell),
            is_anchor,
            max_bytes,
        );
        if inserted {
            if self.ssd_prefix_cells.len() <= len_before {
                evicted_or_retired = true;
            }
            self.prefix_states.counters.published += 1;
            self.telemetry.sync(&self.prefix_states);
            self.prefix_states.bump_probe_generation();
        } else {
            evicted_or_retired = true;
        }
        if evicted_or_retired {
            self.prune_orphaned_ssd_kv_slabs();
        }
        Ok(inserted)
    }

    /// Seal slabs and insert recurrent cells captured during
    /// `try_prefill_ssd_kv_layer_grouped_with_captures`.
    fn publish_captured_ssd_kv_layer_prefill_cells(
        &mut self,
        seq: SeqId,
        anchor_row: Option<usize>,
    ) {
        let captured = self.decoder.take_layer_prefill_ssd_cells();
        if captured.is_empty()
            || !self.ssd_kv_prefix_publish_capable()
            || self.ssd_kv_no_publish_seqs.contains(&seq)
            || self.media_prefill.is_some()
            || self.media_specs.contains_key(&seq)
        {
            return;
        }
        let Some(salt) = self
            .decoder
            .ssd_kv
            .as_ref()
            .and_then(|ssd_kv| ssd_kv.seq_salt(seq))
        else {
            return;
        };
        let max_bytes = self.ssd_prefix_cell_budget_bytes();
        if max_bytes == 0 {
            return;
        }
        let mut sync_failed = false;
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
            if ssd_kv.is_gpu_faulted()
                || !ssd_kv.has_normal_kv_planes()
                || ssd_kv.check_writer_health().is_err()
            {
                return;
            }
            if ssd_kv.any_layer_gpu_busy()
                && let Err(err) =
                    ssd_kv.sync_all_layers_for_commit("qwen4::ssd_kv::publish_layer_prefill_cells")
            {
                ssd_kv.latch_gpu_fault(&err);
                sync_failed = true;
            }
        } else {
            return;
        }
        if sync_failed {
            self.clear_ssd_prefix_cells();
            return;
        }
        if self
            .decoder
            .ssd_kv
            .as_ref()
            .is_some_and(|s| s.cached_unpinned_slab_count() > 0)
        {
            self.prune_orphaned_ssd_kv_slabs();
        }
        let mut any_published = false;
        let mut evicted_or_retired = false;
        for (row, cell) in captured {
            if row < super::ssd_kv::SSD_KV_SLAB_TOKENS
                || !row.is_multiple_of(super::ssd_kv::SSD_KV_SLAB_TOKENS)
                || row > self.decoder.history.len()
            {
                continue;
            }
            let hashes =
                super::ssd_kv::ssd_kv_slab_hashes_for_tokens(salt, &self.decoder.history[..row]);
            let Some(&last_hash) = hashes.last() else {
                continue;
            };
            let is_anchor = anchor_row == Some(row);
            let sealed_chain = if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                if self.ssd_prefix_cells.prune_dead(ssd_kv) > 0 {
                    self.prefix_states.bump_probe_generation();
                }
                if self
                    .ssd_prefix_cells
                    .touch_if_live(salt, row, last_hash, &hashes, ssd_kv, is_anchor)
                {
                    continue;
                }
                ssd_kv.seal_seq_prefix_slabs(seq, &hashes).ok().flatten()
            } else {
                None
            };
            if let Some(slab_chain) = sealed_chain {
                let retired = self.ssd_prefix_cells.retire_strict_non_anchor_ancestors(
                    salt,
                    row,
                    &slab_chain,
                );
                if retired > 0 {
                    evicted_or_retired = true;
                }
                let len_before = self.ssd_prefix_cells.len();
                if self.ssd_prefix_cells.insert(
                    salt,
                    row,
                    last_hash,
                    slab_chain,
                    Arc::new(cell),
                    is_anchor,
                    max_bytes,
                ) {
                    if self.ssd_prefix_cells.len() <= len_before {
                        evicted_or_retired = true;
                    }
                    self.prefix_states.counters.published += 1;
                    any_published = true;
                } else {
                    evicted_or_retired = true;
                }
            }
        }
        if evicted_or_retired {
            self.prune_orphaned_ssd_kv_slabs();
        }
        if any_published {
            self.telemetry.sync(&self.prefix_states);
            self.prefix_states.bump_probe_generation();
        }
    }

    /// `tokens[from..to]` one pass at a time, each ending at the turn's next
    /// pass end or where the admitted window, read before every pass, stops
    /// it; the logits of the last pass.
    #[allow(clippy::too_many_arguments)]
    fn prefill_windows(
        &mut self,
        seq: SeqId,
        tokens: &[u32],
        from: usize,
        to: usize,
        next_hint: &[u32],
        project_final: bool,
        total_prompt_len: usize,
        flush_policy: SsdKvFinalFlushPolicy,
    ) -> Result<MxArray> {
        if from == 0
            && to == tokens.len()
            && self.media_prefill.is_none()
            && !self.media_specs.contains_key(&seq)
            && !self.mtp_tracking(seq)
            && !self.mtp.has_owner(seq)
            && !self.prefix_states.turns.contains_key(&seq)
            && (self.ssd_kv_owner.is_some()
                || (!self.exclusive_turn && self.open_turns.iter().all(|&id| id == seq)))
            && self.decoder.can_use_ssd_kv_layer_prefill(tokens)
        {
            let chunk_skip =
                self.draft_tap_skip_before_row_for_range(seq, 0, Some(total_prompt_len));
            self.decoder.set_hidden_taps_skip_before_row(chunk_skip);
            if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref()
                && self.ssd_prefix_cells.prune_dead(ssd_kv) > 0
            {
                self.prefix_states.bump_probe_generation();
            }
            if self.ssd_kv_prefix_publish_capable()
                && !self.ssd_kv_no_publish_seqs.contains(&seq)
                && tokens.len() > super::ssd_kv::SSD_KV_SLAB_TOKENS
            {
                let budget = self.ssd_prefix_cell_budget_bytes();
                let est_cell_bytes = self.decoder.estimated_ssd_prefix_cell_bytes().max(1);
                if budget >= est_cell_bytes && !self.ssd_prefix_cells.is_empty() {
                    let transient_room = budget.saturating_sub(self.ssd_prefix_cells.bytes());
                    if transient_room < est_cell_bytes {
                        let need_free = est_cell_bytes.saturating_sub(transient_room);
                        if self.ssd_prefix_cells.reclaim(need_free) > 0 {
                            self.prefix_states.bump_probe_generation();
                            self.prune_orphaned_ssd_kv_slabs();
                        }
                    }
                }
            }
            let capture_rows = self.ssd_kv_layer_prefill_capture_rows(seq, tokens);
            let anchor_row = self.ssd_kv_shared_anchor_row(seq, tokens.len(), Some(tokens));
            if let Some(logits) = self
                .decoder
                .try_prefill_ssd_kv_layer_grouped_with_captures(
                    tokens,
                    project_final,
                    &capture_rows,
                )?
            {
                // Layer-grouped SSD KV prefill only runs when `seq` has no
                // active prefix-state turn, so hidden taps stay in
                // `self.decoder` for `draft_stepper()` to drain into the lane.
                self.publish_captured_ssd_kv_layer_prefill_cells(seq, anchor_row);
                if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                    ssd_kv.log_phase_delta("prefill_end");
                }
                return Ok(logits);
            }
        }
        let full_prompt =
            (self.decoder.history.is_empty() && from == 0 && to == tokens.len()).then_some(tokens);
        let mut logits = None;
        let mut start = from;
        while start < to {
            let is_media = self.media_prefill.is_some()
                || self.decoder.has_media_rope()
                || !self.decoder.media_digests.is_empty();
            let allow_tiled = !is_media
                || self.decoder.metal_media_tiled_qsa_eligible()
                || self.decoder.cuda_media_tiled_qsa_eligible();
            let window = self
                .decoder
                .prefill_rows_at_mode(self.decoder.history.len(), allow_tiled);
            let base = self.decoder.history.len();
            let planned = self
                .prefix_states
                .turns
                .get(&seq)
                .and_then(|turn| turn.next_end(base))
                .map_or(window, |end| (end - base).min(window));
            let mut end = (start + planned.max(1)).min(to);
            if let Some(cut) =
                self.ssd_kv_next_publish_cut(seq, base, total_prompt_len, full_prompt)
            {
                let cut_local = start.saturating_add(cut - base);
                if cut_local > start && cut_local < end {
                    end = cut_local;
                }
            }
            let chunk = &tokens[start..end];
            let next = if end < tokens.len() {
                &tokens[end..(end + window).min(tokens.len())]
            } else {
                next_hint
            };
            let embeddings = if let Some(media) = &self.media_prefill {
                self.decoder.rope_delta = media.delta;
                self.decoder.media_digests = super::media::digest_words(&media.digests)
                    .ok_or_else(|| {
                        Error::from_reason("Qwen4 failed to extract media digest words")
                    })?;
                self.decoder.media_prompt_len = media.last_image_end;
                let compress_ratio = self.decoder.config.indexer_compress_ratio.max(1);
                let index_clear_row = media.last_image_end.next_multiple_of(compress_ratio);
                if base < index_clear_row {
                    if start == 0 || self.decoder.positions.len() != media.positions.len() {
                        self.decoder.positions = media.positions.clone();
                    }
                } else {
                    self.decoder.positions.clear();
                }
                if base < media.last_image_end {
                    let Some((offset, ref features)) = media.encoded_features else {
                        return Err(Error::from_reason(
                            "Qwen4 media prefill skipped image embeddings before last image end",
                        ));
                    };
                    if offset > base {
                        return Err(Error::from_reason(
                            "Qwen4 media suffix embeddings missed prefill base",
                        ));
                    }
                    super::media::splice_media_slice_embeddings(
                        &mut self.decoder,
                        chunk,
                        &media.image_runs,
                        features,
                        base,
                    )?
                } else {
                    None
                }
            } else if let Some(spec) = self.media_specs.get(&seq)
                && !spec.cached_features.is_empty()
                && base < spec.last_image_end
            {
                super::media::splice_cached_media_slice_embeddings(
                    &mut self.decoder,
                    chunk,
                    spec,
                    base,
                )?
            } else {
                if self
                    .media_specs
                    .get(&seq)
                    .is_some_and(|spec| base < spec.last_image_end)
                {
                    return Err(Error::from_reason(
                        "Qwen4 scheduled cached-media prefill skipped image embeddings before last image end",
                    ));
                }
                None
            };
            let planned_end = base + chunk.len();
            let interior = if embeddings.is_none() {
                self.prefix_states
                    .turns
                    .get(&seq)
                    .and_then(|turn| turn.interior_point(base, planned_end))
            } else {
                None
            };
            if let Some(point) = interior
                && self.has_prefill_ckpt_headroom_for(seq)
            {
                self.decoder.arm_prefill_ckpt(point.row - base);
            }
            let chunk_skip =
                self.draft_tap_skip_before_row_for_range(seq, base, Some(total_prompt_len));
            self.decoder.set_hidden_taps_skip_before_row(chunk_skip);
            let pass_res = self.decoder.prefill_chunk_ahead(
                chunk,
                next,
                embeddings.as_ref(),
                project_final && end == tokens.len(),
            );
            let ckpt_caches = self.decoder.take_prefill_ckpt();
            logits = Some(pass_res?);
            if project_final && end == tokens.len() {
                // Flush completed aligned dirty KV blocks at the post-target-eval
                // boundary BEFORE post-eval MTP/prefix/draft async GPU work is
                // queued on the active stream.
                self.flush_ssd_kv_final_dirty(seq, flush_policy)?;
            }
            if self.mtp_tracking(seq) {
                let hidden = std::mem::take(&mut self.decoder.last_chunk_hidden);
                self.observe_mtp_chunk(seq, chunk, &hidden)?;
            } else if self.mtp.has_owner(seq) {
                self.observe_mtp(seq, chunk, &[])?;
            }
            let reached = base + chunk.len();
            if let Some(media) = self.media_prefill.as_mut() {
                if media.encoded_features.is_some() && reached >= media.last_image_end {
                    media.encoded_features = None;
                }
                let compress_ratio = self.decoder.config.indexer_compress_ratio.max(1);
                let index_clear_row = media.last_image_end.next_multiple_of(compress_ratio);
                if !self.decoder.positions.is_empty() && reached >= index_clear_row {
                    self.decoder.positions.clear();
                }
            } else if let Some(spec) = self.media_specs.get_mut(&seq) {
                if !spec.cached_features.is_empty() && reached >= spec.last_image_end {
                    spec.cached_features.clear();
                }
                let compress_ratio = self.decoder.config.indexer_compress_ratio.max(1);
                let index_clear_row = spec.last_image_end.next_multiple_of(compress_ratio);
                if !self.decoder.positions.is_empty() && reached >= index_clear_row {
                    self.decoder.positions.clear();
                }
            }
            let cut_ok = self
                .prefix_states
                .turns
                .get(&seq)
                .is_some_and(|turn| turn.cold_pass(base, reached));
            if self.should_capture_draft_window(seq) {
                let passes = self.decoder.take_hidden_taps();
                let mut queued = false;
                if let (Some(point), Some(ckpt_caches)) = (interior, ckpt_caches) {
                    queued |= self.record_taps_range_to_draft_window(seq, &passes, base, point.row);
                    self.reach_interior_prefix_point(seq, point.row, cut_ok, ckpt_caches);
                    queued |=
                        self.record_taps_range_to_draft_window(seq, &passes, point.row, reached);
                } else {
                    queued |= self.record_taps_range_to_draft_window(seq, &passes, base, reached);
                }
                if !self.stream_prefill_taps_to_draft_archive(seq, &passes) {
                    self.record_earlier_draft_taps(seq, passes);
                }
                self.reach_prefix_point(seq, reached, cut_ok);
                if queued {
                    self.flush_live_draft_window_async(seq);
                }
            } else {
                if self.draft_archive_streaming_enabled(seq) {
                    let passes = self.decoder.take_hidden_taps();
                    if !passes.is_empty()
                        && !self.stream_prefill_taps_to_draft_archive(seq, &passes)
                    {
                        self.record_earlier_draft_taps(seq, passes);
                    }
                }
                if let (Some(point), Some(ckpt_caches)) = (interior, ckpt_caches) {
                    self.reach_interior_prefix_point(seq, point.row, cut_ok, ckpt_caches);
                }
                self.reach_prefix_point(seq, reached, cut_ok);
            }
            if self.should_publish_ssd_kv_prefix_at(seq, reached, total_prompt_len, full_prompt) {
                let is_anchor = self.ssd_kv_shared_anchor_row(seq, total_prompt_len, full_prompt)
                    == Some(reached);
                let _ = self.publish_ssd_kv_prefix_point(seq, reached, is_anchor)?;
            }
            start = end;
        }
        if project_final
            && to == tokens.len()
            && let Some(ssd_kv) = &mut self.decoder.ssd_kv
        {
            ssd_kv.log_phase_delta("prefill_end");
        }
        logits.ok_or_else(|| Error::from_reason("Qwen4 empty paged prefill"))
    }

    /// The prefill of a text turn reached its prompt's end: an owner the
    /// scheduler did not begin speculation on only recorded the draft
    /// history for the states, which are published by now.
    fn close_prefill_owner(&mut self, seq: SeqId) {
        let done = self
            .prefix_states
            .turns
            .get(&seq)
            .is_some_and(|turn| self.decoder.history.len() >= turn.prompt_len);
        if done && !self.mtp.speculative(seq) {
            self.mtp.forget(seq);
        }
    }

    /// Pick the end row for the next sub-chunk `[sub_start, sub_end)` inside a
    /// scheduled slice `[slice_start, slice_end)`.
    ///
    /// Single-chunk slices (`slice_end - slice_start <= max_resumable`) run
    /// whole unchanged. Multi-chunk slices prefer the turn's next canonical
    /// pass end `turn.next_end(sub_start)` when it fits within `max_resumable`,
    /// falling back to `min(slice_end, sub_start + max_resumable)`.
    #[allow(clippy::too_many_arguments)]
    fn next_resumable_subchunk_end(
        &self,
        seq: SeqId,
        slice_start: usize,
        sub_start: usize,
        slice_end: usize,
        max_resumable: usize,
        total_prompt_len: usize,
        full_prompt: Option<&[u32]>,
    ) -> usize {
        let effective_max = if self.decoder.ssd_kv.is_some() {
            max_resumable.min(self.decoder.prefill_rows_at(sub_start).max(1))
        } else {
            max_resumable
        };
        let base_end = if slice_end.saturating_sub(slice_start) <= effective_max {
            slice_end
        } else {
            let max_end = slice_end.min(sub_start.saturating_add(effective_max.max(1)));
            if let Some(canonical_end) = self
                .prefix_states
                .turns
                .get(&seq)
                .and_then(|turn| turn.next_end(sub_start))
                && canonical_end > sub_start
                && canonical_end <= max_end
            {
                canonical_end
            } else {
                max_end
            }
        };
        if let Some(cut) =
            self.ssd_kv_next_publish_cut(seq, sub_start, total_prompt_len, full_prompt)
            && cut > sub_start
            && cut < base_end
        {
            cut
        } else {
            base_end
        }
    }

    /// Maximum single resumable sub-chunk length for budgeted scheduled prefill.
    fn max_resumable_prefill_chunk(&self) -> usize {
        self.decoder
            .prefill_slice_size()
            .max(super::memory::planned_prefill_chunk(&self.decoder.config))
            .max(super::MAX_PREFILL_CHUNK)
    }

    /// Compute the exact end row of the next scheduled prefill slice following
    /// `end` for `seq`, respecting canonical turn boundaries (`turn.ends`)
    /// when registered and falling back to `end + prefill_slice_size()`.
    fn next_scheduled_prefill_end(&self, seq: SeqId, source_len: usize, end: usize) -> usize {
        self.prefix_states
            .turns
            .get(&seq)
            .and_then(|turn| turn.ends.iter().copied().find(|&e| e > end))
            .unwrap_or_else(|| {
                source_len.min(end.saturating_add(self.decoder.prefill_slice_size()))
            })
            .min(source_len)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_scheduled_prefill_slice_with_flush_policy(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        _base: &Prefix,
        start: usize,
        end: usize,
        generation_stream: Stream,
        _first_chunk: bool,
        flush_policy: SsdKvFinalFlushPolicy,
    ) -> Result<Option<MxArray>> {
        set_last_prefill_slice_synchronized(self, false);
        self.decoder.last_prefill_ple_wait_ns = 0;
        self.check_ssd_kv_slab_headroom(&[(seq_id, end)], "Qwen4::run_scheduled_prefill_slice")?;
        if let Some((owner, pf)) = self.decoder.take_scheduled_chunk_ple()
            && owner == seq_id
            && end.saturating_sub(start) > 1
        {
            self.decoder.install_next_chunk_ple(pf);
        }
        let next_end = self
            .next_scheduled_prefill_end(seq_id, source.len(), end)
            .min(end.saturating_add(self.decoder.prefill_rows_at(end).max(1)));
        let next = &source[end..next_end];
        let project_final = end == source.len();
        let res = self.paged_prefill_with_options(
            &source[start..end],
            next,
            project_final,
            source.len(),
            generation_stream,
            flush_policy,
        );
        match &res {
            Ok(_) => {
                if end < source.len() {
                    if let Some(pf) = self.decoder.take_next_chunk_ple() {
                        self.decoder.set_scheduled_chunk_ple(seq_id, pf);
                    }
                } else {
                    let _ = self.decoder.take_next_chunk_ple();
                    self.decoder.clear_scheduled_chunk_ple_for(seq_id);
                }
            }
            Err(_) => {
                let _ = self.decoder.take_next_chunk_ple();
                self.decoder.clear_scheduled_chunk_ple_for(seq_id);
            }
        }
        if res.is_ok()
            && !crate::accelerator::host_has_metal()
            && !crate::engine::persistence::compiled_forward_backend_available()
            && super::cuda_qwen4_fast_enabled()
        {
            set_last_prefill_slice_synchronized(self, true);
        }
        res
    }

    /// The model's wired lease: the store's budget and the plan's dynamic
    /// budget, which holds the pool, the rows' state and the transient.
    pub fn wired_bytes(&self) -> usize {
        self.decoder
            .weights
            .cache_budget()
            .checked_add(self.memory_plan.dynamic_budget_bytes)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .unwrap_or(usize::MAX)
    }
}

impl HybridSchedulerBackend for Inner {
    type FamilyCommand = std::convert::Infallible;
    type RestoreTicket = NoRestoreTicket;
    type OwnerState = Vec<u32>;
    type StepExecutor<'a> = HybridStepExecutor<'a, Self>;
    const SCHEDULER_NAME: &'static str = "qwen4_exp";
    fn wired_residency(&self) -> Option<Arc<crate::stream::WiredResidency>> {
        self.wired.clone()
    }
    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        self.decoder.paged.as_ref()
    }
    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        self.decoder.paged.as_mut()
    }
    fn scheduler_cache_available(&self) -> bool {
        self.decoder.paged.is_some() || self.decoder.ssd_kv.is_some()
    }
    fn scheduler_block_size(&self) -> Result<u32> {
        if let Some(adapter) = self.decoder.paged.as_ref() {
            return Ok(adapter.block_size());
        }
        if self.decoder.ssd_kv.is_some() {
            return Ok(prefix_state::BLOCK_ROWS as u32);
        }
        Err(Error::from_reason(format!(
            "{} cache manager is unavailable",
            Self::SCHEDULER_NAME
        )))
    }
    fn scheduler_cache_snapshot(&self) -> Result<Option<SchedulerCacheSnapshot>> {
        if let Some(adapter) = self.decoder.paged.as_ref() {
            let blocks = adapter.block_telemetry().map_err(Error::from_reason)?;
            let bytes_per_block = adapter.bytes_per_block().map_err(Error::from_reason)?;
            return Ok(Some(SchedulerCacheSnapshot {
                blocks: BlockTelemetry {
                    total_blocks: blocks.total_blocks,
                    free_blocks: blocks.free_blocks,
                    reclaimable_blocks: blocks.evictable_blocks,
                    allocated_blocks: blocks.allocated_blocks,
                },
                max_total_blocks: blocks.max_total_blocks,
                bytes_per_block,
            }));
        }
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
            const SUBBLOCKS_PER_SCHED_BLOCK: usize =
                prefix_state::BLOCK_ROWS / super::ssd_kv::SSD_KV_PAGE_TOKENS;
            let total_32 = (ssd_kv.virtual_capacity_blocks() / SUBBLOCKS_PER_SCHED_BLOCK) as u32;
            let alloc_32 = (ssd_kv.allocated_virtual_blocks() / SUBBLOCKS_PER_SCHED_BLOCK) as u32;
            let free_32 = total_32.saturating_sub(alloc_32);
            let reclaimable_32 = ((ssd_kv
                .cached_unpinned_slab_count()
                .saturating_mul(super::ssd_kv::SSD_KV_SLAB_BLOCKS))
                / SUBBLOCKS_PER_SCHED_BLOCK) as u32;
            let bytes_per_block = self
                .memory_plan
                .pool
                .as_ref()
                .map(|pool| pool.bytes_per_block)
                .unwrap_or_else(|| {
                    (ssd_kv.num_layers() as u64)
                        .saturating_mul(SUBBLOCKS_PER_SCHED_BLOCK as u64)
                        .saturating_mul(super::ssd_kv::SSD_KV_RECORD_BYTES as u64)
                })
                .max(1);
            return Ok(Some(SchedulerCacheSnapshot {
                blocks: BlockTelemetry {
                    total_blocks: total_32,
                    free_blocks: free_32,
                    reclaimable_blocks: reclaimable_32,
                    allocated_blocks: alloc_32,
                },
                max_total_blocks: total_32,
                bytes_per_block,
            }));
        }
        Ok(None)
    }
    fn scheduler_materialized_blocks(&self, seq_id: SeqId) -> u32 {
        if let Some(adapter) = self.decoder.paged.as_ref() {
            return adapter
                .block_table_for(seq_id)
                .map(|table| table.num_blocks() as u32)
                .unwrap_or(0);
        }
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
            const SCHED_BLOCKS_PER_SLAB: usize = super::ssd_kv::SSD_KV_SLAB_BLOCKS
                / (prefix_state::BLOCK_ROWS / super::ssd_kv::SSD_KV_PAGE_TOKENS);
            return ssd_kv
                .seq_slab_count(seq_id)
                .saturating_mul(SCHED_BLOCKS_PER_SLAB) as u32;
        }
        0
    }
    fn supports_scheduled_speculation(&self) -> bool {
        self.has_mtp || self.draft.is_some()
    }
    /// Metal Qwen4 multi-lane verify trees are validated through 8 lanes;
    /// CUDA keeps the scheduler's 4-lane default.
    fn multi_lane_tree_max_lanes(&self) -> usize {
        if crate::accelerator::host_has_metal() && !super::cuda_qwen4_fast_enabled() {
            8
        } else {
            4
        }
    }
    fn scheduled_draft_allowance(&self, params: &crate::engine::params::ChatParams) -> u32 {
        if self.draft.is_none()
            && self.decoder.weights.inline_mtp_block.is_some()
            && !params.mtp_adaptive_depth
            && crate::sampling::is_greedy_temperature(
                params
                    .sampling_config
                    .and_then(|c| c.temperature)
                    .unwrap_or(1.0),
            )
        {
            return (super::decoder::DRAFT_VERIFY_ROWS - 1) as u32;
        }
        params.mtp_depth as u32
    }
    fn ownerless_session_in_owner_tables(&self) -> bool {
        true
    }
    fn supports_adaptive_scheduled_speculation(&self) -> bool {
        self.has_mtp || self.draft.is_some()
    }
    fn supports_sampled_adaptive_scheduled_speculation(&self) -> bool {
        self.draft.is_some()
    }
    fn scheduled_sampled_rows(&self) -> bool {
        self.draft.is_some() || self.decoder.weights.inline_mtp_block.is_some()
    }
    fn measured_prefill_cut(&self) -> Option<MeasuredConfig> {
        Some(MeasuredConfig {
            native_window: self.decoder.config.served_context_tokens(),
            decode_share: crate::engine::scheduler::DEFAULT_DECODE_SHARE,
        })
    }
    fn complete_scheduled_draft_state(&self, seq_ids: &[SeqId]) -> Result<()> {
        self.complete_draft_state(seq_ids)
    }
    /// A draft's rows come from its own rule, never from a measured cost.
    fn scheduled_verification_budget(
        &mut self,
    ) -> Option<&mut crate::engine::verification_budget::ScheduledVerificationBudget> {
        if self.draft.is_some() {
            return None;
        }
        Some(&mut self.mtp.budget)
    }
    fn begin_scheduled_speculation(&mut self, seq: SeqId, position: u32) -> Result<bool> {
        if self.draft.is_some() {
            return self.begin_draft_turn(seq);
        }
        self.begin_mtp(seq, position)
    }
    fn reserve_scheduled_speculation(&mut self, seq: SeqId, queries: usize) -> Result<bool> {
        self.activate_paged_seq(seq)?;
        if self.decoder.history.len() + queries > self.effective_context_limit() {
            return Ok(false);
        }
        if let Some(adapter) = self.decoder.paged.as_mut() {
            return Ok(adapter.reserve_rows(queries as u32).is_ok());
        }
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
            let cur_len = ssd_kv.seq_len(seq).unwrap_or(self.decoder.history.len());
            let next_len = cur_len.saturating_add(queries);
            if next_len > ssd_kv.max_tokens() as usize {
                return Ok(false);
            }
            return Ok(ssd_kv.slabs_needed_for_len(seq, next_len)
                <= ssd_kv.free_and_reclaimable_slab_count());
        }
        Err(Error::from_reason(
            "Qwen4 speculative reservation has no paged cache",
        ))
    }
    fn propose_scheduled(
        &mut self,
        seq: SeqId,
        anchor: u32,
        cap: usize,
        params: &crate::engine::params::ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<crate::engine::backend::DsparkProposal> {
        self.in_decode_pass(|inner| {
            inner.activate_paged_seq(seq)?;
            if inner.draft.is_some() {
                return inner.propose_draft(seq, anchor, cap, params, rng);
            }
            inner.propose_mtp(seq, anchor, cap, params, rng, confidence)
        })
    }
    fn propose_scheduled_batch(
        &mut self,
        requests: &mut [crate::engine::hybrid_scheduler::ScheduledProposalRequest<'_>],
    ) -> Vec<Result<crate::engine::backend::DsparkProposal>> {
        self.in_decode_pass(|inner| inner.propose_draft_batch(requests))
    }
    fn restore_scheduled_draft_handles(&mut self, seq_id: SeqId) {
        self.restore_draft_handles(seq_id);
    }
    fn finish_scheduled_propose_eval(&mut self) {
        self.note_propose_wave_complete();
    }
    fn abort_scheduled_propose_eval(&mut self) {
        self.clear_pending_propose();
    }
    fn validate_scheduled_verify_row(
        &mut self,
        row: &crate::engine::hybrid_scheduler::ScheduledVerifyRow,
    ) -> Result<()> {
        self.validate_verify_row(row)
    }
    fn supports_greedy_scheduled_decode(&self) -> bool {
        self.decoder.supports_lm_head_greedy()
    }
    fn run_scheduled_decode_greedy(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        let _ = super::weights::maybe_release_pinned_ple_on_critical_pressure();
        let tokens = self.in_decode_pass(|inner| inner.decode_step_rows_greedy(rows))?;
        if !cfg!(any(test, feature = "test-hooks"))
            && crate::accelerator::host_has_metal()
            && (!self.open_turns.is_empty() || self.exclusive_turn)
        {
            self.poll_disk_landings();
        } else {
            self.top_up_disk();
        }
        Ok(tokens)
    }
    fn supports_greedy_scheduled_verify(&self) -> bool {
        self.decoder.supports_lm_head_greedy()
    }
    fn run_scheduled_verify(
        &mut self,
        rows: &[crate::engine::hybrid_scheduler::ScheduledVerifyRow],
    ) -> Result<MxArray> {
        let growths: Vec<(SeqId, usize)> = rows
            .iter()
            .map(|r| {
                (
                    r.seq_id,
                    (r.first_position as usize).saturating_add(r.tokens.len()),
                )
            })
            .collect();
        self.check_ssd_kv_slab_headroom(&growths, "Qwen4::run_scheduled_verify")?;
        self.in_decode_pass(|inner| inner.verify_mtp(rows))
    }
    fn run_scheduled_verify_device(
        &mut self,
        rows: &[crate::engine::hybrid_scheduler::ScheduledVerifyRow],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        if device_draft_ids.iter().any(Option::is_some) {
            return Err(Error::from_reason(
                "qwen4_exp does not support device-resident draft IDs in scheduled verify",
            ));
        }
        let growths: Vec<(SeqId, usize)> = rows
            .iter()
            .map(|r| {
                (
                    r.seq_id,
                    (r.first_position as usize).saturating_add(r.tokens.len()),
                )
            })
            .collect();
        self.check_ssd_kv_slab_headroom(&growths, "Qwen4::run_scheduled_verify_device")?;
        if greedy_argmax {
            self.in_decode_pass(|inner| inner.verify_mtp_greedy(rows))
        } else {
            self.in_decode_pass(|inner| inner.verify_mtp(rows))
        }
    }
    fn commit_scheduled_verify(
        &mut self,
        rows: &[crate::engine::hybrid_scheduler::ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.in_decode_pass(|inner| inner.commit_mtp(rows))
    }
    fn note_scheduled_verify_failed(&mut self, seq_ids: &[SeqId], reason: &str) {
        self.in_decode_pass(|inner| inner.note_mtp_verify_failed(seq_ids, reason));
    }
    fn solo_tree_max_nodes(&self) -> usize {
        if !crate::accelerator::host_has_metal()
            && super::cuda_qwen4_fast_enabled()
            && self.draft.as_ref().is_some_and(|slot| {
                slot.tree_enabled
                    && slot.lookup_enabled
                    && slot.chain32_enabled
                    && slot.tree_fixed_max_nodes.is_none()
            })
        {
            super::decoder::VERIFY_LANE_MAX_TOTAL_ROWS
        } else {
            16
        }
    }
    fn try_verify_scheduled_solo_tree(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        if crate::accelerator::host_has_metal() {
            self.in_decode_pass(|inner| inner.try_verify_scheduled_solo_tree_metal(req))
        } else {
            self.try_verify_scheduled_solo_tree_impl(req)
        }
    }
    fn commit_scheduled_solo_verify_tree(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        if crate::accelerator::host_has_metal() {
            self.in_decode_pass(|inner| {
                inner.commit_scheduled_solo_verify_tree_metal(
                    seq_id,
                    keep_nodes,
                    is_contiguous_prefix,
                    emitted_tokens,
                )
            })
        } else {
            self.commit_scheduled_solo_verify_tree_impl(
                seq_id,
                keep_nodes,
                is_contiguous_prefix,
                emitted_tokens,
                false,
            )
        }
    }
    fn commit_scheduled_solo_verify_tree_with_continue(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
        will_continue: bool,
    ) -> Result<()> {
        if crate::accelerator::host_has_metal() {
            self.in_decode_pass(|inner| {
                inner.commit_scheduled_solo_verify_tree_metal_with_continue(
                    seq_id,
                    keep_nodes,
                    is_contiguous_prefix,
                    emitted_tokens,
                    will_continue,
                )
            })
        } else {
            self.commit_scheduled_solo_verify_tree_impl(
                seq_id,
                keep_nodes,
                is_contiguous_prefix,
                emitted_tokens,
                will_continue,
            )
        }
    }
    fn abort_scheduled_solo_verify_tree(&mut self, seq_id: SeqId) {
        self.abort_scheduled_solo_verify_tree_impl(seq_id);
        self.abort_scheduled_solo_verify_tree_metal(seq_id);
    }
    fn try_verify_scheduled_multi_lane_tree(
        &mut self,
        lanes: &mut [ScheduledMultiLaneTreeLaneRequest<'_>],
    ) -> Result<Option<Vec<Result<ScheduledSoloTreeVerifyResult>>>> {
        if crate::accelerator::host_has_metal() {
            self.try_verify_scheduled_multi_lane_tree_metal(lanes)
        } else {
            self.try_verify_scheduled_multi_lane_tree_impl(lanes)
        }
    }
    fn commit_scheduled_multi_lane_verify_tree(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
    ) -> Result<Vec<Result<()>>> {
        if crate::accelerator::host_has_metal() {
            self.commit_scheduled_multi_lane_verify_tree_metal(commits)
        } else {
            self.commit_scheduled_multi_lane_verify_tree_impl(commits, None)
        }
    }
    fn commit_scheduled_multi_lane_verify_tree_with_continue(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        will_continue: &[bool],
    ) -> Result<Vec<Result<()>>> {
        if crate::accelerator::host_has_metal() {
            self.commit_scheduled_multi_lane_verify_tree_metal_with_continue(commits, will_continue)
        } else {
            self.commit_scheduled_multi_lane_verify_tree_impl(commits, Some(will_continue))
        }
    }
    fn abort_scheduled_multi_lane_verify_tree(&mut self, seq_ids: &[SeqId]) {
        self.abort_scheduled_multi_lane_verify_tree_impl(seq_ids);
        self.abort_scheduled_multi_lane_verify_tree_metal(seq_ids);
    }
    fn release_scheduled_speculation(&mut self, seq: SeqId) {
        set_last_prefill_slice_synchronized(self, false);
        self.clear_pending_propose();
        self.abort_scheduled_solo_verify_tree_impl(seq);
        self.abort_scheduled_solo_verify_tree_metal(seq);
        self.abort_scheduled_multi_lane_verify_tree_impl(&[seq]);
        self.abort_scheduled_multi_lane_verify_tree_metal(&[seq]);
        self.end_draft_turn(seq);
        self.mtp.finish(
            seq,
            (self.active_seq == Some(seq)).then_some(self.decoder.history.len()),
        );
    }
    fn scheduler_capacity(&self) -> usize {
        self.max_lanes.clamp(1, super::MAX_LANES)
    }
    fn scheduled_turn_opened(&mut self, seq: SeqId) {
        self.prefix_states.clear_row_idle(seq);
        self.draft_peer_opened(seq);
        if self.open_turns.insert(seq) {
            self.open_turn();
        }
    }
    fn scheduled_turn_closed(&mut self, seq: SeqId) {
        set_last_prefill_slice_synchronized(self, false);
        if let Some(adapter) = self.decoder.paged.as_ref() {
            self.decoder
                .weights
                .live
                .sync_prefix_cache_evictions(adapter.prefix_cache_evictions());
        }
        self.media_specs.remove(&seq);
        self.prefill_runs.remove(&seq);
        self.prefix_states.clear_seq_prefix_breakpoints(seq);
        self.decoder.clear_scheduled_chunk_ple_for(seq);
        if self.active_seq == Some(seq) {
            let _ = self.decoder.take_prefill_ckpt();
        }
        if let Some(turn) = self.prefix_states.turns.get_mut(&seq) {
            turn.single_pass_ckpt = false;
        }
        self.abort_scheduled_solo_verify_tree_impl(seq);
        self.abort_scheduled_solo_verify_tree_metal(seq);
        self.abort_scheduled_multi_lane_verify_tree_impl(&[seq]);
        self.abort_scheduled_multi_lane_verify_tree_metal(&[seq]);
        self.end_draft_turn(seq);
        self.open_turns.remove(&seq);
        self.active_scheduled_seqs.remove(&seq);
        self.prefix_states
            .note_row_idle(seq, std::time::Instant::now());
        // Defer `close_prefix_turn(seq)` until `finalize_paged_turn` when a
        // Design B BF16 decode track is open OR when `seq` still owns an
        // unconfirmed deferred Metal solo tree commit (so `PrefixDisk::step_now`
        // cannot submit its lazy KV writes before `eval_pending_tree_commit`
        // validates warm-cache reuse). Vacated/aborted turns still close via
        // `release_scheduled_cache`, `preempt_scheduled_cache`,
        // `release_scheduled_recurrent_for`, and `abort_paged_turn`.
        if !self.prefix_states.decode_tracks.contains_key(&seq)
            && !self.decoder.pending_tree_commit_owns(seq)
        {
            let replay_id = self
                .prefix_states
                .turns
                .get(&seq)
                .and_then(|turn| turn.replay.map(|(id, _)| id));
            self.close_prefix_turn_with_final(seq, replay_id);
        }
    }
    fn set_active_scheduled_seqs(&mut self, active: &[SeqId]) {
        self.active_scheduled_seqs.clear();
        self.active_scheduled_seqs.extend(active.iter().copied());
    }
    fn prefill_slice_already_synchronized(&self) -> bool {
        get_last_prefill_slice_synchronized(self)
    }
    fn on_scheduled_prefill_sync_failed(&mut self, stream: Stream) {
        self.discard_unverified_device_draft_windows_after_gpu_failure(Some(stream));
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
            ssd_kv.latch_gpu_fault(&Error::from_reason("scheduled prefill GPU sync failed"));
        }
        if self.decoder.ssd_kv.is_some() {
            self.clear_ssd_prefix_cells();
        }
    }
    fn scheduled_prefix_probe_generation(&self) -> u64 {
        let ssd_epoch = self
            .decoder
            .ssd_kv
            .as_ref()
            .map_or(0, super::ssd_kv::SsdKvPool::slab_eviction_epoch);
        self.prefix_states.probe_generation.wrapping_add(ssd_epoch)
    }
    fn scheduled_prefix_probe(&self, tokens: &[u32], cache_salt: u64) -> u32 {
        self.scheduled_prefix_probe_text(None, tokens, None, cache_salt)
    }
    fn scheduled_prefix_probe_for(&self, seq: SeqId, tokens: &[u32], cache_salt: u64) -> u32 {
        self.scheduled_prefix_probe_with_identity(seq, tokens, None, cache_salt)
    }
    fn scheduled_prefix_probe_with_identity(
        &self,
        seq: SeqId,
        tokens: &[u32],
        tokens_identity: Option<&Arc<()>>,
        cache_salt: u64,
    ) -> u32 {
        if let Some(spec) = self.media_specs.get(&seq) {
            return self
                .probe_stored_media_ram(tokens, cache_salt, spec)
                .map_or(0, |depth| depth as u32);
        }
        self.scheduled_prefix_probe_text(Some(seq), tokens, tokens_identity, cache_salt)
    }
    fn supports_scheduled_cached_media(&self) -> bool {
        self.vision.available() && self.decoder.paged.is_some()
    }
    fn cached_media_digest_limit(
        &self,
        owner_seq: Option<SeqId>,
        is_continue: bool,
        last_message_has_images: bool,
        cache_salt: u64,
    ) -> Option<crate::engine::hybrid_scheduler::CachedMediaDigestLimits> {
        if !self.vision.available() {
            return None;
        }
        let adapter = self.decoder.paged.as_ref()?;
        if is_continue && last_message_has_images {
            return None;
        }
        let has_owner_live = owner_seq.is_some_and(|seq| {
            if !adapter.is_live_for_continue_for(seq)
                || adapter.request_cache_salt_for(seq) != Some(cache_salt)
            {
                return false;
            }
            let digests = if self.active_seq == Some(seq) {
                self.decoder.media_digests.as_slice()
            } else {
                self.rows
                    .get(&seq)
                    .map(super::decoder::DecoderState::media_digests)
                    .unwrap_or(&[])
            };
            !digests.is_empty()
        });
        let has_ram_media = !is_continue && self.has_stored_media_prefix(cache_salt);
        (has_owner_live || has_ram_media).then_some(
            crate::engine::hybrid_scheduler::CachedMediaDigestLimits {
                max_images: super::media::IMAGE_LIMITS.max_images,
                max_bytes_per_image: super::media::IMAGE_LIMITS.max_encoded_bytes,
                max_total_bytes: super::media::IMAGE_LIMITS.max_total_encoded_bytes,
            },
        )
    }
    fn live_media_prefix_compatible(&self, seq: SeqId, tokens: &[u32], cache_salt: u64) -> bool {
        let Some(adapter) = self.decoder.paged.as_ref() else {
            return false;
        };
        if !adapter.is_live_for_continue_for(seq)
            || adapter.request_cache_salt_for(seq) != Some(cache_salt)
        {
            return false;
        }
        let live = if self.active_seq == Some(seq) {
            Some((
                self.decoder.history.as_slice(),
                self.decoder.media_digests.as_slice(),
            ))
        } else {
            self.rows
                .get(&seq)
                .map(|state| (state.history(), state.media_digests()))
        };
        let Some((history, digests)) = live else {
            return false;
        };
        if history.is_empty() || tokens.len() <= history.len() || !tokens.starts_with(history) {
            return false;
        }
        match self.media_specs.get(&seq) {
            Some(spec) => {
                digests == spec.digests.as_slice() && history.len() >= spec.last_image_end
            }
            None => !digests.is_empty(),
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
            || raw_digests.len() > super::media::IMAGE_LIMITS.max_images
        {
            return false;
        }
        let Some(adapter) = self.decoder.paged.as_ref() else {
            return false;
        };
        let owner_live_digests: Option<&[super::media::MediaDigest]> = owner_seq.and_then(|seq| {
            if !adapter.is_live_for_continue_for(seq)
                || adapter.request_cache_salt_for(seq) != Some(cache_salt)
            {
                return None;
            }
            let digests = if self.active_seq == Some(seq) {
                self.decoder.media_digests.as_slice()
            } else {
                self.rows
                    .get(&seq)
                    .map(super::decoder::DecoderState::media_digests)
                    .unwrap_or(&[])
            };
            (!digests.is_empty()).then_some(digests)
        });
        let has_ram_media = !is_continue && self.has_stored_media_prefix(cache_salt);
        if owner_live_digests.is_none() && !has_ram_media {
            return false;
        }
        let Some(digests) = super::media::digest_words(raw_digests) else {
            return false;
        };
        if owner_live_digests == Some(digests.as_slice()) {
            return true;
        }
        has_ram_media
            && self
                .prefix_states
                .has_matching_media_ram(&digests, cache_salt, |idx| {
                    raw_digests
                        .get(idx)
                        .is_some_and(|digest| self.vision.has_cached_digest(cache_salt, digest))
                })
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
            || !self.vision.available()
            || self.decoder.paged.is_none()
        {
            return Ok(false);
        }
        let Ok((expanded_tokens, mut spec)) =
            super::media::plan_cached_media_prefix(&admitted.tokens, &admitted.images)
        else {
            return Ok(false);
        };
        if spec.last_image_end == 0 {
            return Ok(false);
        }
        if self.turn_requires_exclusive_ssd_kv(
            seq,
            expanded_tokens.len() as u32,
            admitted.config.explicit_max_new_tokens(),
        ) {
            return Ok(false);
        }
        let scheduled_window = self.physical_context_limit().min(u32::MAX as usize) as u32;
        let Ok(max_output) = crate::engine::scheduler::context_output_budget(
            expanded_tokens.len(),
            scheduled_window,
        ) else {
            return Ok(false);
        };
        let clamped_max_new = admitted
            .params
            .max_new_tokens
            .min(i32::try_from(max_output).unwrap_or(i32::MAX));
        let salt = admitted.params.cache_salt;
        let live_depth = self.probe_live_covering_media_prefix(seq, &expanded_tokens, salt, &spec);
        let grid = self.decoder.prefill_slice_size();
        let pass_invariant = self.pass_invariant_text_keys_enabled();
        let vision_fingerprint = self.vision.fingerprint();
        let media_tiled_qsa = self.decoder.metal_media_tiled_qsa_eligible();
        let (cuts, ends, keys) = self.media_pass_plan_and_keys(
            &expanded_tokens,
            &spec.image_runs,
            &spec.image_token_positions,
            true,
        );
        let chain = self
            .prefix_states
            .store
            .compute_chain(crate::disk_tier::store::Lineage {
                tokens: &expanded_tokens,
                extra_keys: &keys,
                salt,
            });
        let Some(adapter) = self.decoder.paged.as_ref() else {
            return Ok(false);
        };
        let allocator_id = adapter.allocator_identity();
        let (ram_depth, removal_epoch) = if expanded_tokens.len() >= prefix_state::BLOCK_ROWS {
            let (hit, epoch) = self
                .prefix_states
                .match_media_or_partial_ram_with_chain_and_epoch(
                    adapter,
                    &expanded_tokens,
                    &keys,
                    &chain,
                    salt,
                    grid,
                    &spec,
                    |depth| self.vision_cache_covers_from(&spec, depth, salt),
                );
            (hit.map(|h| h.depth), epoch)
        } else {
            (None, adapter.prefix_cache_removal_epoch())
        };
        let Some(cached_depth) = live_depth.or(ram_depth) else {
            return Ok(false);
        };
        if cached_depth == 0
            || (cached_depth < spec.last_image_end
                && !self.vision_cache_covers_from(&spec, cached_depth, salt))
        {
            return Ok(false);
        }
        for digest in &spec.raw_digests {
            self.vision.record_validated_digest(*digest);
        }
        let guard = Arc::new(());
        admitted.tokens = expanded_tokens;
        admitted.tokens_identity = Some(Arc::clone(&guard));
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
        spec.prepared_plan = Some(Arc::new(super::media::PreparedMediaPlan {
            tokens_guard: Arc::downgrade(&guard),
            tokens_ptr: admitted.tokens.as_ptr() as usize,
            tokens_len: admitted.tokens.len(),
            salt,
            grid,
            pass_invariant,
            vision_fingerprint,
            media_tiled_qsa,
            cuts,
            ends,
            keys,
            chain,
        }));
        spec.cached_ram_probe
            .set(Some(super::media::CachedRamProbe {
                probe_gen: self.prefix_states.probe_generation(),
                store_gen: self.prefix_states.store.generation(),
                allocator_id,
                removal_epoch,
                ram_depth,
            }));
        self.media_specs.insert(seq, spec);
        Ok(true)
    }
    fn seq_preemptible(&self, seq: SeqId) -> bool {
        !self.seq_has_media(seq)
    }
    fn clear_scheduled_media_spec(&mut self, seq: SeqId) {
        self.media_specs.remove(&seq);
    }
    fn cached_media_prefix_ready(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _contended: bool,
    ) -> bool {
        if let Some(spec) = self.media_specs.get(&seq_id) {
            return reuse_cache
                && self
                    .probe_covering_media_prefix(seq_id, tokens, cache_salt, spec)
                    .is_some();
        }
        if tokens.contains(&(IMAGE_TOKEN_ID as u32)) {
            if !reuse_cache {
                return false;
            }
            let Some(adapter) = self.decoder.paged.as_ref() else {
                return false;
            };
            if !adapter.is_live_for_continue_for(seq_id)
                || adapter.request_cache_salt_for(seq_id) != Some(cache_salt)
            {
                return false;
            }
            let live = if self.active_seq == Some(seq_id) {
                Some((
                    self.decoder.history.as_slice(),
                    self.decoder.media_digests.as_slice(),
                ))
            } else {
                self.rows
                    .get(&seq_id)
                    .map(|state| (state.history(), state.media_digests()))
            };
            return live.is_some_and(|(history, digests)| {
                !history.is_empty()
                    && !digests.is_empty()
                    && tokens.len() > history.len()
                    && tokens.starts_with(history)
            });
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
            .decoder
            .paged
            .as_ref()
            .is_some_and(|adapter| adapter.block_table_for(seq_id).is_none());
        self.activate_paged_seq(seq_id)?;
        // Scheduled cached-media admission always requires a live or
        // RAM-resident prefix (`allow_disk = false`); disk-only media prefixes
        // route cleanly to the exclusive barrier (`run_media`) where SSD
        // staging runs before any idle-peer eviction and promotes into RAM.
        match self.prime_prefix_state_inner(tokens, reuse_cache, cache_salt, true, false)? {
            PrimePrefixOutcome::Ready(prefix) => Ok(CachedMediaPrefixOutcome::Admission(
                ScheduledPrefixAdmission::Ready(prefix),
            )),
            PrimePrefixOutcome::FallbackExclusive => {
                if created_table && let Some(adapter) = self.decoder.paged.as_mut() {
                    let _ = adapter.release_request_for(seq_id);
                }
                Ok(CachedMediaPrefixOutcome::FallbackExclusive)
            }
        }
    }
    fn prefix_coalesce_min_tokens(&self) -> Option<u32> {
        Some(super::MAX_PREFILL_CHUNK as u32)
    }
    fn can_lead_prefix_coalesce(&self, seq: SeqId) -> bool {
        self.prefix_states
            .turns
            .get(&seq)
            .is_some_and(prefix_state::Turn::can_lead_coalesce)
    }
    fn set_seq_prefix_breakpoints(&mut self, seq: SeqId, prompt_tokens: u32, breakpoints: &[u32]) {
        self.set_seq_prefix_breakpoints_inner(seq, prompt_tokens, breakpoints);
    }
    fn extra_prefill_breaks_for(&self, seq: SeqId, _prompt_tokens: u32, computed: u32) -> Vec<u32> {
        self.prefix_states
            .turns
            .get(&seq)
            .map_or_else(Vec::new, |turn| {
                turn.extra_prefill_breaks(computed as usize)
            })
    }
    fn register_shared_prefill_break(&mut self, leader: SeqId, boundary: u32) -> bool {
        self.prefix_states
            .turns
            .get_mut(&leader)
            .is_some_and(|turn| turn.register_dynamic_point(boundary as usize))
    }
    fn unregister_shared_prefill_break(&mut self, leader: SeqId, boundary: u32) {
        if let Some(turn) = self.prefix_states.turns.get_mut(&leader) {
            turn.unregister_dynamic_point(boundary as usize);
        }
    }
    fn prefill_runs_in_passes(&self, _seq: SeqId) -> bool {
        self.media_prefill.is_none() && !self.decoder.is_verifying()
    }
    fn prefill_rows_done(&self, seq: SeqId) -> Option<u32> {
        self.prefill_runs
            .get(&seq)
            .map(super::decoder::ResumablePrefill::progress_rows)
    }
    fn run_scheduled_prefill_slice(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        base: &Self::PrefixState,
        start: usize,
        end: usize,
        generation_stream: Stream,
        first_chunk: bool,
    ) -> Result<Option<MxArray>> {
        self.run_scheduled_prefill_slice_with_flush_policy(
            seq_id,
            source,
            base,
            start,
            end,
            generation_stream,
            first_chunk,
            SsdKvFinalFlushPolicy::Unbounded,
        )
    }
    fn take_last_prefill_host_io_wait_micros(&mut self) -> u64 {
        std::mem::take(&mut self.decoder.last_prefill_ple_wait_ns) / 1_000
    }
    fn prearm_scheduled_prefill_ple(
        &mut self,
        seq: SeqId,
        source: &[u32],
        start: usize,
        end: usize,
    ) {
        if end <= start + 1
            || end > source.len()
            || self.prefill_runs.contains_key(&seq)
            || self.media_prefill.is_some()
            || self.decoder.is_verifying()
            || !self.decoder.gguf()
            || !self
                .decoder
                .weights
                .can_direct_inline(super::decoder::ple::GGUF_PLE_KEY)
            || self.seq_needs_spliced_media_embeddings(seq, start, end)
        {
            return;
        }
        if self.open_turns.len() <= 1
            && !self.exclusive_turn
            && self.decoder.group_limit(start, end - start).is_some()
        {
            return;
        }
        if start == 0
            && end == source.len()
            && let Ok(prompt_tokens) = u32::try_from(source.len())
            && self.eligible_scheduled_ssd_kv_layer_prefill(seq, prompt_tokens, 0)
        {
            return;
        }
        let max_resumable = self.max_resumable_prefill_chunk();
        let chunk_end = self.next_resumable_subchunk_end(
            seq,
            start,
            start,
            end,
            max_resumable,
            source.len(),
            Some(source),
        );
        if chunk_end <= start + 1 || chunk_end > source.len() {
            return;
        }
        let need = self.decoder.config.ngram_size.saturating_sub(1);
        let history_tail = &source[start.saturating_sub(need)..start];
        let chunk_tokens = &source[start..chunk_end];
        if self
            .decoder
            .scheduled_chunk_ple()
            .is_some_and(|(owner, pf)| owner == seq && pf.matches(history_tail, chunk_tokens))
        {
            return;
        }
        // Drop any previous speculative batch BEFORE building a new one so
        // peak speculative PLE memory stays strictly bounded to 1 chunk.
        self.decoder.clear_scheduled_chunk_ple();
        match self
            .decoder
            .build_prefetched_chunk_ple(history_tail, chunk_tokens, true)
        {
            Ok(Some((pf, _))) => {
                self.decoder.set_scheduled_chunk_ple(seq, pf);
            }
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp",
                    seq,
                    error = %err,
                    "Qwen4 speculative pre-arm PLE prefetch failed; continuing without pre-arm"
                );
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn run_scheduled_prefill_pass(
        &mut self,
        seq: SeqId,
        source: &[u32],
        base: &Prefix,
        start: usize,
        end: usize,
        stream: Stream,
        first_chunk: bool,
        budget_ms: Option<f64>,
    ) -> Result<ScheduledPrefillPass> {
        let pass_started = std::time::Instant::now();
        set_last_prefill_slice_synchronized(self, false);
        self.decoder.last_prefill_ple_wait_ns = 0;
        self.confirm_pending_tree_commit_for_peer(Some(seq), "qwen4::decoder::scheduled_prefill")?;
        self.decoder.check_tree_commit_failed(seq)?;
        let has_paused = self.prefill_runs.contains_key(&seq);
        let slice_len = end.saturating_sub(start);
        let max_resumable = self.max_resumable_prefill_chunk();
        let budget = match budget_ms {
            Some(ms)
                if super::cuda_qwen4_fast_enabled()
                    && (ms - f64::from(crate::engine::scheduler::PREFILL_PASS_MS)).abs() < 1e-6 =>
            {
                cuda_prefill_pass_ms_override().unwrap_or(ms)
            }
            Some(ms)
                if !super::cuda_qwen4_fast_enabled()
                    && crate::accelerator::supports_async_overlap()
                    && crate::engine::persistence::compiled_forward_backend_available()
                    && (ms - f64::from(crate::engine::scheduler::PREFILL_PASS_MS)).abs() < 1e-6 =>
            {
                metal_prefill_pass_ms()
            }
            Some(ms) => ms,
            None => 0.0,
        };
        let flush_policy = if budget_ms.is_some() {
            let deadline = if budget > 0.0 && budget.is_finite() {
                std::time::Duration::try_from_secs_f64(budget / 1000.0)
                    .ok()
                    .and_then(|d| pass_started.checked_add(d))
                    .unwrap_or(pass_started)
            } else {
                pass_started
            };
            SsdKvFinalFlushPolicy::BudgetedNonBlocking { deadline }
        } else {
            SsdKvFinalFlushPolicy::Unbounded
        };
        // Uncontended single-shot slices, single-token slices, or partial-image
        // tail slices whose range overlaps an image run (needing spliced
        // `cached_features`) run directly through the existing slice path
        // (`paged_prefill_with_options` -> `prefill_windows`) with zero
        // resumable-pass overhead. Contended multi-chunk slices
        // (`slice_len > max_resumable`) stay resumable by iterating sub-chunks
        // cleanly so decoding peers are never blocked behind an entire prompt.
        if (budget_ms.is_none() && !has_paused)
            || (!has_paused && slice_len <= 1)
            || (!has_paused && self.seq_needs_spliced_media_embeddings(seq, start, end))
        {
            let res = self.run_scheduled_prefill_slice_with_flush_policy(
                seq,
                source,
                base,
                start,
                end,
                stream,
                first_chunk,
                flush_policy,
            );
            return res.map(ScheduledPrefillPass::Done);
        }

        record_base_gpu_stream(Stream::default(DeviceType::Gpu));
        crate::transformer::paged_kv_cache_adapter::record_base_gpu_stream_if_default();
        if !has_paused {
            self.check_ssd_kv_slab_headroom(&[(seq, end)], "Qwen4::run_scheduled_prefill_pass")?;
        }
        self.activate_paged_seq(seq)?;
        let skip_before = self.draft_tap_skip_before_row_for_range(seq, start, Some(source.len()));
        self.decoder.set_hidden_taps_skip_before_row(skip_before);
        let capture_mode = if self.mtp_tracking(seq) {
            super::decoder::ChunkHiddenCapture::ContiguousWindow
        } else {
            super::decoder::ChunkHiddenCapture::Off
        };
        let prev_capture = self.decoder.set_capture_chunk_hidden(capture_mode);
        let mut pass_ple_wait_ns: u64 = 0;
        let mut post_eval_async_work = false;
        let outcome = {
            let _cuda_graphs_guard = (end.saturating_sub(start) > 1
                && super::cuda_qwen4_fast_enabled())
            .then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
            let _context = crate::stream::StreamContext::new(stream);
            (|| -> Result<ScheduledPrefillPass> {
                let mut active_paused = if let Some(paused) = self.prefill_runs.remove(&seq) {
                    if paused.slice_start != start || paused.slice_end != end {
                        return Err(Error::from_reason(format!(
                            "Qwen4 resumable prefill slice mismatch for seq {seq}: paused [{}..{}), got [{start}..{end})",
                            paused.slice_start, paused.slice_end
                        )));
                    }
                    if paused.is_between_chunks() {
                        if self.decoder.history.len() != paused.start {
                            return Err(Error::from_reason(format!(
                                "Qwen4 resumable prefill inter-chunk history mismatch for seq {seq}: expected {}, got {}",
                                paused.start,
                                self.decoder.history.len()
                            )));
                        }
                        None
                    } else {
                        Some(paused)
                    }
                } else {
                    None
                };

                let mut subchunks_in_pass = 0usize;
                loop {
                    let (sub_start, sub_end, run_outcome) = if let Some(paused) =
                        active_paused.take()
                    {
                        let s = paused.start;
                        let e = paused.end;
                        let need = self.decoder.config.ngram_size.saturating_sub(1);
                        let history_tail = &source[s.saturating_sub(need)..s];
                        if e <= source.len()
                            && self
                                .decoder
                                .scheduled_chunk_ple()
                                .is_some_and(|(owner, pf)| {
                                    owner == seq && pf.matches(history_tail, &source[s..e])
                                })
                            && let Some((_, pf)) = self.decoder.take_scheduled_chunk_ple()
                        {
                            self.decoder.install_next_chunk_ple(pf);
                        }
                        let outcome = self.decoder.step_resumable_prefill_pass(paused, budget)?;
                        (s, e, outcome)
                    } else {
                        let s = self.decoder.history.len();
                        if s < start || s >= end {
                            return Err(Error::from_reason(format!(
                                "Qwen4 resumable prefill history cursor {s} outside [{start}..{end})"
                            )));
                        }
                        let e = self.next_resumable_subchunk_end(
                            seq,
                            start,
                            s,
                            end,
                            max_resumable,
                            source.len(),
                            Some(source),
                        );
                        self.check_ssd_kv_slab_headroom(
                            &[(seq, e)],
                            "Qwen4::run_scheduled_prefill_pass_subchunk",
                        )?;
                        if let Some((owner, pf)) = self.decoder.take_scheduled_chunk_ple()
                            && owner == seq
                            && e.saturating_sub(s) > 1
                        {
                            self.decoder.install_next_chunk_ple(pf);
                        }
                        let sub_budget =
                            if subchunks_in_pass == 0 || budget <= 0.0 || !budget.is_finite() {
                                budget
                            } else {
                                let elapsed_ms = pass_started.elapsed().as_secs_f64() * 1000.0;
                                (budget - elapsed_ms).max(0.0001)
                            };
                        let chunk = &source[s..e];
                        let next_end = if e < end {
                            self.next_resumable_subchunk_end(
                                seq,
                                start,
                                e,
                                end,
                                max_resumable,
                                source.len(),
                                Some(source),
                            )
                        } else {
                            let next_slice_end =
                                self.next_scheduled_prefill_end(seq, source.len(), end);
                            if next_slice_end > end {
                                self.next_resumable_subchunk_end(
                                    seq,
                                    end,
                                    end,
                                    next_slice_end,
                                    max_resumable,
                                    source.len(),
                                    Some(source),
                                )
                            } else {
                                end
                            }
                        };
                        let next = &source[e..next_end];
                        let project_logits = e == source.len();
                        if let Some(point) = self
                            .prefix_states
                            .turns
                            .get(&seq)
                            .and_then(|turn| turn.interior_point(s, e))
                            && self.has_prefill_ckpt_headroom_for(seq)
                        {
                            self.decoder.arm_prefill_ckpt(point.row - s);
                        }
                        let sub_skip =
                            self.draft_tap_skip_before_row_for_range(seq, s, Some(source.len()));
                        self.decoder.set_hidden_taps_skip_before_row(sub_skip);
                        let outcome = self.decoder.begin_resumable_prefill_pass_for_slice(
                            chunk,
                            next,
                            project_logits,
                            sub_budget,
                            start,
                            end,
                        )?;
                        (s, e, outcome)
                    };

                    pass_ple_wait_ns = pass_ple_wait_ns
                        .saturating_add(std::mem::take(&mut self.decoder.last_prefill_ple_wait_ns));

                    match run_outcome {
                        super::decoder::ResumablePrefillOutcome::Paused(run) => {
                            if let Some(pf) = self.decoder.take_next_chunk_ple() {
                                self.decoder.set_scheduled_chunk_ple(seq, pf);
                            }
                            self.prefill_runs.insert(seq, *run);
                            return Ok(ScheduledPrefillPass::Paused);
                        }
                        super::decoder::ResumablePrefillOutcome::Done(logits) => {
                            let ckpt_caches = self.decoder.take_prefill_ckpt();
                            if sub_end == end && end == source.len() {
                                // Flush completed aligned dirty KV blocks at the
                                // already-confirmed post-target-eval boundary
                                // BEFORE post-eval MTP/prefix/draft async GPU
                                // work is queued on `stream`.
                                self.flush_ssd_kv_final_dirty(seq, flush_policy)?;
                            }
                            let interior = self
                                .prefix_states
                                .turns
                                .get(&seq)
                                .and_then(|turn| turn.interior_point(sub_start, sub_end));
                            let chunk = &source[sub_start..sub_end];
                            if self.mtp_tracking(seq) {
                                let hidden = std::mem::take(&mut self.decoder.last_chunk_hidden);
                                self.observe_mtp_chunk(seq, chunk, &hidden)?;
                                // `observe_mtp_chunk` -> `draft_prefill_window` may
                                // submit `async_eval` GPU work on Metal after
                                // `ResumablePrefill`'s blocking `eval`.
                                post_eval_async_work = true;
                            } else if self.mtp.has_owner(seq) {
                                self.observe_mtp(seq, chunk, &[])?;
                            }
                            let cut_ok = self
                                .prefix_states
                                .turns
                                .get(&seq)
                                .is_some_and(|turn| turn.cold_pass(sub_start, sub_end));
                            if self.should_capture_draft_window(seq) {
                                let passes = self.decoder.take_hidden_taps();
                                let mut queued = false;
                                if let (Some(point), Some(ckpt_caches)) = (interior, ckpt_caches) {
                                    queued |= self.record_taps_range_to_draft_window(
                                        seq, &passes, sub_start, point.row,
                                    );
                                    if self.reach_interior_prefix_point(
                                        seq,
                                        point.row,
                                        cut_ok,
                                        ckpt_caches,
                                    ) {
                                        post_eval_async_work = true;
                                    }
                                    queued |= self.record_taps_range_to_draft_window(
                                        seq, &passes, point.row, sub_end,
                                    );
                                } else {
                                    queued |= self.record_taps_range_to_draft_window(
                                        seq, &passes, sub_start, sub_end,
                                    );
                                }
                                if self.stream_prefill_taps_to_draft_archive(seq, &passes) {
                                    post_eval_async_work = true;
                                } else {
                                    self.record_earlier_draft_taps(seq, passes);
                                }
                                if self.reach_prefix_point(seq, sub_end, cut_ok) {
                                    post_eval_async_work = true;
                                }
                                if queued {
                                    self.flush_live_draft_window_async(seq);
                                    post_eval_async_work = true;
                                }
                            } else {
                                if self.draft_archive_streaming_enabled(seq) {
                                    let passes = self.decoder.take_hidden_taps();
                                    if !passes.is_empty() {
                                        if self.stream_prefill_taps_to_draft_archive(seq, &passes) {
                                            post_eval_async_work = true;
                                        } else {
                                            self.record_earlier_draft_taps(seq, passes);
                                        }
                                    }
                                }
                                if let (Some(point), Some(ckpt_caches)) = (interior, ckpt_caches)
                                    && self.reach_interior_prefix_point(
                                        seq,
                                        point.row,
                                        cut_ok,
                                        ckpt_caches,
                                    )
                                {
                                    // `publish_prefix_point_with_caches` -> `cell_from_caches`
                                    // submits `async_eval` quantization/copy work on Metal
                                    // after `ResumablePrefill`'s blocking `eval`.
                                    post_eval_async_work = true;
                                }
                                if self.reach_prefix_point(seq, sub_end, cut_ok) {
                                    post_eval_async_work = true;
                                }
                            }
                            if self.should_publish_ssd_kv_prefix_at(
                                seq,
                                sub_end,
                                source.len(),
                                Some(source),
                            ) {
                                let is_anchor =
                                    self.ssd_kv_shared_anchor_row(seq, source.len(), Some(source))
                                        == Some(sub_end);
                                if self.publish_ssd_kv_prefix_point(seq, sub_end, is_anchor)? {
                                    post_eval_async_work = true;
                                }
                            }
                            subchunks_in_pass += 1;
                            if sub_end < end {
                                let elapsed = pass_started.elapsed().as_secs_f64() * 1000.0;
                                if budget > 0.0 && budget.is_finite() && elapsed >= budget * 0.5 {
                                    if post_eval_async_work
                                        && let Err(err) =
                                            crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                                                stream,
                                                "qwen4::prefill::between_chunks::sync",
                                            )
                                    {
                                        if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                                            ssd_kv.latch_gpu_fault(&err);
                                        }
                                        if self.decoder.ssd_kv.is_some() {
                                            self.clear_ssd_prefix_cells();
                                        }
                                        return Err(err);
                                    }
                                    if let Some(pf) = self.decoder.take_next_chunk_ple() {
                                        self.decoder.set_scheduled_chunk_ple(seq, pf);
                                    }
                                    self.prefill_runs.insert(
                                        seq,
                                        super::decoder::ResumablePrefill::between_chunks(
                                            start,
                                            end,
                                            sub_end,
                                            self.decoder.config.num_hidden_layers,
                                        ),
                                    );
                                    return Ok(ScheduledPrefillPass::Paused);
                                }
                                continue;
                            }
                            self.close_prefill_owner(seq);
                            if end == source.len() {
                                let _ = self.decoder.take_next_chunk_ple();
                                self.decoder.clear_scheduled_chunk_ple_for(seq);
                                if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                                    ssd_kv.log_phase_delta("prefill_end");
                                }
                                return Ok(ScheduledPrefillPass::Done(Some(
                                    logits.squeeze(Some(&[1]))?,
                                )));
                            } else {
                                if let Some(pf) = self.decoder.take_next_chunk_ple() {
                                    self.decoder.set_scheduled_chunk_ple(seq, pf);
                                }
                                return Ok(ScheduledPrefillPass::Done(None));
                            }
                        }
                    }
                }
            })()
        };
        self.decoder.last_prefill_ple_wait_ns = pass_ple_wait_ns;
        crate::transformer::paged_kv_cache_adapter::record_base_gpu_stream_if_default();
        self.decoder.set_capture_chunk_hidden(prev_capture);
        self.decoder.set_hidden_taps_skip_before_row(None);
        if let Err(ref err) = outcome {
            let is_capacity_err = self.is_kv_capacity_error(err);
            let _ = self.decoder.take_prefill_ckpt();
            let _ = self.decoder.take_next_chunk_ple();
            self.decoder.clear_scheduled_chunk_ple_for(seq);
            self.prefill_runs.remove(&seq);
            if !is_capacity_err {
                if let Some(turn) = self.prefix_states.turns.get_mut(&seq) {
                    turn.single_pass_ckpt = false;
                }
                let _ = self.decoder.pause_taps();
                if let Some(adapter) = &mut self.decoder.paged {
                    stream.synchronize();
                    drain_paged_writes_before_release(adapter);
                    stream.synchronize();
                } else if self.decoder.ssd_kv.is_some() {
                    if let Err(sync_err) =
                        crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                            stream,
                            "qwen4::scheduled_prefill::error_cleanup_stream",
                        )
                        .and_then(|()| {
                            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                                "qwen4::scheduled_prefill::error_cleanup",
                            )
                        })
                    {
                        if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                            ssd_kv.latch_gpu_fault(&sync_err);
                        }
                        self.clear_ssd_prefix_cells();
                    }
                    if self.ssd_kv_is_poisoned() {
                        let _ = self.recover_poisoned_ssd_kv_pool();
                    } else {
                        if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                            ssd_kv.discard_pending_gpu_writes();
                        }
                        synchronize_gpu_streams();
                    }
                    stream.synchronize();
                } else {
                    stream.synchronize();
                    synchronize_gpu_streams();
                    stream.synchronize();
                }
                self.prefix_states
                    .discard_unverified_device_draft_windows_for_stream(stream);
                self.prefix_states
                    .discard_unverified_device_draft_windows_for_stream(Stream::default(
                        crate::accelerator::default_stream_device(),
                    ));
                self.prefix_states
                    .discard_unverified_device_draft_windows_for_stream(Stream::generation());
            } else if post_eval_async_work
                && let Err(sync_err) =
                    crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                        stream,
                        "qwen4::scheduled_prefill::capacity_err_async_sync",
                    )
            {
                if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                    ssd_kv.latch_gpu_fault(&sync_err);
                }
                if self.decoder.ssd_kv.is_some() {
                    self.clear_ssd_prefix_cells();
                }
                self.prefix_states
                    .discard_unverified_device_draft_windows_for_stream(stream);
            }
        } else if matches!(outcome, Ok(ScheduledPrefillPass::Done(_))) {
            if !crate::accelerator::host_has_metal()
                && !crate::engine::persistence::compiled_forward_backend_available()
                && super::cuda_qwen4_fast_enabled()
            {
                let is_final_slice = matches!(outcome, Ok(ScheduledPrefillPass::Done(Some(_))));
                let skip_mid_prefill_wddm_trim = cfg!(target_os = "windows")
                    && !is_final_slice
                    && crate::cache_limit::coordinator()
                        .active_cap_bytes()
                        .is_some_and(|cap| {
                            cap > 0
                                && (cap as u64)
                                    <= crate::array::memory::WIN_WDDM_CUDA_WORKING_CAP_BYTES
                        });
                if !skip_mid_prefill_wddm_trim {
                    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                }
                set_last_prefill_slice_synchronized(self, true);
            } else if crate::accelerator::host_has_metal() {
                // `ResumablePrefill` just ran blocking
                // `MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::logits")`
                // on `stream` (and, when `metal_paced || direct_identity`,
                // already checked-synchronized GPU streams inside `prefill.rs`
                // BEFORE marking KV writes submitted or publishing prefixes).
                // Claim synchronization ONLY when:
                // 1. No post-eval async Metal work (`observe_mtp_chunk` or
                //    `cell_from_caches`) was submitted after `eval`;
                // 2. Every GDN `LayerCache` state array is already materialized
                //    (catches unbudgeted non-`DirectIdentity` resumes where
                //    `bundle_deferred` was `false`);
                // 3. No unsubmitted pool or SSD KV writes remain; and
                // 4. Every relevant GPU stream (`stream`, `Stream::generation()`,
                //    and `Stream::default(Gpu)`) has passed a checked
                //    synchronize without repeating streams already synchronized
                //    in `prefill.rs`.
                let no_pending_writes = self
                    .decoder
                    .paged
                    .as_ref()
                    .is_none_or(|a| a.pending_pool_write_arrays_for_eval().is_empty())
                    && self
                        .decoder
                        .ssd_kv
                        .as_ref()
                        .is_none_or(|s| s.pending_gpu_write_arrays().is_empty());
                let all_state_available = self
                    .decoder
                    .caches
                    .iter()
                    .flat_map(super::decoder::LayerCache::arrays)
                    .all(MxArray::is_available);
                let is_intermediate_slice = matches!(outcome, Ok(ScheduledPrefillPass::Done(None)));
                if !post_eval_async_work && no_pending_writes && all_state_available {
                    let default_gpu = Stream::default(DeviceType::Gpu);
                    let thread_gen = Stream::generation();
                    if !self.decoder.last_resumable_prefill_synced_active_stream {
                        // `prefill.rs` skipped `synchronize_active_gpu_stream_checked`
                        // (e.g., unbudgeted non-`DirectIdentity` resume on
                        // `Stream::generation()`): checked-sync `stream`,
                        // `thread_gen`, and `default_gpu` now.
                        if let Err(err) =
                            crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                                stream,
                                "qwen4::resumable_prefill::prefill_stream",
                            )
                        {
                            if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                                ssd_kv.latch_gpu_fault(&err);
                            }
                            if self.decoder.ssd_kv.is_some() {
                                self.clear_ssd_prefix_cells();
                            }
                            self.prefix_states
                                .discard_unverified_device_draft_windows_for_stream(stream);
                            crate::array::clear_cache();
                            return Err(err);
                        }
                        if thread_gen.inner.index != default_gpu.inner.index
                            && thread_gen.inner.index != stream.inner.index
                            && let Err(err) =
                                crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                                    thread_gen,
                                    "qwen4::resumable_prefill::gen_stream",
                                )
                        {
                            if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                                ssd_kv.latch_gpu_fault(&err);
                            }
                            if self.decoder.ssd_kv.is_some() {
                                self.clear_ssd_prefix_cells();
                            }
                            self.prefix_states
                                .discard_unverified_device_draft_windows_for_stream(thread_gen);
                            crate::array::clear_cache();
                            return Err(err);
                        }
                        if stream.inner.index != default_gpu.inner.index
                            && let Err(err) = crate::array::memory::synchronize_checked(
                                "qwen4::resumable_prefill::default_stream",
                            )
                        {
                            if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                                ssd_kv.latch_gpu_fault(&err);
                            }
                            if self.decoder.ssd_kv.is_some() {
                                self.clear_ssd_prefix_cells();
                            }
                            self.prefix_states
                                .discard_unverified_device_draft_windows_for_stream(default_gpu);
                            crate::array::clear_cache();
                            return Err(err);
                        }
                    }
                    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                    set_last_prefill_slice_synchronized(self, true);
                } else if is_intermediate_slice
                    && post_eval_async_work
                    && no_pending_writes
                    && all_state_available
                    && self.decoder.last_resumable_prefill_synced_active_stream
                {
                    // All post-eval async work (`observe_mtp_chunk`,
                    // `cell_from_caches`, `detach_stored_draft_window_at`,
                    // `flush_live_draft_window_async`) ran inside
                    // `StreamContext::new(stream)`. Sync ONLY `stream` here so
                    // `hybrid_scheduler` skips its redundant 2-stream sync
                    // (avoiding an extra empty CB on idle `default(Gpu)`).
                    if let Err(err) =
                        crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                            stream,
                            "qwen4::resumable_prefill::post_eval_stream",
                        )
                    {
                        if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                            ssd_kv.latch_gpu_fault(&err);
                        }
                        if self.decoder.ssd_kv.is_some() {
                            self.clear_ssd_prefix_cells();
                        }
                        self.prefix_states
                            .discard_unverified_device_draft_windows_for_stream(stream);
                        crate::array::clear_cache();
                        return Err(err);
                    }
                    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                    set_last_prefill_slice_synchronized(self, true);
                }
            }
        }
        outcome
    }
    fn scheduler_prefill_slice_tokens(&self) -> u32 {
        self.decoder.prefill_pass_window() as u32
    }
    /// A text turn's slices end at its pass ends, the ends a cold prefill of
    /// its prompt cuts at. A turn the scheduler pins as whole slices
    /// ([`Inner::scheduled_group`]) ends at its groups' ends instead: the
    /// prompt for a direct fill's one group, each capped run's end on a
    /// store whose slots can miss.
    fn scheduler_prefill_ends(
        &self,
        seq: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> Option<Vec<u32>> {
        let turn = self.prefix_states.turns.get(&seq)?;
        if turn.prompt_len != prompt_tokens as usize {
            return None;
        }
        let from = cached_prefix as usize;
        let group = if turn.is_media || self.seq_has_media(seq) {
            None
        } else {
            self.scheduled_group(prompt_tokens, cached_prefix)
        };
        match group {
            Some(super::decoder::GroupLimit::Whole) => Some(vec![prompt_tokens]),
            Some(limit) => turn
                .runs(
                    from,
                    turn.prompt_len,
                    self.decoder.prefill_slice_size(),
                    limit,
                )
                .iter()
                .map(|run| u32::try_from(run[run.len() - 1].1).ok())
                .collect(),
            None => turn
                .ends
                .iter()
                .filter(|&&end| end > from)
                .map(|&end| u32::try_from(end).ok())
                .collect(),
        }
    }
    fn scheduler_output_budget_is_rest_of_window(&self) -> bool {
        true
    }
    /// Splash `Cache::ensureTokens`: the pool starts at its runway and a
    /// turn books its pages as it writes them.
    fn scheduler_books_on_demand(&self) -> bool {
        true
    }
    fn planned_turn_window(&self, _speculative: bool) -> Option<u32> {
        let window = if self.decoder.ssd_kv.is_some() || self.supports_scheduled_ssd_kv() {
            self.ssd_kv_plan
                .map(|ssd| ssd.virtual_window_tokens)
                .or_else(|| {
                    self.memory_plan
                        .pool
                        .as_ref()
                        .map(|pool| pool.lane.window.maximum())
                })?
        } else {
            self.memory_plan
                .pool
                .as_ref()
                .map(|pool| pool.lane.window.maximum())
                .or_else(|| self.ssd_kv_plan.map(|ssd| ssd.physical_window_tokens))?
        };
        Some(window.min(self.context_cap()))
    }
    fn supports_exclusive_ssd_kv(&self) -> bool {
        self.ssd_kv_plan.is_some()
    }
    fn supports_scheduled_ssd_kv(&self) -> bool {
        let Some(plan) = self.ssd_kv_plan else {
            return false;
        };
        !self.paged_restore_pending
            && !self.exclusive_turn
            && self.ssd_kv_owner.is_none()
            && plan.max_concurrent_lanes >= 1
            && cfg!(target_os = "macos")
            && crate::accelerator::host_has_metal()
            && !super::cuda_qwen4_fast_enabled()
            && ssd_kv_multi_seq_enabled()
    }
    fn ssd_kv_max_active_lanes(&self) -> Option<usize> {
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
            let c = &self.decoder.config;
            let topk = c.indexer_budget / c.indexer_compress_ratio.max(1);
            return Some(
                ssd_kv
                    .max_concurrent_lanes(topk, 4)
                    .clamp(1, self.scheduler_capacity()),
            );
        }
        self.ssd_kv_plan
            .filter(|_| self.supports_scheduled_ssd_kv())
            .map(|plan| {
                plan.max_concurrent_lanes
                    .clamp(1, self.scheduler_capacity())
            })
    }
    fn prepare_scheduled_ssd_kv_for_turn(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: usize,
        explicit_max_new: Option<i32>,
        force_promote: bool,
    ) -> Result<ScheduledSsdKvPromotion> {
        if self.decoder.ssd_kv.is_some() {
            self.try_restore_retryable_ssd_kv_planes();
            if self.ssd_kv_is_poisoned() {
                let _ = self.recover_poisoned_ssd_kv_pool();
            } else {
                return Ok(if self.ssd_kv_owner.is_none() {
                    ScheduledSsdKvPromotion::Active
                } else {
                    ScheduledSsdKvPromotion::Defer
                });
            }
        }
        if !self.supports_scheduled_ssd_kv() {
            return Ok(ScheduledSsdKvPromotion::NotNeeded);
        }
        // If the triggering turn itself carries live media, keep it on
        // `LayerKVPool` (or exclusive fallback) rather than looping in `Defer`.
        if self.seq_has_media(seq_id) {
            return Ok(ScheduledSsdKvPromotion::NotNeeded);
        }
        let needs_promotion = force_promote
            || self.turn_requires_exclusive_ssd_kv(
                seq_id,
                prompt_tokens.min(u32::MAX as usize) as u32,
                explicit_max_new,
            );
        if !needs_promotion {
            return Ok(ScheduledSsdKvPromotion::NotNeeded);
        }
        self.promote_paged_to_multi_seq_ssd_kv_for(Some(seq_id))
    }
    fn has_active_ssd_kv(&self) -> bool {
        self.decoder.ssd_kv.is_some() || self.paged_restore_pending
    }
    fn extra_live_kv_seq_ids(&self) -> Vec<SeqId> {
        if self.ssd_kv_owner.is_none()
            && let Some(ssd_kv) = self.decoder.ssd_kv.as_ref()
        {
            return ssd_kv.active_seq_ids();
        }
        Vec::new()
    }
    fn ensure_scheduled_ssd_slab_room(&mut self, growths: &[(SeqId, usize)]) -> usize {
        let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() else {
            return 0;
        };
        if self.ssd_kv_owner.is_some() || growths.is_empty() {
            return 0;
        }
        let mut max_target: Vec<(SeqId, usize)> = Vec::with_capacity(growths.len());
        for &(seq_id, target_tokens) in growths {
            if let Some(entry) = max_target.iter_mut().find(|(s, _)| *s == seq_id) {
                entry.1 = entry.1.max(target_tokens);
            } else {
                max_target.push((seq_id, target_tokens));
            }
        }
        let needed_slabs: usize = max_target
            .iter()
            .map(|&(seq_id, target_tokens)| ssd_kv.slabs_needed_for_len(seq_id, target_tokens))
            .sum();
        let avail_slabs = ssd_kv.free_and_reclaimable_slab_count();
        let missing_slabs = needed_slabs.saturating_sub(avail_slabs);
        let new_seqs = max_target
            .iter()
            .filter(|&&(seq_id, _)| !ssd_kv.has_seq(seq_id))
            .count();
        let missing_seq_slots = new_seqs.saturating_sub(ssd_kv.free_seq_slot_count());
        const SCHED_BLOCKS_PER_SLAB: usize = super::ssd_kv::SSD_KV_SLAB_BLOCKS
            / (prefix_state::BLOCK_ROWS / super::ssd_kv::SSD_KV_PAGE_TOKENS);
        missing_slabs
            .saturating_mul(SCHED_BLOCKS_PER_SLAB)
            .max(missing_seq_slots)
    }
    fn is_kv_capacity_error(&self, error: &Error) -> bool {
        crate::engine::scheduler::is_paged_allocation_blocked(&error.reason)
            || super::ssd_kv::SsdKvPool::is_slab_exhausted_error(error)
    }
    fn recover_poisoned_ssd_kv_if_needed(&mut self) {
        if self.ssd_kv_is_poisoned() {
            let _ = self.recover_poisoned_ssd_kv_pool();
        } else if self.paged_restore_pending
            && self.decoder.paged.is_none()
            && self.decoder.ssd_kv.is_none()
        {
            let _ = self.ensure_kv_pool_restored();
        }
    }
    fn take_invalidated_ssd_kv_seqs(&mut self) -> Vec<SeqId> {
        take_invalidated_ssd_kv_seqs_for(self)
    }
    fn turn_requires_exclusive_ssd_kv(
        &self,
        _seq: SeqId,
        prompt_tokens: u32,
        explicit_max_new: Option<i32>,
    ) -> bool {
        if self.ssd_kv_plan.is_none() && !self.paged_restore_pending {
            return false;
        }
        if self.decoder.ssd_kv.is_some() || self.paged_restore_pending {
            return true;
        }
        let physical = self.physical_context_limit();
        let headroom = ssd_kv_exclusive_headroom(physical);
        (prompt_tokens as usize).saturating_add(headroom) > physical
            || explicit_max_new.is_some_and(|m| {
                m > 0 && (prompt_tokens as usize).saturating_add(m as usize) > physical
            })
    }
    fn scheduler_whole_prompt_prefill(&self, prompt_tokens: u32, cached_prefix: u32) -> bool {
        self.scheduled_group(prompt_tokens, cached_prefix).is_some()
    }
    fn scheduler_whole_prompt_prefill_for(
        &self,
        seq: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> bool {
        self.scheduled_group(prompt_tokens, cached_prefix).is_some()
            || self.eligible_scheduled_ssd_kv_layer_prefill(seq, prompt_tokens, cached_prefix)
    }
    fn max_position_embeddings(&self) -> i32 {
        self.context_cap() as i32
    }
    fn scheduled_state_capacity(&self) -> Option<ScheduledStateCapacity> {
        let c = &self.decoder.config;
        let row = super::memory::row_state_bytes(c);
        let pool = self.pool_charge();
        let extra_vmm_pinned = self
            .decoder
            .paged
            .as_ref()
            .map(|p| {
                p.pool_resident_bytes()
                    .saturating_sub(pool.total_blocks.saturating_mul(pool.physical_block_bytes))
            })
            .unwrap_or(0);
        Some(ScheduledStateCapacity {
            budget: self
                .scheduled_state_budget_for_pool(&pool)
                .saturating_sub(extra_vmm_pinned),
            held: (self.rows.len() + usize::from(self.active_seq.is_some())) as u64 * row
                + self.mtp.held_bytes(c)
                + self.extra_draft_state_bytes()
                + self.prefill_ckpt_held_bytes()
                + self.prefix_states.live_draft_windows_bytes()
                + self.prefix_states.bytes()
                + self.ssd_prefix_cells.bytes(),
        })
    }
    fn scheduled_state_budget_at_pool_blocks(&self, total_blocks: u32) -> Option<u64> {
        Some(self.scheduled_state_budget_for_pool(&self.pool_charge_for_blocks(total_blocks)))
    }
    /// The state budget is charged for every block the pool holds, and the
    /// pool only grows: a refused state need takes stored states first (rows
    /// outrank them), then the pool's free extents back (Splash
    /// `Cache::releaseExtent`), cached pages last.
    fn reclaim_for_scheduled_state(&mut self, shortfall: u64) -> bool {
        let disk = self.disk.as_ref();
        if self.prefix_states.reclaim_with(shortfall, &|entry| {
            disk.is_some_and(|disk| disk.entry_ssd_intact(entry))
        }) > 0
        {
            return true;
        }
        let mut ssd_freed = 0u64;
        if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
            let before = self.ssd_prefix_cells.bytes();
            if self.ssd_prefix_cells.prune_dead(ssd_kv) > 0 {
                ssd_freed = before.saturating_sub(self.ssd_prefix_cells.bytes());
            }
        }
        let remaining = shortfall.saturating_sub(ssd_freed);
        if remaining > 0 {
            ssd_freed = ssd_freed.saturating_add(self.ssd_prefix_cells.reclaim(remaining));
        }
        if ssd_freed > 0 {
            self.prefix_states.bump_probe_generation();
            self.prune_orphaned_ssd_kv_slabs();
            return true;
        }
        if shortfall == 0 {
            return false;
        }
        let pool = self.pool_charge();
        let full_layers = super::load_plan::full_attention_layers(&self.decoder.config);
        let (effective_want, min_positive) =
            super::memory::pool_release_requirements(&pool, full_layers, shortfall);
        let Some(paged) = self.decoder.paged.as_mut() else {
            return false;
        };
        if min_positive > 1 {
            // At `total_blocks >= max_blocks`, shrinking drops below
            // `max_blocks` and re-enables `growth_copy_bytes` (`total / L`).
            // Only shrink if enough extents are releasable to clear that cliff
            // so `scheduled_state_budget` strictly increases.
            let free = paged.free_extent_bytes(false);
            if free >= min_positive && paged.try_release_pool_extents(effective_want, false) > 0 {
                return true;
            }
            let total_releasable = free.saturating_add(paged.cached_extent_bytes(false, &[]));
            if total_releasable >= min_positive {
                return paged.try_release_pool_extents(effective_want, true) > 0;
            }
            return false;
        }
        paged.try_release_pool_extents(effective_want, false) > 0
            || paged.try_release_pool_extents(effective_want, true) > 0
    }
    fn scheduled_state_candidate_bytes(&self, seq: SeqId, tokens: u32, speculative: bool) -> u64 {
        self.scheduled_state_candidate_bytes_with_media(
            seq,
            tokens,
            speculative,
            self.seq_has_media(seq),
        )
    }
    fn scheduled_state_candidate_bytes_with_media(
        &self,
        seq: SeqId,
        tokens: u32,
        speculative: bool,
        turn_has_media: bool,
    ) -> u64 {
        self.note_draft_candidate_speculative(seq, speculative);
        let c = &self.decoder.config;
        let row = if self.has_scheduled_recurrent(seq) {
            0
        } else {
            super::memory::row_state_bytes(c)
        };
        // On a load with the MTP head an autoregressive text prefill keeps
        // the draft history of its rows (a full window of them waiting as
        // hidden rows at most) until its prompt is in.
        let held = self.mtp.owner_frontier(seq).unwrap_or(0) as u64;
        let rows = u64::from(tokens).saturating_sub(held);
        let draft = if speculative && self.draft.is_some() {
            let verify_scratch = if crate::accelerator::host_has_metal() {
                super::memory::verify_wave_scratch_bytes(c, super::decoder::DRAFT_VERIFY_ROWS)
            } else {
                self.draft_verify_snapshot_bytes()
            };
            verify_scratch + self.extra_draft_candidate_bytes(seq)
        } else if speculative {
            super::memory::draft_state_bytes(c, rows)
                + rows * super::memory::draft_index_bytes_per_token(c)
        } else if self.has_mtp && !turn_has_media {
            let waiting = rows.min(self.decoder.prefill_slice_size() as u64 + 1);
            super::memory::draft_owner_bytes(c, rows - waiting, waiting, false)
                .max(super::memory::draft_owner_bytes(c, rows, 0, false))
        } else {
            0
        };
        row + draft
    }
    fn scheduled_state_held_bytes(&self, seq: SeqId) -> u64 {
        let c = &self.decoder.config;
        u64::from(self.has_scheduled_recurrent(seq)) * super::memory::row_state_bytes(c)
            + self.mtp.owner_held_bytes(c, seq)
            + self.extra_draft_lane_held_bytes(seq)
            + self.prefix_states.draft_windows.get(&seq).map_or(
                0,
                crate::models::qwen3_5::draft_context::DraftContextWindow::nbytes,
            )
    }
    fn has_scheduled_recurrent(&self, seq: SeqId) -> bool {
        self.active_seq == Some(seq) || self.rows.contains_key(&seq)
    }
    fn activate_scheduled_recurrent(&mut self, seq: SeqId) -> Result<()> {
        self.activate_row(seq)
    }
    fn activate_paged_seq(&mut self, seq: SeqId) -> Result<()> {
        self.activate_row(seq)?;
        if let Some(adapter) = self.decoder.paged.as_mut() {
            return if adapter.block_table_for(seq).is_some() {
                adapter.activate_request(seq)
            } else {
                adapter.begin_request(seq)
            }
            .map_err(Error::from_reason);
        }
        if self.decoder.ssd_kv.is_some() {
            if self.ssd_kv_owner.is_some() {
                // Exclusive single-owner `SsdKvPool` stores its sole sequence
                // under `PRIMARY_SEQ_ID = 0`.
                self.decoder.active_ssd_seq = None;
            } else {
                self.ensure_ssd_kv_seq_slot_for(seq)?;
                self.decoder.active_ssd_seq = Some(seq);
                if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut()
                    && !ssd_kv.has_seq(seq)
                {
                    let salt = self.pending_turn_salt.get().unwrap_or(0);
                    ssd_kv.begin_seq(seq, salt, &[])?;
                }
            }
        }
        Ok(())
    }
    fn park_active_scheduled_recurrent(&mut self) -> Result<()> {
        self.park_row()
    }
    fn release_scheduled_cache(&mut self, seq: SeqId) -> Result<()> {
        set_last_prefill_slice_synchronized(self, false);
        self.clear_staged_adopted_archive(seq);
        self.active_scheduled_seqs.remove(&seq);
        self.ssd_kv_no_publish_seqs.remove(&seq);
        self.prefill_runs.remove(&seq);
        self.prefix_states.clear_seq_prefix_breakpoints(seq);
        self.decoder.clear_scheduled_chunk_ple_for(seq);
        if self.active_seq == Some(seq) {
            let _ = self.decoder.take_prefill_ckpt();
        }
        // Confirm any open in-place-GDN MTP wave via checked GPU sync BEFORE
        // any unchecked stream drain (`synchronize`, `drain_paged_writes_before_release`)
        // can consume Metal's one-shot command-buffer error while a sibling lane
        // is still waiting to commit.
        self.sync_open_mtp_wave_before_drain(
            "qwen4::mtp::release_cache_eval",
            "qwen4::mtp::release_cache_sync",
        );
        self.sync_open_metal_multi_lane_tree_before_drain(
            "qwen4::multi_lane_tree_metal::release_cache_sync",
        );
        self.abort_scheduled_solo_verify_tree_impl(seq);
        self.abort_scheduled_solo_verify_tree_metal(seq);
        self.abort_scheduled_multi_lane_verify_tree_impl(&[seq]);
        self.abort_scheduled_multi_lane_verify_tree_metal(&[seq]);
        let mut seq_gpu_failed = self.decoder.check_tree_commit_failed(seq).is_err();
        if self.decoder.pending_tree_commit_only_owner(seq) {
            if self
                .decoder
                .flush_pending_tree_commit("qwen4::decoder::release_cache")
                .is_err()
            {
                seq_gpu_failed = true;
                crate::array::synchronize();
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
            }
            self.decoder.discard_pending_tree_commit();
        } else if self.decoder.has_pending_tree_commit() {
            // A live peer owns (or shares) the pending commit: synchronously
            // evaluate and run checked GPU stream sync BEFORE
            // `drain_paged_writes_before_release` runs unchecked
            // `Stream::synchronize()` (which would swallow a Metal execution
            // error). If the commit fails, quarantine every surviving owner by
            // `SeqId`, drop failed buffers after sync, and still release `seq`'s
            // own block table so healthy peers continue unaffected.
            let owners = self.decoder.pending_tree_commit_owners().to_vec();
            if let Err(err) = self
                .decoder
                .eval_pending_tree_commit("qwen4::decoder::release_cache")
            {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    owners = ?owners,
                    error = %err,
                    "live owner's pending Metal tree commit failed during peer cache release; quarantining surviving owners and releasing peer"
                );
                if owners.is_empty() || owners.contains(&seq) {
                    seq_gpu_failed = true;
                }
                crate::array::synchronize();
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
                self.decoder.discard_pending_tree_commit();
                for owner_seq in owners {
                    if owner_seq != seq {
                        self.decoder
                            .mark_tree_commit_failed(owner_seq, err.reason.clone());
                    }
                }
            }
        }
        if self.decoder.check_tree_commit_failed(seq).is_err()
            || self
                .decoder
                .paged
                .as_ref()
                .is_some_and(PagedKVCacheAdapter::is_gpu_sync_faulted)
        {
            seq_gpu_failed = true;
        }
        self.decoder.clear_tree_commit_failed(seq);
        self.prefix_states.clear_row_idle(seq);
        self.discard_bf16_decode_checkpoint(seq);
        self.close_prefix_turn_with_final_opts(seq, None, false, !seq_gpu_failed);
        if self.ssd_kv_owner.is_some_and(|(s, _)| s == seq) {
            self.decoder.clear_gather_block_cache();
            self.deactivate_ssd_kv_and_restore_paged()?;
            return Ok(());
        }
        if self.decoder.ssd_kv.is_some() && self.ssd_kv_owner.is_none() {
            self.decoder.abort_ssd_kv_prefetch();
            self.decoder.clear_ssd_kv_prefetch_for_seq(seq);
            self.decoder.clear_gather_block_cache();
            if self.decoder.active_ssd_seq == Some(seq) {
                self.decoder.active_ssd_seq = None;
            }
            self.try_restore_retryable_ssd_kv_planes();
            if self.ssd_kv_is_poisoned() {
                let _ = self.recover_poisoned_ssd_kv_pool();
                return Ok(());
            }
            let mut should_restore = false;
            let mut poisoned_after = false;
            if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                if ssd_kv.has_seq(seq) {
                    let _ = ssd_kv.eval_pending_gpu_writes();
                    if ssd_kv.release_seq(seq).is_err() {
                        poisoned_after = true;
                    }
                }
                if !poisoned_after {
                    if ssd_kv.is_gpu_faulted()
                        || !ssd_kv.has_normal_kv_planes()
                        || ssd_kv.check_writer_health().is_err()
                    {
                        poisoned_after = true;
                    } else {
                        self.ssd_prefix_cells.prune_dead(ssd_kv);
                    }
                }
            }
            if !poisoned_after {
                self.prune_orphaned_ssd_kv_slabs();
                if self.ssd_kv_is_poisoned() {
                    poisoned_after = true;
                } else if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
                    should_restore = ssd_kv.active_seq_count() == 0
                        && self.open_turns.is_empty()
                        && (ssd_kv.cached_unpinned_slab_count() == 0
                            || self.ssd_prefix_cells.is_empty());
                }
            }
            if poisoned_after {
                let _ = self.recover_poisoned_ssd_kv_pool();
            } else if should_restore {
                self.deactivate_ssd_kv_and_restore_paged()?;
            }
            return Ok(());
        }
        let Some(adapter) = self.decoder.paged.as_mut() else {
            return Ok(());
        };
        if adapter.block_table_for(seq).is_some() {
            drain_paged_writes_before_release(adapter);
            adapter
                .release_request_for(seq)
                .map(|_| ())
                .map_err(Error::from_reason)?;
            if let Some(active) = self.active_seq
                && active != seq
                && adapter.block_table_for(active).is_some()
            {
                let _ = adapter.activate_request(active);
            }
        }
        self.decoder.clear_gather_block_cache();
        Ok(())
    }
    /// A preempted turn's blocks go back without publishing unverified tail
    /// rows: its replay resumes from its stored states, while
    /// [`Self::preempt_scheduled_cache_with_prompt`] preserves substantial
    /// mid-prefill (`>= 2048`) and long-reply (`>= prompt_replay + 2048`)
    /// rolling checkpoints onto SSD on a best-effort basis.
    fn preempt_scheduled_cache(
        &mut self,
        seq: SeqId,
        cache_salt: u64,
        mode: crate::engine::scheduler::PreemptionMode,
    ) -> Result<()> {
        self.preempt_scheduled_cache_with_prompt(seq, u32::MAX, cache_salt, mode)
    }

    fn preempt_scheduled_cache_with_prompt(
        &mut self,
        seq: SeqId,
        prompt_tokens: u32,
        _cache_salt: u64,
        _mode: crate::engine::scheduler::PreemptionMode,
    ) -> Result<()> {
        set_last_prefill_slice_synchronized(self, false);
        let victim_has_media = self.seq_has_media(seq);
        let mut victim_gpu_failed = self.decoder.check_tree_commit_failed(seq).is_err();
        self.media_specs.remove(&seq);
        self.ssd_kv_no_publish_seqs.remove(&seq);
        self.prefill_runs.remove(&seq);
        self.prefix_states.clear_seq_prefix_breakpoints(seq);
        self.decoder.clear_scheduled_chunk_ple_for(seq);
        if self.active_seq == Some(seq) {
            let _ = self.decoder.take_prefill_ckpt();
        }
        self.sync_open_mtp_wave_before_drain(
            "qwen4::mtp::preempt_cache_eval",
            "qwen4::mtp::preempt_cache_sync",
        );
        self.sync_open_metal_multi_lane_tree_before_drain(
            "qwen4::multi_lane_tree_metal::preempt_cache_sync",
        );
        self.abort_scheduled_solo_verify_tree_impl(seq);
        self.abort_scheduled_solo_verify_tree_metal(seq);
        self.abort_scheduled_multi_lane_verify_tree_impl(&[seq]);
        self.abort_scheduled_multi_lane_verify_tree_metal(&[seq]);
        if self.decoder.pending_tree_commit_only_owner(seq) {
            if self
                .decoder
                .flush_pending_tree_commit("qwen4::decoder::preempt_cache")
                .is_err()
            {
                victim_gpu_failed = true;
                crate::array::synchronize();
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
            }
            self.decoder.discard_pending_tree_commit();
        } else if self.decoder.has_pending_tree_commit() {
            // Live peer owns (or shares) the pending commit: synchronously
            // confirm completion BEFORE `drain_paged_writes_before_release` can
            // swallow a Metal error. If the commit fails, quarantine every
            // surviving owner by `SeqId`, drop failed buffers after sync, and
            // still release the preemption victim's block table so memory-
            // pressure preemption never strands it.
            let owners = self.decoder.pending_tree_commit_owners().to_vec();
            if let Err(err) = self
                .decoder
                .eval_pending_tree_commit("qwen4::decoder::preempt_cache")
            {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    owners = ?owners,
                    error = %err,
                    "live owner's pending Metal tree commit failed during peer preemption; quarantining surviving owners and releasing victim"
                );
                if owners.is_empty() || owners.contains(&seq) {
                    victim_gpu_failed = true;
                }
                crate::array::synchronize();
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
                self.decoder.discard_pending_tree_commit();
                for owner_seq in owners {
                    if owner_seq != seq {
                        self.decoder
                            .mark_tree_commit_failed(owner_seq, err.reason.clone());
                    }
                }
            }
        }
        if self.decoder.check_tree_commit_failed(seq).is_err()
            || self
                .decoder
                .paged
                .as_ref()
                .is_some_and(PagedKVCacheAdapter::is_gpu_sync_faulted)
        {
            victim_gpu_failed = true;
        }
        self.decoder.clear_tree_commit_failed(seq);
        self.prefix_states.clear_row_idle(seq);

        // Best-effort SSD preservation BEFORE releasing `BlockTable` or
        // `rows[seq]`. Strictly skips GPU allocation/quantization work during
        // preemption (promotes already-captured rolling checkpoints only, which
        // are captured every 512 tokens in live decode) and never blocks
        // `release_request_for(seq)`.
        let mut expedite_id: Option<EntryId> = None;
        if !victim_gpu_failed {
            // (A) Mid-prefill progress in `prefix_states.turns[seq]`.
            if let Some(turn) = self.prefix_states.turns.get(&seq) {
                if let Some((id, _)) = turn.replay {
                    expedite_id = Some(id);
                } else if turn.publish
                    && !turn.is_media
                    && !victim_has_media
                    && let Some(cp_id) = turn.checkpoint
                    && let Some(depth) = self
                        .prefix_states
                        .store
                        .get(cp_id)
                        .filter(|e| {
                            e.ram().is_some()
                                && e.depth() >= crate::disk_tier::prefix_disk::MINIMUM_ROWS
                        })
                        .map(|e| e.depth())
                {
                    self.prefix_states.store.reuse(cp_id, false);
                    self.prefix_states
                        .touch_entry(cp_id, std::time::Instant::now());
                    self.prefix_states.bump_probe_generation();
                    if let Some(turn_mut) = self.prefix_states.turns.get_mut(&seq) {
                        turn_mut.checkpoint = None;
                    }
                    if let Some(disk) = self.disk.as_mut() {
                        let draft = self
                            .prefix_states
                            .store
                            .get(cp_id)
                            .and_then(|e| e.ram())
                            .and_then(|cell| cell.draft.as_ref());
                        disk.drops(memory_drops(&self.prefix_states.counters));
                        disk.published(
                            &self.prefix_states.store,
                            seq,
                            depth,
                            draft,
                            Some(cp_id),
                            false,
                        );
                    }
                    expedite_id = Some(cp_id);
                }
            }

            // (B) Long-reply decode progress (`>= prompt_replay + MINIMUM_ROWS`):
            // promote the existing rolling checkpoint to durable Ordinary and
            // expedite to SSD without any GPU cell allocation during preemption.
            if !victim_has_media
                && self.decode_checkpoint_enabled()
                && prompt_tokens != u32::MAX
                && let Some(track) = self.prefix_states.decode_tracks.get(&seq).copied()
                && track.reuse
                && !track.is_media
                && let Some((cp_id, cp_pub, depth)) = track.checkpoint
            {
                let prompt_replay = (prompt_tokens.saturating_sub(1) as usize
                    / prefix_state::BLOCK_ROWS)
                    * prefix_state::BLOCK_ROWS;
                let threshold =
                    prompt_replay.saturating_add(crate::disk_tier::prefix_disk::MINIMUM_ROWS);
                if depth >= threshold && depth > 0 && depth.is_multiple_of(prefix_state::BLOCK_ROWS)
                {
                    let valid_meta = (|| {
                        let entry = self.prefix_states.store.get(cp_id)?;
                        if entry.publication() != cp_pub
                            || entry.salt() != track.salt
                            || entry.depth() != depth
                            || entry.ram().is_none()
                        {
                            return None;
                        }
                        let adapter = self.decoder.paged.as_ref()?;
                        let req_tokens = adapter.request_tokens_for(seq)?;
                        if req_tokens.len() < depth || &req_tokens[..depth] != entry.tokens() {
                            return None;
                        }
                        let blocks = depth / prefix_state::BLOCK_ROWS;
                        let mut extra_keys = entry.extra_keys().to_vec();
                        if extra_keys.len() > blocks {
                            return None;
                        }
                        extra_keys.resize(blocks, Vec::new());
                        Some((
                            entry.tokens().to_vec(),
                            extra_keys,
                            entry.chain().to_vec(),
                            entry.salt(),
                        ))
                    })();
                    if let Some((tokens, extra_keys, chain, salt)) = valid_meta {
                        let registered = self.decoder.paged.as_mut().is_some_and(|adapter| {
                            let prev_active = adapter.active_seq_id();
                            let ok = if adapter.activate_request(seq).is_ok() {
                                register_committed_blocks_incremental(
                                    adapter,
                                    depth,
                                    &extra_keys,
                                    salt,
                                    &chain,
                                )
                            } else {
                                false
                            };
                            if let Some(prev) = prev_active
                                && prev != seq
                                && adapter.block_table_for(prev).is_some()
                            {
                                let _ = adapter.activate_request(prev);
                            }
                            ok
                        });
                        if registered {
                            self.prefix_states.decode_tracks.remove(&seq);
                            self.prefix_states.decode_chains.remove(&seq);
                            self.prefix_states.store.reuse(cp_id, false);
                            self.prefix_states
                                .touch_entry(cp_id, std::time::Instant::now());
                            self.prefix_states.bump_probe_generation();
                            let grid = self.decoder.prefill_slice_size();
                            if let Some(disk) = self.disk.as_mut() {
                                disk.drops(memory_drops(&self.prefix_states.counters));
                                disk.start(seq, &tokens, &extra_keys, &chain, salt, grid);
                                disk.published(
                                    &self.prefix_states.store,
                                    seq,
                                    depth,
                                    None,
                                    Some(cp_id),
                                    false,
                                );
                            }
                            expedite_id = Some(cp_id);
                        }
                    }
                }
            }
        }

        self.discard_bf16_decode_checkpoint(seq);
        let _ = self.decoder.pause_taps();
        self.decoder.clear_rotary_tables();
        self.close_prefix_turn_with_final_opts(seq, expedite_id, true, !victim_gpu_failed);
        self.reset_draft_lane(seq);
        if self.decoder.ssd_kv.is_some() {
            self.decoder.abort_ssd_kv_prefetch();
            self.decoder.clear_ssd_kv_prefetch_for_seq(seq);
            self.decoder.clear_gather_block_cache();
            self.try_restore_retryable_ssd_kv_planes();
            if self.ssd_kv_is_poisoned() {
                let _ = self.recover_poisoned_ssd_kv_pool();
                return Ok(());
            }
            if self.ssd_kv_owner.is_some_and(|(s, _)| s == seq) {
                self.deactivate_ssd_kv_and_restore_paged()?;
                return Ok(());
            }
            if self.decoder.active_ssd_seq == Some(seq) {
                self.decoder.active_ssd_seq = None;
            }
            let mut should_restore = false;
            let mut poisoned_after = false;
            if let Some(ssd_kv) = self.decoder.ssd_kv.as_mut() {
                if ssd_kv.has_seq(seq) {
                    let _ = ssd_kv.eval_pending_gpu_writes();
                    if ssd_kv.release_seq(seq).is_err() {
                        poisoned_after = true;
                    }
                }
                if !poisoned_after {
                    if ssd_kv.is_gpu_faulted()
                        || !ssd_kv.has_normal_kv_planes()
                        || ssd_kv.check_writer_health().is_err()
                    {
                        poisoned_after = true;
                    } else {
                        self.ssd_prefix_cells.prune_dead(ssd_kv);
                    }
                }
            }
            if !poisoned_after {
                self.prune_orphaned_ssd_kv_slabs();
                if self.ssd_kv_is_poisoned() {
                    poisoned_after = true;
                } else if let Some(ssd_kv) = self.decoder.ssd_kv.as_ref() {
                    should_restore = ssd_kv.active_seq_count() == 0
                        && self.open_turns.is_empty()
                        && (ssd_kv.cached_unpinned_slab_count() == 0
                            || self.ssd_prefix_cells.is_empty());
                }
            }
            if poisoned_after {
                let _ = self.recover_poisoned_ssd_kv_pool();
            } else if should_restore {
                self.deactivate_ssd_kv_and_restore_paged()?;
            }
            return Ok(());
        }
        let adapter = self.decoder.paged.as_mut().ok_or_else(|| {
            Error::from_reason("qwen4_exp cache manager is unavailable during preemption")
        })?;
        if adapter.block_table_for(seq).is_some() {
            drain_paged_writes_before_release(adapter);
            adapter
                .release_request_for(seq)
                .map_err(Error::from_reason)?;
            if let Some(active) = self.active_seq
                && active != seq
                && adapter.block_table_for(active).is_some()
            {
                let _ = adapter.activate_request(active);
            }
        }
        self.decoder.clear_gather_block_cache();
        Ok(())
    }
    fn release_scheduled_recurrent_for(&mut self, seq: SeqId) {
        set_last_prefill_slice_synchronized(self, false);
        self.media_specs.remove(&seq);
        self.prefill_runs.remove(&seq);
        self.prefix_states.clear_seq_prefix_breakpoints(seq);
        self.decoder.clear_scheduled_chunk_ple_for(seq);
        self.sync_open_mtp_wave_before_drain(
            "qwen4::mtp::release_recurrent_eval",
            "qwen4::mtp::release_recurrent_sync",
        );
        self.sync_open_metal_multi_lane_tree_before_drain(
            "qwen4::multi_lane_tree_metal::release_recurrent_sync",
        );
        self.abort_scheduled_solo_verify_tree_impl(seq);
        self.abort_scheduled_solo_verify_tree_metal(seq);
        self.abort_scheduled_multi_lane_verify_tree_impl(&[seq]);
        self.abort_scheduled_multi_lane_verify_tree_metal(&[seq]);
        // Only flush/discard a pending Metal tree commit when `seq` is its SOLE
        // owner; if `self.active_seq == Some(seq)` and a surviving peer owns or
        // shares a pending commit, confirm and quarantine surviving peers BEFORE
        // `self.decoder.reset()` discards `pending_tree_commit_seqs`.
        if self.decoder.pending_tree_commit_only_owner(seq) {
            if self
                .decoder
                .flush_pending_tree_commit("qwen4::decoder::release_recurrent")
                .is_err()
            {
                crate::array::synchronize();
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
            }
            self.decoder.discard_pending_tree_commit();
        } else if self.active_seq == Some(seq) && self.decoder.has_pending_tree_commit() {
            let owners = self.decoder.pending_tree_commit_owners().to_vec();
            if let Err(err) = self
                .decoder
                .eval_pending_tree_commit("qwen4::decoder::release_recurrent")
            {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    owners = ?owners,
                    error = %err,
                    "live peer's pending Metal tree commit failed during active recurrent release; quarantining surviving peers"
                );
                crate::array::synchronize();
                self.discard_unverified_device_draft_windows_after_gpu_failure(None);
                self.decoder.discard_pending_tree_commit();
                for owner_seq in owners {
                    if owner_seq != seq {
                        self.decoder
                            .mark_tree_commit_failed(owner_seq, err.reason.clone());
                    }
                }
            }
        }
        self.decoder.clear_tree_commit_failed(seq);
        self.discard_bf16_decode_checkpoint(seq);
        self.close_prefix_turn(seq);
        self.reset_draft_lane(seq);
        self.rows.remove(&seq);
        self.invalidate_parked_saved_history(seq);
        self.row_last_used.remove(&seq);
        self.prefix_states.clear_row_idle(seq);
        self.mtp.release(seq);
        self.decoder.clear_gather_block_cache();
        if self.active_seq == Some(seq) {
            let _ = self.decoder.pause_taps();
            self.decoder.clear_rotary_tables();
            let _ = self.decoder.take_prefill_ckpt();
            self.decoder.reset();
            self.active_seq = None;
            self.clear_saved_history();
        }
    }
    fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        let _ = super::weights::maybe_release_pinned_ple_on_critical_pressure();
        let logits = self.in_decode_pass(|inner| inner.decode_step_rows(rows))?;
        // On live Metal and CUDA fast mode while a turn is open, skip
        // synchronous `top_up_disk` (which triggers `PoolBlocks::begin` GPU
        // sync + D2H copy every 250 ms) and poll async SSD landings instead.
        // SSD write-behind still runs on turn close (`close_prefix_turn_with_final`)
        // and idle `tick_state_disk` (and on every step under `#[cfg(test)]`).
        if !cfg!(any(test, feature = "test-hooks"))
            && crate::accelerator::host_has_metal()
            && (!self.open_turns.is_empty() || self.exclusive_turn)
        {
            self.poll_disk_landings();
        } else if crate::accelerator::host_has_metal() || !super::cuda_qwen4_fast_enabled() {
            self.top_up_disk();
        }
        Ok(logits)
    }
    fn tick_state_disk(&mut self, tick: crate::models::qwen3_5::dflash2_state::disk::Tick) -> bool {
        if !cfg!(any(test, feature = "test-hooks"))
            && (crate::accelerator::host_has_metal() || super::cuda_qwen4_fast_enabled())
            && (!self.open_turns.is_empty() || self.exclusive_turn)
        {
            let landed = if !crate::accelerator::host_has_metal()
                && crate::accelerator::cuda_ops_available()
                && super::cuda_qwen4_fast_enabled()
                && matches!(
                    tick,
                    crate::models::qwen3_5::dflash2_state::disk::Tick::Full { .. }
                ) {
                self.tick_disk_active()
            } else {
                self.poll_disk_landings()
            };
            if !self.exclusive_turn && !self.open_turns.is_empty() {
                self.maybe_demote_idle_owners_while_active();
            }
            return landed;
        }
        let landed = self.top_up_disk();
        if !self.open_turns.is_empty() {
            self.maybe_demote_idle_owners_while_active();
        } else {
            self.maybe_demote_idle_prefixes();
        }
        landed
    }
    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        self.saved_history = super::SavedHistory::Override(history);
    }
    fn install_owner_state(&mut self, seq: SeqId, state: &Vec<u32>) {
        // Admission reads media identity and live history before it allocates
        // pages. Select the matching auxiliary row at that same boundary.
        let _ = self.activate_row(seq);
        self.saved_history = super::SavedHistory::Override(state.clone());
    }
    fn owner_tokens(state: &Vec<u32>) -> &[u32] {
        state
    }
    fn capture_owner_state(&mut self, _: SeqId) -> Vec<u32> {
        self.saved_history_slice().to_vec()
    }
    fn release_owner_resources(
        &mut self,
        seq_id: Option<SeqId>,
        _state: Option<&Self::OwnerState>,
    ) -> Result<()> {
        if let Some(seq) = seq_id {
            self.release_scheduled_cache(seq)?;
            self.release_scheduled_recurrent_for(seq);
            if self.ssd_kv_owner.is_some_and(|(s, _)| s == seq) {
                self.deactivate_ssd_kv_and_restore_paged()?;
            }
        }
        Ok(())
    }
    fn build_scheduled_prefix(
        &self,
        base: &Prefix,
        cached: usize,
        suffix: usize,
        _: Vec<u32>,
        _: bool,
    ) -> Prefix {
        Prefix {
            cached,
            suffix,
            match_source: base.match_source,
        }
    }
    /// A whole turn on its owner's row, landing in the owner tables as a
    /// scheduled turn does. Authorizes LRU eviction of idle parked owners on
    /// KV/lane/`state_room` pressure while preserving evicted owners as
    /// history-only entries in `owner_sequences`/`owner_states` (matching
    /// `HybridSchedulerState::release_owner`; `execute_barrier` drops
    /// `owner_last_used` automatically once `block_table_for` and
    /// `turn_end_stamp` are gone).
    fn execute_chat_barrier(
        &mut self,
        command: crate::engine::cmd::ChatCmd,
        owners: crate::engine::hybrid_scheduler::SchedulerOwnerContext<'_, Vec<u32>>,
    ) {
        let prior_history = crate::engine::hybrid_scheduler::chat_cmd_config(&command)
            .and_then(|cfg| {
                let owner = cfg.cache_owner_id.as_deref().unwrap_or("");
                owners.owner_states.get(owner)
            })
            .cloned();
        let barrier = ChatBarrierGuard::enter(self);
        let inner = &mut *barrier.0;
        let sub_owners = crate::engine::hybrid_scheduler::SchedulerOwnerContext {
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
                    && inner.saved_history_slice().is_empty()
                    && !history.is_empty()
                {
                    inner.saved_history = super::SavedHistory::Override(history);
                }
                Ok(())
            },
            |inner| inner.saved_history_slice().to_vec(),
            |inner| {
                if let Some(seq) = inner.active_seq
                    && inner.decoder.history.is_empty()
                {
                    if let Some(adapter) = inner.decoder.paged.as_mut() {
                        let _ = adapter.release_request_for(seq);
                    } else if inner.ssd_kv_owner.is_some_and(|(s, _)| s == seq) {
                        let _ = inner.deactivate_ssd_kv_and_restore_paged();
                    }
                    inner.release_scheduled_recurrent_for(seq);
                } else if let Err(err) = inner.park_row() {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp",
                        seq = ?inner.active_seq,
                        error = %err,
                        "failed to flush pending Metal tree commit on barrier teardown; invalidating active sequence"
                    );
                    crate::array::synchronize();
                    inner.decoder.discard_pending_tree_commit();
                    if let Some(seq) = inner.active_seq {
                        if let Some(adapter) = inner.decoder.paged.as_mut() {
                            let _ = adapter.release_request_for(seq);
                        } else if inner.ssd_kv_owner.is_some_and(|(s, _)| s == seq) {
                            let _ = inner.deactivate_ssd_kv_and_restore_paged();
                        }
                        inner.release_scheduled_recurrent_for(seq);
                    }
                }
            },
        );
    }
    fn step_executor(&mut self) -> Self::StepExecutor<'_> {
        let _ = super::weights::maybe_release_pinned_ple_on_critical_pressure();
        HybridStepExecutor::new(self)
    }
}

/// RAII guard that sets `Inner::in_chat_barrier = true` on entry and resets it
/// on drop (including panic unwinds).
struct ChatBarrierGuard<'a>(&'a mut Inner);

impl<'a> ChatBarrierGuard<'a> {
    fn enter(inner: &'a mut Inner) -> Self {
        inner.evicted_barrier_seqs.clear();
        inner.in_chat_barrier = true;
        Self(inner)
    }
}

impl Drop for ChatBarrierGuard<'_> {
    fn drop(&mut self) {
        self.0.in_chat_barrier = false;
        let evicted = std::mem::take(&mut self.0.evicted_barrier_seqs);
        for victim in evicted {
            self.0.reset_draft_lane(victim);
        }
    }
}

enum StateRoomPlan {
    Ready {
        idle_victims: Vec<SeqId>,
        victims: Vec<EntryId>,
        freed: u64,
    },
    RefusedRoom,
    RefusedLive,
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

fn collect_idle_kv_victims_lru(
    adapter: &PagedKVCacheAdapter,
    rows: &std::collections::HashMap<SeqId, super::decoder::DecoderState>,
    row_last_used: &std::collections::HashMap<SeqId, u64>,
    open_turns: &std::collections::HashSet<SeqId>,
    active_seq: Option<SeqId>,
    keep_seq: SeqId,
) -> Vec<SeqId> {
    let mut victims: Vec<SeqId> = rows
        .keys()
        .copied()
        .filter(|id| {
            *id != keep_seq && !open_turns.contains(id) && adapter.block_table_for(*id).is_some()
        })
        .collect();
    if let Some(active) = active_seq
        && active != keep_seq
        && !open_turns.contains(&active)
        && adapter.block_table_for(active).is_some()
        && !victims.contains(&active)
    {
        victims.push(active);
    }
    for id in adapter.live_seq_ids() {
        if id != keep_seq && !open_turns.contains(&id) && !victims.contains(&id) {
            victims.push(id);
        }
    }
    victims.sort_by_key(|id| (row_last_used.get(id).copied().unwrap_or(0), *id));
    victims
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
    adapter: &mut PagedKVCacheAdapter,
    victims: &[SeqId],
    required: u32,
    prev_shortfall: &mut Option<u32>,
) -> BarrierHeadroom {
    let mut telemetry = adapter.block_telemetry().unwrap_or_default();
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
        adapter.grow_for(required);
        telemetry = adapter.block_telemetry().unwrap_or_default();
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
            adapter.try_grow_pool(new_shortfall);
            telemetry = adapter.block_telemetry().unwrap_or_default();
            available = telemetry
                .free_blocks
                .saturating_add(telemetry.evictable_blocks);
            if available >= required {
                return BarrierHeadroom::Ready;
            }
        }
    }
    if victims.is_empty() {
        return BarrierHeadroom::Unfulfillable;
    }
    let reclaimable =
        u32::try_from(adapter.releasable_blocks_of(victims).len()).unwrap_or(u32::MAX);
    let max_with_evictions = available.saturating_add(reclaimable);
    if max_with_evictions < required {
        let min_growth = required.saturating_sub(max_with_evictions);
        let grow_room = telemetry
            .max_total_blocks
            .saturating_sub(telemetry.total_blocks);
        if grow_room < min_growth || !adapter.try_grow_pool(min_growth) {
            return BarrierHeadroom::Unfulfillable;
        }
        telemetry = adapter.block_telemetry().unwrap_or_default();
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

#[allow(clippy::too_many_arguments)]
fn reclaim_prefix_states_for_pool_growth_parts(
    c: &super::config::Config,
    prefill_chunk_size: usize,
    context_window: usize,
    memory_plan: &crate::engine::memory_plan::MemoryPlan,
    adapter: &PagedKVCacheAdapter,
    held: u64,
    additional_blocks: u32,
    prefix_states: &mut prefix_state::States,
    disk: Option<&super::prefix_disk::Disk>,
    telemetry: &super::prefix_disk::Telemetry,
) -> u64 {
    if additional_blocks == 0 || prefix_states.bytes() == 0 {
        return 0;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    if prefix_states.room_override.is_some() {
        return 0;
    }
    let Ok(telem) = adapter.block_telemetry() else {
        return 0;
    };
    if telem.total_blocks >= telem.max_total_blocks || telem.free_blocks >= additional_blocks {
        return 0;
    }
    let Ok(physical) = adapter.bytes_per_block() else {
        return 0;
    };
    let grow_blocks = additional_blocks
        .saturating_sub(telem.free_blocks)
        .min(telem.max_total_blocks.saturating_sub(telem.total_blocks));
    if grow_blocks == 0 {
        return 0;
    }
    let projected_total = telem
        .total_blocks
        .saturating_add(grow_blocks)
        .min(telem.max_total_blocks);
    let projected_pool =
        Inner::build_pool_charge(c, projected_total, telem.max_total_blocks, physical);
    let projected_room = super::memory::live_state_room(
        memory_plan.dynamic_budget_bytes,
        super::memory::prefill_scratch(c, prefill_chunk_size, context_window),
        &projected_pool,
        held,
    );
    let room_shortfall = prefix_states.bytes().saturating_sub(projected_room);
    let grow_bytes = u64::from(grow_blocks).saturating_mul(physical);
    let live_shortfall = if memory_plan.ceiling_bytes() > 0 {
        super::memory::live_memory().map_or(0, |live| {
            live.active_bytes
                .saturating_add(live.registered_pool_bytes)
                .saturating_add(grow_bytes)
                .saturating_sub(memory_plan.ceiling_bytes())
        })
    } else {
        0
    };
    let shortfall = room_shortfall.max(live_shortfall);
    if shortfall == 0 {
        return 0;
    }
    let freed = prefix_states.reclaim_with(shortfall, &|entry| {
        disk.is_some_and(|disk| disk.entry_ssd_intact(entry))
    });
    if freed > 0 {
        telemetry.sync(prefix_states);
    }
    freed
}

struct SsdKvMigrationCtx<'a> {
    decoder: &'a mut super::decoder::Decoder,
    memory_plan: &'a crate::engine::memory_plan::MemoryPlan,
    pool_guard: &'a Option<crate::cache_limit::PoolCacheLimitGuard>,
    ssd_kv_owner: &'a mut Option<(SeqId, u64)>,
    paged_restore_pending: &'a mut bool,
    rows: &'a mut std::collections::HashMap<SeqId, super::decoder::DecoderState>,
    row_last_used: &'a mut std::collections::HashMap<SeqId, u64>,
    mtp: &'a mut super::mtp::State,
    prefix_states: &'a mut prefix_state::States,
    disk: &'a mut Option<super::prefix_disk::Disk>,
    telemetry: &'a Arc<super::prefix_disk::Telemetry>,
    evicted_barrier_seqs: &'a mut Vec<SeqId>,
    saved_history: &'a mut super::SavedHistory,
    media_specs: &'a mut std::collections::HashMap<SeqId, super::media::MediaPrefixSpec>,
    prefill_runs: &'a mut std::collections::HashMap<SeqId, super::decoder::ResumablePrefill>,
    in_chat_barrier: bool,
}

struct SsdKvMigrationRequest {
    plan: super::load_plan::SsdKvPlan,
    seq: SeqId,
    salt: u64,
    preserve_live_prefix: bool,
    had_live_paged: bool,
    tore_down_broken_ssd_kv: bool,
}

fn invalidate_parked_saved_history_slot(saved_history: &mut super::SavedHistory, seq: SeqId) {
    if matches!(
        *saved_history,
        super::SavedHistory::ParkedSeq { seq: s, .. } if s == seq
    ) {
        *saved_history = super::SavedHistory::DecoderPrefix(0);
    }
}

fn check_ssd_kv_headroom_parts(
    memory_plan: &crate::engine::memory_plan::MemoryPlan,
    pool_guard: &Option<crate::cache_limit::PoolCacheLimitGuard>,
    expected_ssd_bytes: u64,
) -> Option<Error> {
    let ceiling = memory_plan.ceiling_bytes();
    if ceiling == 0 {
        return None;
    }
    let live = super::memory::live_memory()?;
    let sibling_pools = crate::cache_limit::coordinator()
        .registered_pool_bytes_excluding(pool_guard.as_ref().map(|g| g.id()));
    let projected = live
        .active_bytes
        .saturating_add(sibling_pools)
        .saturating_add(expected_ssd_bytes);
    if projected > ceiling {
        Some(Error::from_reason(format!(
            "Qwen4 SSD KV activation declined: projected GPU memory ({:.1} MiB = active {:.1} MiB + sibling pools {:.1} MiB + SSD KV {:.1} MiB) exceeds memory ceiling ({:.1} MiB)",
            projected as f64 / (1024.0 * 1024.0),
            live.active_bytes as f64 / (1024.0 * 1024.0),
            sibling_pools as f64 / (1024.0 * 1024.0),
            expected_ssd_bytes as f64 / (1024.0 * 1024.0),
            ceiling as f64 / (1024.0 * 1024.0),
        )))
    } else {
        None
    }
}

fn log_ssd_kv_deactivating(stats: &super::ssd_kv::SsdKvStats) {
    if stats.ssd_reads > 0 || stats.ssd_writes > 0 {
        tracing::info!(
            "Qwen4Exp ssd_kv: deactivating (hot_hits={}, inflight_hits={}, ssd_reads={} [{} blocks, {:.1} MiB, {:.1} ms], evictions={}, ssd_writes={} [{} blocks, {:.1} MiB], gpu_syncs={}, sub_tiles={})",
            stats.hot_hits,
            stats.inflight_hits,
            stats.ssd_reads,
            stats.ssd_read_blocks,
            stats.ssd_read_bytes as f64 / (1024.0 * 1024.0),
            stats.ssd_read_micros as f64 / 1000.0,
            stats.evictions,
            stats.ssd_writes,
            stats.ssd_write_blocks,
            stats.ssd_write_bytes as f64 / (1024.0 * 1024.0),
            stats.gpu_syncs,
            stats.prefill_sub_tiles,
        );
    }
}

/// Verify `memory_plan.pool` exists and projected GPU memory for restoring
/// `LayerKVPool` at runway (`active_bytes + sibling_pools + projected_runway +
/// RESTORE_STAGING_BYTES`) fits within `memory_plan.ceiling_bytes()`.
/// Caller MUST hold `crate::cache_limit::pool_growth_lock()`.
fn check_paged_restore_headroom_parts(
    config: &super::config::Config,
    memory_plan: &crate::engine::memory_plan::MemoryPlan,
    pool_guard: &Option<crate::cache_limit::PoolCacheLimitGuard>,
) -> Result<()> {
    let Some(pool_plan) = memory_plan.pool else {
        return Err(Error::from_reason(
            "Qwen4 paged KV pool plan missing; cannot restore LayerKVPool after SSD KV teardown",
        ));
    };
    let ceiling = memory_plan.ceiling_bytes();
    if ceiling > 0
        && let Some(live) = super::memory::live_memory()
    {
        let logical_runway =
            u64::from(pool_plan.runway_blocks).saturating_mul(pool_plan.bytes_per_block);
        let projected_runway = super::load_plan::projected_initial_pool_resident_bytes(
            config,
            pool_plan.runway_blocks,
            pool_plan.max_blocks,
        )
        .max(logical_runway);
        let runway_bytes = projected_runway.saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES);
        let sibling_pools = crate::cache_limit::coordinator()
            .registered_pool_bytes_excluding(pool_guard.as_ref().map(|g| g.id()));
        let projected = live
            .active_bytes
            .saturating_add(sibling_pools)
            .saturating_add(runway_bytes);
        if projected > ceiling {
            return Err(Error::from_reason(format!(
                "Qwen4 paged KV pool restore declined: projected GPU memory ({:.1} MiB = active {:.1} MiB + sibling pools {:.1} MiB + runway+staging {:.1} MiB) exceeds memory ceiling ({:.1} MiB)",
                projected as f64 / (1024.0 * 1024.0),
                live.active_bytes as f64 / (1024.0 * 1024.0),
                sibling_pools as f64 / (1024.0 * 1024.0),
                runway_bytes as f64 / (1024.0 * 1024.0),
                ceiling as f64 / (1024.0 * 1024.0),
            )));
        }
    }
    Ok(())
}

/// Recreate the paged `LayerKVPool` from `memory_plan.pool`.
/// Caller MUST hold `crate::cache_limit::pool_growth_lock()`.
fn restore_paged_pool_locked_parts(
    decoder: &mut super::decoder::Decoder,
    memory_plan: &crate::engine::memory_plan::MemoryPlan,
    pool_guard: &Option<crate::cache_limit::PoolCacheLimitGuard>,
    disk: &Option<super::prefix_disk::Disk>,
    paged_restore_pending: &mut bool,
) -> Result<()> {
    check_paged_restore_headroom_parts(&decoder.config, memory_plan, pool_guard)?;
    let Some(pool_plan) = memory_plan.pool else {
        return Err(Error::from_reason(
            "Qwen4 paged KV pool plan missing; cannot restore LayerKVPool after SSD KV teardown",
        ));
    };
    let ceiling = memory_plan.ceiling_bytes();
    let restore_plan = crate::engine::memory_plan::PoolPlan {
        initial_blocks: pool_plan.runway_blocks,
        ..pool_plan
    };
    let mut adapter = create(&decoder.config, &restore_plan, ceiling)?;
    adapter
        .layer_kv_pool()
        .hold_resident()
        .map_err(Error::from_reason)?;
    if let Some(disk) = disk {
        disk.attach(&mut adapter);
    }
    if let Some(guard) = pool_guard.as_ref() {
        crate::engine::persistence::attach_pool_growth_notifier(&mut adapter, guard);
    }
    decoder
        .weights
        .live
        .sync_prefix_cache_evictions(adapter.prefix_cache_evictions());
    decoder.paged = Some(adapter);
    *paged_restore_pending = false;
    Ok(())
}

fn restore_paged_pool_parts(
    decoder: &mut super::decoder::Decoder,
    memory_plan: &crate::engine::memory_plan::MemoryPlan,
    pool_guard: &Option<crate::cache_limit::PoolCacheLimitGuard>,
    disk: &Option<super::prefix_disk::Disk>,
    paged_restore_pending: &mut bool,
) -> Result<()> {
    let _growth_guard = crate::cache_limit::pool_growth_lock()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    restore_paged_pool_locked_parts(
        decoder,
        memory_plan,
        pool_guard,
        disk,
        paged_restore_pending,
    )
}

/// Shared zero-double-allocation switch from `LayerKVPool` (or a torn-down
/// broken `SsdKvPool`) to `SsdKvPool`, used by both
/// [`Inner::activate_ssd_kv_checked`] and [`BarrierKvReclaimer::ensure_kv_headroom`].
///
/// Appends every evicted parked peer `SeqId` to `evicted_peers` (including when
/// post-commit allocation/hydration subsequently fails) so callers with access
/// to `Inner::draft` can immediately reset their draft lanes.
fn migrate_paged_to_ssd_kv(
    ctx: &mut SsdKvMigrationCtx<'_>,
    req: SsdKvMigrationRequest,
    evicted_peers: &mut Vec<SeqId>,
) -> std::result::Result<(), (Error, bool)> {
    let SsdKvMigrationRequest {
        plan,
        seq,
        salt,
        preserve_live_prefix,
        had_live_paged,
        tore_down_broken_ssd_kv,
    } = req;
    if plan.hot_slots_per_layer == 0 {
        let err = Error::from_reason("Qwen4 SSD KV plan has hot_slots_per_layer == 0");
        if tore_down_broken_ssd_kv
            && let Err(restore_err) = restore_paged_pool_parts(
                ctx.decoder,
                ctx.memory_plan,
                ctx.pool_guard,
                ctx.disk,
                ctx.paged_restore_pending,
            )
        {
            tracing::warn!(
                "Qwen4Exp ssd_kv: best-effort LayerKVPool restore after invalid plan also failed: {restore_err}"
            );
        }
        return Err((err, had_live_paged && !tore_down_broken_ssd_kv));
    }
    let flush_res = (|| -> Result<()> {
        if ctx.decoder.has_pending_tree_commit() {
            let owners = ctx.decoder.pending_tree_commit_owners().to_vec();
            if let Err(err) = ctx
                .decoder
                .eval_and_quarantine_pending_tree_commit(seq, "qwen4::ssd_kv::activate")
                && (owners.is_empty() || owners.contains(&seq))
            {
                return Err(err);
            }
        }
        ctx.decoder.settle_metal_pending_gdn()?;
        ctx.decoder.settle_cuda_pending_gdn()
    })();
    if let Err(err) = flush_res {
        if tore_down_broken_ssd_kv
            && let Err(restore_err) = restore_paged_pool_parts(
                ctx.decoder,
                ctx.memory_plan,
                ctx.pool_guard,
                ctx.disk,
                ctx.paged_restore_pending,
            )
        {
            tracing::warn!(
                "Qwen4Exp ssd_kv: best-effort LayerKVPool restore after broken-pool recovery flush failure also failed: {restore_err}"
            );
        }
        return Err((err, false));
    }

    let migrated =
        !tore_down_broken_ssd_kv && preserve_live_prefix && !ctx.decoder.history.is_empty();
    // Preflight swap file + worker threads BEFORE acquiring `pool_growth_lock()`
    // or touching `LayerKVPool`, live requests, `prefix_states`, or parked peers.
    let preflight_res: std::result::Result<super::ssd_kv::SsdKvPreflight, (Error, bool)> =
        if migrated {
            (|| -> std::result::Result<super::ssd_kv::SsdKvPreflight, (Error, bool)> {
                let page_ids: Vec<u32> = {
                    let adapter = ctx.decoder.paged.as_mut().ok_or_else(|| {
                        (
                            Error::from_reason("Qwen4 SSD KV migration missing paged adapter"),
                            false,
                        )
                    })?;
                    crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                        "qwen4::ssd_kv::migrate_pre_flush",
                    )
                    .map_err(|err| (err, false))?;
                    if let Err(err) = adapter.eval_pending_pool_writes() {
                        adapter.discard_pending_pool_writes();
                        return Err((Error::from_reason(err), false));
                    }
                    crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                        "qwen4::ssd_kv::migrate",
                    )
                    .map_err(|err| (err, false))?;
                    adapter
                        .block_table_for(seq)
                        .ok_or_else(|| {
                            (
                                Error::from_reason(
                                    "Qwen4 SSD KV migration missing live block table",
                                ),
                                had_live_paged,
                            )
                        })?
                        .block_ids()
                };
                let source_pool = ctx
                    .decoder
                    .paged
                    .as_ref()
                    .ok_or_else(|| {
                        (
                            Error::from_reason("Qwen4 SSD KV migration missing paged adapter"),
                            false,
                        )
                    })?
                    .layer_kv_pool();
                // SAFETY: `eval_pending_pool_writes` and `synchronize_gpu_streams_checked`
                // just completed all prior GPU writes to `source_pool`'s pages on every GPU
                // stream, and `&mut Decoder` guarantees no concurrent GPU or host thread
                // mutates `page_ids` while staging reads them.
                let staging = unsafe {
                    super::ssd_kv::SsdKvStaging::extract_from_paged_cancellable_with_format(
                        source_pool,
                        &page_ids,
                        ctx.decoder.history.len(),
                        plan.virtual_window_tokens,
                        plan.format,
                        || ctx.decoder.check_cancelled(),
                    )
                }
                .map_err(|err| (err, had_live_paged))?;
                super::ssd_kv::SsdKvPreflight::from_staging(staging)
                    .map_err(|err| (err, had_live_paged))
            })()
        } else {
            super::ssd_kv::SsdKvPreflight::prepare_empty_with_format(
                plan.num_layers,
                plan.virtual_window_tokens,
                plan.format,
            )
            .map_err(|err| (err, had_live_paged && !tore_down_broken_ssd_kv))
        };
    let preflight = match preflight_res {
        Ok(p) => p,
        Err((err, pre_commit_paged_intact)) => {
            if tore_down_broken_ssd_kv
                && let Err(restore_err) = restore_paged_pool_parts(
                    ctx.decoder,
                    ctx.memory_plan,
                    ctx.pool_guard,
                    ctx.disk,
                    ctx.paged_restore_pending,
                )
            {
                tracing::warn!(
                    "Qwen4Exp ssd_kv: best-effort LayerKVPool restore after broken-pool recovery preflight failure also failed: {restore_err}"
                );
            }
            return Err((err, pre_commit_paged_intact));
        }
    };

    let expected_ssd_bytes = plan.index_bytes.saturating_add(
        (plan.num_layers as u64)
            .saturating_mul(u64::from(plan.hot_slots_per_layer))
            .saturating_mul(plan.format.record_bytes() as u64),
    );

    // Serialize pre-drop cancellation/headroom checks -> drop-LayerKVPool ->
    // defensive post-drop headroom check -> pure-GPU `allocate_from_preflight`
    // (ZERO disk reads!) with `pool_growth_lock()` so no sibling model can
    // steal unified-memory headroom in between. `preflight` is declared
    // OUTSIDE the lock scope so early returns drop `_growth_guard` before
    // joining preflight workers, and `_growth_guard` drops BEFORE
    // `hydrate_from_staging` streams staged index pages + frontier off disk.
    let mut preflight = Some(preflight);
    let (mut ssd_kv, hydration, allocated) = {
        let _growth_guard = crate::cache_limit::pool_growth_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // Final cancellation check under `pool_growth_lock()` BEFORE releasing
        // any live request, resetting `prefix_states`, evicting parked peers,
        // or dropping `LayerKVPool`.
        if let Err(err) = ctx.decoder.check_cancelled() {
            if tore_down_broken_ssd_kv
                && let Err(restore_err) = restore_paged_pool_locked_parts(
                    ctx.decoder,
                    ctx.memory_plan,
                    ctx.pool_guard,
                    ctx.disk,
                    ctx.paged_restore_pending,
                )
            {
                tracing::warn!(
                    "Qwen4Exp ssd_kv: best-effort LayerKVPool restore after broken-pool recovery cancellation also failed: {restore_err}"
                );
            }
            return Err((err, had_live_paged && !tore_down_broken_ssd_kv));
        }

        // Pre-drop live headroom check BEFORE releasing any live request,
        // resetting `prefix_states`, evicting parked peers, or dropping
        // `LayerKVPool`.
        if let Some(err) =
            check_ssd_kv_headroom_parts(ctx.memory_plan, ctx.pool_guard, expected_ssd_bytes)
        {
            if tore_down_broken_ssd_kv
                && let Err(restore_err) = restore_paged_pool_locked_parts(
                    ctx.decoder,
                    ctx.memory_plan,
                    ctx.pool_guard,
                    ctx.disk,
                    ctx.paged_restore_pending,
                )
            {
                tracing::warn!(
                    "Qwen4Exp ssd_kv: best-effort LayerKVPool restore after broken-pool recovery headroom failure also failed: {restore_err}"
                );
            }
            return Err((err, had_live_paged && !tore_down_broken_ssd_kv));
        }

        let mut released_live_seqs = Vec::new();
        let _ = ctx.mtp.sync_open_wave_checked(
            ctx.decoder.paged.as_mut(),
            "qwen4::mtp::ssd_kv_activate_eval",
            "qwen4::mtp::ssd_kv_activate_sync",
        );
        if let Some(adapter) = &mut ctx.decoder.paged {
            drain_paged_writes_before_release(adapter);
            let live_seqs = adapter.live_seq_ids();
            if let Some(disk) = ctx.disk.as_mut() {
                for s in &live_seqs {
                    disk.close(*s);
                }
                for &s in ctx.prefix_states.turns.keys() {
                    disk.close(s);
                }
            }
            ctx.prefix_states.reset(ctx.disk.is_some());
            ctx.telemetry.sync(ctx.prefix_states);
            for &s in &live_seqs {
                let _ = adapter.release_request_for(s);
            }
            released_live_seqs = live_seqs;
            let _ = adapter.release_request_and_purge_prefix_cache();
            ctx.decoder
                .weights
                .live
                .sync_prefix_cache_evictions(adapter.prefix_cache_evictions());
        }
        *ctx.paged_restore_pending = true;
        ctx.decoder.paged = None;
        ctx.decoder.clear_gather_block_cache();

        let mut peers: Vec<SeqId> = ctx.rows.keys().copied().filter(|&id| id != seq).collect();
        for s in released_live_seqs {
            if s != seq && !peers.contains(&s) {
                peers.push(s);
            }
        }
        ctx.rows.retain(|&id, _| id == seq);
        ctx.row_last_used.retain(|&id, _| id == seq);
        ctx.media_specs.clear();
        ctx.prefill_runs.clear();
        ctx.decoder.clear_scheduled_chunk_ple();
        ctx.mtp.release(seq);
        for peer in peers {
            invalidate_parked_saved_history_slot(ctx.saved_history, peer);
            ctx.mtp.release(peer);
            if ctx.in_chat_barrier {
                ctx.evicted_barrier_seqs.push(peer);
            }
            evicted_peers.push(peer);
        }

        if let Some(guard) = ctx.pool_guard.as_ref() {
            crate::cache_limit::coordinator().update_pool(guard.id(), 0);
        }
        synchronize_gpu_streams();
        crate::array::memory::clear_cache();

        // Defensive post-drop live headroom check (also excluding our own guard).
        let alloc_res = if let Some(err) =
            check_ssd_kv_headroom_parts(ctx.memory_plan, ctx.pool_guard, expected_ssd_bytes)
        {
            Err(err)
        } else if let Some(pf) = preflight.take() {
            super::ssd_kv::SsdKvPool::allocate_from_preflight(
                pf,
                plan.hot_slots_per_layer,
                if migrated {
                    ctx.decoder.history.clone()
                } else {
                    Vec::new()
                },
            )
        } else {
            Err(Error::from_reason("Qwen4 SSD KV preflight missing"))
        };
        let (mut ssd_kv, hydration) = match alloc_res {
            Ok(pair) => pair,
            Err(err) => {
                ctx.decoder.reset();
                *ctx.saved_history = super::SavedHistory::DecoderPrefix(0);
                if let Err(restore_err) = restore_paged_pool_locked_parts(
                    ctx.decoder,
                    ctx.memory_plan,
                    ctx.pool_guard,
                    ctx.disk,
                    ctx.paged_restore_pending,
                ) {
                    tracing::warn!(
                        "Qwen4Exp ssd_kv: best-effort LayerKVPool restore after SsdKvPool creation failure also failed: {restore_err}"
                    );
                }
                return Err((err, false));
            }
        };
        let allocated = ssd_kv.allocated_bytes();
        if let Some(guard) = ctx.pool_guard.as_ref() {
            ssd_kv.attach_memory_coordinator(guard, ctx.memory_plan.ceiling_bytes());
        }
        (ssd_kv, hydration, allocated)
    };

    // Hydrate staged index pages + any incomplete partial frontier block
    // OUTSIDE `pool_growth_lock()` so disk reads never block concurrent
    // sibling models' pool load/grow/restore operations.
    if let Some(hydration) = hydration
        && let Err(err) = ssd_kv.hydrate_from_staging(hydration)
    {
        ssd_kv.shutdown_io();
        {
            let _growth_guard = crate::cache_limit::pool_growth_lock()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            drop(ssd_kv);
            if let Some(guard) = ctx.pool_guard.as_ref() {
                crate::cache_limit::coordinator().update_pool(guard.id(), 0);
            }
            synchronize_gpu_streams();
            crate::array::memory::clear_cache();
            ctx.decoder.reset();
            *ctx.saved_history = super::SavedHistory::DecoderPrefix(0);
            if let Err(restore_err) = restore_paged_pool_locked_parts(
                ctx.decoder,
                ctx.memory_plan,
                ctx.pool_guard,
                ctx.disk,
                ctx.paged_restore_pending,
            ) {
                tracing::warn!(
                    "Qwen4Exp ssd_kv: best-effort LayerKVPool restore after SsdKvPool hydration failure also failed: {restore_err}"
                );
            }
        }
        return Err((err, false));
    }

    ctx.decoder.ssd_kv = Some(ssd_kv);
    ctx.decoder.active_ssd_seq = None;
    *ctx.ssd_kv_owner = Some((seq, salt));
    *ctx.paged_restore_pending = false;
    tracing::info!(
        "Qwen4Exp ssd_kv: activated (format={:?}, migrated={}, hot_slots={}/layer, allocated={:.1} MiB)",
        plan.format,
        migrated,
        plan.hot_slots_per_layer,
        allocated as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}

/// Disjoint borrow of `Inner`'s barrier eviction + SSD KV migration fields held
/// by [`DraftStepper`] during exclusive-barrier DFlash2 speculative verification
/// so verify / lookahead reservation can reclaim LRU idle parked peers when
/// crossing a KV block boundary — or migrate live KV to `SsdKvPool` when
/// crossing `LayerKVPool`'s physical ceiling — without conflicting with
/// `Inner::draft`'s active lane borrow.
pub(super) struct BarrierKvReclaimer<'a> {
    pub(super) keep_seq: SeqId,
    pub(super) effective_context: usize,
    pub(super) physical_limit: usize,
    pub(super) ssd_kv_plan: Option<super::load_plan::SsdKvPlan>,
    pub(super) turn_salt: u64,
    pub(super) open_turns: &'a std::collections::HashSet<SeqId>,
    pub(super) rows: &'a mut std::collections::HashMap<SeqId, super::decoder::DecoderState>,
    pub(super) row_last_used: &'a mut std::collections::HashMap<SeqId, u64>,
    pub(super) mtp: &'a mut super::mtp::State,
    pub(super) prefix_states: &'a mut prefix_state::States,
    pub(super) disk: &'a mut Option<super::prefix_disk::Disk>,
    pub(super) telemetry: &'a Arc<super::prefix_disk::Telemetry>,
    pub(super) evicted_barrier_seqs: &'a mut Vec<SeqId>,
    pub(super) ssd_kv_owner: &'a mut Option<(SeqId, u64)>,
    pub(super) paged_restore_pending: &'a mut bool,
    pub(super) memory_plan: &'a crate::engine::memory_plan::MemoryPlan,
    pub(super) pool_guard: &'a Option<crate::cache_limit::PoolCacheLimitGuard>,
    pub(super) saved_history: &'a mut super::SavedHistory,
    pub(super) media_specs: &'a mut std::collections::HashMap<SeqId, super::media::MediaPrefixSpec>,
    pub(super) prefill_runs:
        &'a mut std::collections::HashMap<SeqId, super::decoder::ResumablePrefill>,
}

impl BarrierKvReclaimer<'_> {
    fn migrate_to_ssd_kv(
        &mut self,
        decoder: &mut super::decoder::Decoder,
        plan: super::load_plan::SsdKvPlan,
    ) -> Result<()> {
        decoder.check_cancelled()?;
        decoder.eval_and_quarantine_pending_tree_commit(
            self.keep_seq,
            "qwen4::decoder::barrier_migrate",
        )?;
        let salt = decoder
            .paged
            .as_ref()
            .and_then(|adapter| adapter.request_cache_salt_for(self.keep_seq))
            .unwrap_or(self.turn_salt);
        let had_live_paged = decoder.paged.is_some();
        let mut evicted_peers = Vec::new();
        let mut ctx = SsdKvMigrationCtx {
            decoder,
            memory_plan: self.memory_plan,
            pool_guard: self.pool_guard,
            ssd_kv_owner: self.ssd_kv_owner,
            paged_restore_pending: self.paged_restore_pending,
            rows: self.rows,
            row_last_used: self.row_last_used,
            mtp: self.mtp,
            prefix_states: self.prefix_states,
            disk: self.disk,
            telemetry: self.telemetry,
            evicted_barrier_seqs: self.evicted_barrier_seqs,
            saved_history: self.saved_history,
            media_specs: self.media_specs,
            prefill_runs: self.prefill_runs,
            in_chat_barrier: true,
        };
        migrate_paged_to_ssd_kv(
            &mut ctx,
            SsdKvMigrationRequest {
                plan,
                seq: self.keep_seq,
                salt,
                preserve_live_prefix: true,
                had_live_paged,
                tore_down_broken_ssd_kv: false,
            },
            &mut evicted_peers,
        )
        .map_err(|(err, _)| err)
    }

    pub(super) fn ensure_kv_headroom(
        &mut self,
        decoder: &mut super::decoder::Decoder,
        target_tokens: usize,
    ) -> Result<()> {
        if decoder.ssd_kv.is_some()
            || decoder.paged.is_none()
            || target_tokens > self.effective_context
        {
            return Ok(());
        }
        if let Some(plan) = self.ssd_kv_plan
            && target_tokens > self.physical_limit
            && self.open_turns.iter().all(|&id| id == self.keep_seq)
        {
            return self.migrate_to_ssd_kv(decoder, plan);
        }
        let mut prev_shortfall = None;
        let mut unfulfillable = false;
        loop {
            let required = {
                let adapter = decoder.paged.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 barrier KV check has no paged cache")
                })?;
                let have = adapter
                    .block_table_for(self.keep_seq)
                    .map_or(0, |table| table.num_blocks() as u32);
                let total = u32::try_from(target_tokens)
                    .unwrap_or(u32::MAX)
                    .div_ceil(adapter.block_size().max(1));
                let needed = total.saturating_sub(have);
                if needed == 0 {
                    break;
                }
                needed.saturating_add(adapter.held_blocks())
            };
            if let Some(adapter) = decoder.paged.as_ref() {
                let c = &decoder.config;
                let held = (self.rows.len() + 1) as u64 * super::memory::row_state_bytes(c)
                    + self.mtp.held_bytes(c)
                    + self.prefix_states.live_draft_windows_bytes();
                reclaim_prefix_states_for_pool_growth_parts(
                    c,
                    decoder.prefill_chunk_size,
                    decoder.context_window,
                    self.memory_plan,
                    adapter,
                    held,
                    required,
                    self.prefix_states,
                    self.disk.as_ref(),
                    self.telemetry,
                );
            }
            let step = {
                let adapter = decoder.paged.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen4 barrier KV check has no paged cache")
                })?;
                let victims = collect_idle_kv_victims_lru(
                    adapter,
                    self.rows,
                    self.row_last_used,
                    self.open_turns,
                    Some(self.keep_seq),
                    self.keep_seq,
                );
                plan_barrier_kv_step(adapter, &victims, required, &mut prev_shortfall)
            };
            match step {
                BarrierHeadroom::Ready => break,
                BarrierHeadroom::Unfulfillable => {
                    unfulfillable = true;
                    break;
                }
                BarrierHeadroom::Evict(victim) => {
                    let had_table = decoder
                        .paged
                        .as_ref()
                        .is_some_and(|adapter| adapter.block_table_for(victim).is_some());
                    if had_table {
                        let _ = self.mtp.sync_open_wave_checked(
                            decoder.paged.as_mut(),
                            "qwen4::mtp::barrier_evict_eval",
                            "qwen4::mtp::barrier_evict_sync",
                        );
                        decoder.eval_and_quarantine_pending_tree_commit(
                            self.keep_seq,
                            "qwen4::decoder::barrier_evict",
                        )?;
                    }
                    let victim_tree_ok = decoder.check_tree_commit_failed(victim).is_ok();
                    if let Some(adapter) = decoder.paged.as_mut()
                        && had_table
                    {
                        if victim_tree_ok
                            && !adapter.is_gpu_sync_faulted()
                            && let Some(disk) = self.disk.as_mut()
                        {
                            disk.close(victim);
                            if disk.owes_seq(victim) {
                                let _ = disk.drain_seq_now(victim, adapter);
                            }
                        }
                        drain_paged_writes_before_release(adapter);
                        if let Err(err) = adapter.release_request_for(victim) {
                            tracing::warn!(
                                "qwen4_exp: could not release idle owner {victim} during barrier verify eviction: {err}"
                            );
                            if adapter.block_table_for(self.keep_seq).is_some()
                                && adapter.active_seq_id() != Some(self.keep_seq)
                            {
                                let _ = adapter.activate_request(self.keep_seq);
                            }
                            break;
                        }
                    }
                    let had_row = self.rows.remove(&victim).is_some();
                    invalidate_parked_saved_history_slot(self.saved_history, victim);
                    self.row_last_used.remove(&victim);
                    self.prefix_states.clear_row_idle(victim);
                    self.media_specs.remove(&victim);
                    self.prefill_runs.remove(&victim);
                    decoder.clear_scheduled_chunk_ple_for(victim);
                    self.prefix_states.end_turn(victim);
                    if let Some(disk) = self.disk.as_mut() {
                        disk.close(victim);
                    }
                    self.mtp.release(victim);
                    decoder.clear_gather_block_cache();
                    self.evicted_barrier_seqs.push(victim);
                    if !had_table && !had_row {
                        break;
                    }
                    if let Some(adapter) = decoder.paged.as_mut()
                        && adapter.block_table_for(self.keep_seq).is_some()
                    {
                        adapter
                            .activate_request(self.keep_seq)
                            .map_err(Error::from_reason)?;
                    }
                }
            }
        }
        if unfulfillable
            && let Some(plan) = self.ssd_kv_plan
            && decoder.paged.is_some()
            && self.open_turns.iter().all(|&id| id == self.keep_seq)
        {
            return self.migrate_to_ssd_kv(decoder, plan);
        }
        if let Some(adapter) = decoder.paged.as_mut()
            && adapter.block_table_for(self.keep_seq).is_some()
            && adapter.active_seq_id() != Some(self.keep_seq)
        {
            adapter
                .activate_request(self.keep_seq)
                .map_err(Error::from_reason)?;
        }
        Ok(())
    }
}

struct CachedBlockTable {
    revision: u64,
    num_blocks: usize,
    /// Host copy of physical block IDs (`len == num_blocks`), shared by both
    /// solo (`blocks_1d`/`blocks_2d`) and multi-lane batch packing so a
    /// partial dirty-lane refresh only rebuilds dirty lanes.
    blocks_host: Vec<i32>,
    /// Lazily built `[num_blocks]` Int32 page table for `gather_window`.
    blocks_1d: Option<MxArray>,
    /// Lazily built `[1, num_blocks]` Int32 zero-copy view for single-lane
    /// `paged_qsa_attention_batch`.
    blocks_2d: Option<MxArray>,
}

struct CachedBatchBlockTable {
    /// `(metadata_identity, physical_revision, num_blocks)` per lane in wave order.
    lane_keys: Vec<(u64, u64, usize)>,
    max_pages: usize,
    /// `[L, max_pages]` Int32 `-1`-padded wave block table.
    blocks_2d: MxArray,
}

/// Per-sequence + 1-slot wave cache of Int32 page-table `MxArray`s
/// (`[num_blocks]`, `[1, num_blocks]`, and multi-lane `-1`-padded
/// `[L, max_pages]`) used by `gather_window`, `qsa_paged_attention_single`,
/// `verify_lanes`, `lanes_step`, and `verify_qsa_rows`, keyed on
/// `(metadata_identity, physical_revision, num_blocks)` so 12 QSA layers (and
/// every token/wave within a page) avoid rebuilding and copying the same page
/// table on every call.
#[derive(Default)]
pub struct GatherBlockTableCache {
    entries: std::collections::HashMap<u64, CachedBlockTable>,
    batch: Option<CachedBatchBlockTable>,
    #[cfg(any(test, feature = "test-hooks"))]
    builds: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    batch_builds: u64,
}

impl GatherBlockTableCache {
    pub fn clear(&mut self) {
        self.entries.clear();
        self.batch = None;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn builds(&self) -> u64 {
        self.builds
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn batch_builds(&self) -> u64 {
        self.batch_builds
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    fn ensure_entry_host(
        &mut self,
        table: &mlx_paged_attn::SequenceBlockTable,
        block_size: usize,
        min_tokens: usize,
        preserve_ids: &[u64],
    ) -> Result<u64> {
        let identity = table.metadata_identity();
        let revision = table.physical_revision();
        let num_blocks = table.num_blocks();
        if num_blocks.saturating_mul(block_size) < min_tokens {
            return Err(Error::from_reason(
                "Qwen4 page table does not cover its retained prefix",
            ));
        }
        let hit = self
            .entries
            .get(&identity)
            .is_some_and(|e| e.revision == revision && e.num_blocks == num_blocks);
        if !hit {
            let blocks =
                crate::transformer::paged_kv_cache_adapter::build_decode_block_ids(table, 0);
            if blocks.len().saturating_mul(block_size) < min_tokens {
                return Err(Error::from_reason(
                    "Qwen4 page table does not cover its retained prefix",
                ));
            }
            if self.entries.len() >= 16 && !self.entries.contains_key(&identity) {
                if preserve_ids.is_empty() {
                    self.entries.clear();
                } else {
                    self.entries.retain(|k, _| preserve_ids.contains(k));
                }
            }
            self.entries.insert(
                identity,
                CachedBlockTable {
                    revision,
                    num_blocks,
                    blocks_host: blocks,
                    blocks_1d: None,
                    blocks_2d: None,
                },
            );
            #[cfg(any(test, feature = "test-hooks"))]
            {
                self.builds += 1;
            }
        }
        Ok(identity)
    }

    fn get_or_build(
        &mut self,
        table: &mlx_paged_attn::SequenceBlockTable,
        block_size: usize,
        base: usize,
    ) -> Result<MxArray> {
        let identity = self.ensure_entry_host(table, block_size, base, &[])?;
        let entry = self
            .entries
            .get_mut(&identity)
            .ok_or_else(|| Error::from_reason("Qwen4 page table cache lost inserted entry"))?;
        if let Some(b1d) = entry.blocks_1d.as_ref() {
            return Ok(b1d.clone());
        }
        let b1d = MxArray::from_int32(&entry.blocks_host, &[entry.blocks_host.len() as i64])?;
        entry.blocks_1d = Some(b1d.clone());
        Ok(b1d)
    }

    /// Return cached `[1, num_blocks]` Int32 block table for single-lane
    /// `paged_qsa_attention_batch`, sharing the underlying buffer with `gather_window`.
    pub(super) fn get_or_build_row(
        &mut self,
        table: &mlx_paged_attn::SequenceBlockTable,
        block_size: usize,
        min_tokens: usize,
    ) -> Result<MxArray> {
        let identity = self.ensure_entry_host(table, block_size, min_tokens, &[])?;
        let entry = self
            .entries
            .get_mut(&identity)
            .ok_or_else(|| Error::from_reason("Qwen4 page table cache lost inserted entry"))?;
        if let Some(b2d) = entry.blocks_2d.as_ref() {
            return Ok(b2d.clone());
        }
        let b1d = match entry.blocks_1d.as_ref() {
            Some(b1d) => b1d.clone(),
            None => {
                let built =
                    MxArray::from_int32(&entry.blocks_host, &[entry.blocks_host.len() as i64])?;
                entry.blocks_1d = Some(built.clone());
                built
            }
        };
        let b2d = b1d.reshape(&[1, entry.blocks_host.len() as i64])?;
        entry.blocks_2d = Some(b2d.clone());
        Ok(b2d)
    }

    /// Return cached `-1`-padded `[L, max_pages]` Int32 block table for
    /// multi-lane `WaveQsaLayout`: O(L) zero-alloc on full hit, refreshes only
    /// dirty lanes' host slices on partial hit, and packs `[L, max_pages]` once.
    pub fn get_or_build_batch(
        &mut self,
        tables: &[(&mlx_paged_attn::SequenceBlockTable, usize)],
        block_size: usize,
    ) -> Result<MxArray> {
        let num_lanes = tables.len();
        if num_lanes == 0 {
            return Err(Error::from_reason(
                "Qwen4 batched QSA requires at least one lane block table",
            ));
        }
        let mut max_pages = 1usize;
        for &(table, min_tokens) in tables {
            let num_blocks = table.num_blocks();
            if num_blocks.saturating_mul(block_size) < min_tokens {
                return Err(Error::from_reason(
                    "Qwen4 batched QSA block table does not cover wave rows",
                ));
            }
            max_pages = max_pages.max(num_blocks);
        }
        if let Some(cached) = self.batch.as_ref()
            && cached.max_pages == max_pages
            && cached.lane_keys.len() == num_lanes
            && cached
                .lane_keys
                .iter()
                .zip(tables.iter())
                .all(|(&(id, rev, nb), &(table, _))| {
                    id == table.metadata_identity()
                        && rev == table.physical_revision()
                        && nb == table.num_blocks()
                })
        {
            return Ok(cached.blocks_2d.clone());
        }

        let mut lane_ids = Vec::with_capacity(num_lanes);
        let mut lane_keys = Vec::with_capacity(num_lanes);
        for &(table, _) in tables {
            let id = table.metadata_identity();
            lane_ids.push(id);
            lane_keys.push((id, table.physical_revision(), table.num_blocks()));
        }
        let mut packed_max_pages = 1usize;
        for &(table, min_tokens) in tables {
            let id = self.ensure_entry_host(table, block_size, min_tokens, &lane_ids)?;
            let host_len = self
                .entries
                .get(&id)
                .map_or(0, |entry| entry.blocks_host.len());
            packed_max_pages = packed_max_pages.max(host_len);
        }
        let mut bt_flat = vec![-1i32; num_lanes * packed_max_pages];
        for (l, &id) in lane_ids.iter().enumerate() {
            let bids = &self
                .entries
                .get(&id)
                .ok_or_else(|| Error::from_reason("Qwen4 page table cache lost wave entry"))?
                .blocks_host;
            bt_flat[l * packed_max_pages..l * packed_max_pages + bids.len()].copy_from_slice(bids);
        }
        let blocks_2d =
            MxArray::from_int32(&bt_flat, &[num_lanes as i64, packed_max_pages as i64])?;
        self.batch = Some(CachedBatchBlockTable {
            lane_keys,
            max_pages: packed_max_pages,
            blocks_2d: blocks_2d.clone(),
        });
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.batch_builds += 1;
        }
        Ok(blocks_2d)
    }
}

/// Sparse logical indices stay on GPU. One gather combines prior pages and
/// the uncommitted current chunk without a CPU readback or split/concatenation.
/// Int8 pool rows come back as BF16 values (`dequantize_kv_rows` bits).
#[cfg(any(test, feature = "test-hooks"))]
pub fn gather_window(
    adapter: &PagedKVCacheAdapter,
    layer: u32,
    tokens: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    base: usize,
) -> Result<(MxArray, MxArray)> {
    gather_window_with_cache(adapter, layer, tokens, keys, values, base, None)
}

pub(super) fn gather_window_cached(
    adapter: &PagedKVCacheAdapter,
    layer: u32,
    tokens: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    base: usize,
    cache: &mut GatherBlockTableCache,
) -> Result<(MxArray, MxArray)> {
    gather_window_with_cache(adapter, layer, tokens, keys, values, base, Some(cache))
}

fn gather_window_with_cache(
    adapter: &PagedKVCacheAdapter,
    layer: u32,
    tokens: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    base: usize,
    cache: Option<&mut GatherBlockTableCache>,
) -> Result<(MxArray, MxArray)> {
    let table = adapter
        .block_table()
        .ok_or_else(|| Error::from_reason("Qwen4 missing page table"))?;
    let block_size = adapter.block_size() as usize;
    let blocks = match cache {
        Some(cache) => cache.get_or_build(table, block_size, base)?,
        None => {
            let blocks =
                crate::transformer::paged_kv_cache_adapter::build_decode_block_ids(table, 0);
            if blocks.len() * block_size < base {
                return Err(Error::from_reason(
                    "Qwen4 page table does not cover its retained prefix",
                ));
            }
            MxArray::from_int32(&blocks, &[blocks.len() as i64])?
        }
    };
    let kp = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
    let vp = adapter
        .value_pool_array(layer)
        .map_err(Error::from_reason)?;
    let (ks, vs) = adapter
        .scale_pool_arrays(layer)
        .map_err(Error::from_reason)?;
    crate::kernels::qwen4::gather_window(
        &kp, &vp, &ks, &vs, &blocks, tokens, keys, values, base, block_size,
    )
}

/// Zero-sync device-side snapshot of `seq`'s live 4-bit [`DraftContextWindow`]
/// at `row` for a published prefix state. Detaches the live window's buffer
/// (replacing it with a lazy `deep_copy`) and submits the frozen snapshot via
/// `async_eval_arrays_with_context` with zero GPU-to-host wait; falls back to
/// checked-sync range-packing only when `win.slots() != slots` or
/// `begin != win.begin()`.
///
/// Returns `(stored_window, submitted_async_gpu)`.
fn detach_stored_draft_window_at(
    states: &mut prefix_state::States,
    seq: SeqId,
    row: usize,
    width: u32,
    slots: u32,
    fusion_fingerprint: [u8; 32],
) -> Option<(prefix_state::StoredDraftWindow, bool)> {
    let row_u32 = u32::try_from(row).ok()?;
    let win = states.draft_windows.get_mut(&seq)?;
    if win.width() != width || win.end() != row_u32 || win.end() <= win.begin() {
        return None;
    }
    let begin = win.begin().max(row_u32.saturating_sub(slots));
    if win.slots() == slots && begin == win.begin() {
        match win.detach_snapshot() {
            Ok(frozen) => {
                let producer_stream =
                    crate::stream::Stream::default(crate::accelerator::default_stream_device());
                let mut bufs = Vec::with_capacity(1);
                frozen.collect_arrays(&mut bufs);
                if !bufs.is_empty()
                    && let Err(err) = MxArray::async_eval_arrays_with_context(
                        &bufs,
                        "qwen4::detach_stored_draft_window",
                    )
                {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp::prefix",
                        seq,
                        row,
                        error = %err,
                        "failed to submit detached DraftContextWindow snapshot; discarding live window and unverified device snapshots on producer stream"
                    );
                    states.draft_windows.remove(&seq);
                    states.discard_unverified_device_draft_windows_for_stream(producer_stream);
                    return None;
                }
                Some((
                    prefix_state::StoredDraftWindow::Device {
                        window: Arc::new(frozen),
                        captured_at: std::time::Instant::now(),
                        fusion_fingerprint,
                        producer_stream,
                        gpu_verified: false,
                        expedited: false,
                    },
                    true,
                ))
            }
            Err(err) => {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    row,
                    error = %err,
                    "failed to detach DraftContextWindow snapshot for prefix checkpoint; continuing without draft window"
                );
                None
            }
        }
    } else {
        if let Err(err) = crate::array::memory::synchronize_checked(
            "qwen4::detach_stored_draft_window_range::sync",
        ) {
            tracing::warn!(
                target: "mlx_core::qwen4_exp::prefix",
                seq,
                row,
                error = %err,
                "GPU sync failed before packing DraftContextWindow range for prefix checkpoint; continuing without draft window"
            );
            states.discard_unverified_device_draft_windows_for_stream(
                crate::stream::Stream::default(crate::accelerator::default_stream_device()),
            );
            return None;
        }
        match prefix_state::PackedDraftWindow::from_window_range(
            win,
            begin,
            row_u32,
            slots,
            fusion_fingerprint,
        ) {
            Ok(Some(packed)) => Some((
                prefix_state::StoredDraftWindow::Host(Arc::new(packed)),
                false,
            )),
            Ok(None) => None,
            Err(err) => {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    row,
                    error = %err,
                    "failed to snapshot DraftContextWindow range for prefix checkpoint; continuing without draft window"
                );
                None
            }
        }
    }
}

impl Inner {
    /// Cached 32-byte content-bound fusion fingerprint for the currently
    /// attached DFlash2 draft model (`None` when no draft is attached or
    /// computation fails). Automatically invalidates and recomputes if
    /// `self.draft` was swapped or cleared via `set_draft`.
    pub(super) fn current_draft_fusion_fingerprint(&mut self) -> Option<[u8; 32]> {
        let model = self.draft.as_ref().map(|slot| Arc::clone(&slot.model));
        self.prefix_states
            .draft_fusion_fingerprint_for(model.as_ref())
    }

    /// Valid 4-bit [`DraftContextWindow`] geometry `(width, slots)` for the
    /// attached DFlash2 draft model, or `None` when no compatible draft is loaded.
    fn draft_window_geometry(&self) -> Option<(u32, u32)> {
        let slot = self.draft.as_ref()?;
        let width = slot.model.config.context_width();
        let slots = slot.model.config.sliding_window as u32;
        if width > 0
            && width.is_multiple_of(crate::models::qwen3_5::draft_context::DRAFT_CONTEXT_GROUP)
            && slots > 0
        {
            Some((width, slots))
        } else {
            None
        }
    }

    fn expected_draft_window_bytes(&self, is_media: bool) -> u64 {
        if is_media {
            return 0;
        }
        self.draft_window_geometry().map_or(0, |(width, slots)| {
            crate::models::qwen3_5::draft_context::DraftContextWindow::bytes(width, slots)
        })
    }

    /// Whether `seq` is an active publishable text drafting turn whose prefill
    /// taps should be captured into `prefix_states.draft_windows[seq]`.
    fn should_capture_draft_window(&self, seq: SeqId) -> bool {
        self.draft_window_geometry().is_some()
            && self
                .draft
                .as_ref()
                .is_some_and(|slot| slot.is_drafting(seq))
            && self
                .prefix_states
                .turns
                .get(&seq)
                .is_some_and(|turn| turn.publish && !turn.is_media)
    }

    /// Cutoff row below which prompt prefill can safely skip capturing DFlash2
    /// hidden taps: the earliest `target - (sliding_window - 1)` across
    /// `prompt_len` and every remaining publish point (`turn.points[cursor..]`)
    /// strictly past `from` so prefix checkpoints and breakpoints capture full
    /// DFlash2 context while unneeded intermediate chunks skip tapping.
    fn draft_tap_skip_before_row_for_range(
        &self,
        seq: SeqId,
        from: usize,
        fallback_prompt_len: Option<usize>,
    ) -> Option<usize> {
        let slot = self.draft.as_ref()?;
        let base_ring = slot.model.config.sliding_window.saturating_sub(1);
        let ring = if slot.draft_archive_enabled {
            slot.draft_archive_cap.max(base_ring)
        } else {
            base_ring
        };
        let turn = self.prefix_states.turns.get(&seq);
        let prompt_len = fallback_prompt_len.or_else(|| turn.map(|t| t.prompt_len))?;
        let mut cutoff = prompt_len.saturating_sub(ring);
        if self.draft_window_geometry().is_some()
            && let Some(turn) = turn
            && turn.publish
            && !turn.is_media
        {
            for point in turn.points.get(turn.cursor..).unwrap_or(&[]) {
                if point.row > from {
                    cutoff = cutoff.min(point.row.saturating_sub(base_ring));
                }
            }
        }
        Some(cutoff)
    }

    /// Fuse target hidden taps covering `[from, to)` and append them into
    /// `seq`'s live 4-bit [`DraftContextWindow`] (best-effort; never fails
    /// prefill). Returns `true` if lazy GPU work was queued onto the window.
    fn record_taps_range_to_draft_window(
        &mut self,
        seq: SeqId,
        passes: &[super::decoder::TappedRows],
        from: usize,
        to: usize,
    ) -> bool {
        if passes.is_empty() || to <= from {
            return false;
        }
        let Some((width, slots)) = self.draft_window_geometry() else {
            return false;
        };
        if self.current_draft_fusion_fingerprint().is_none() {
            return false;
        }
        let Some(draft_model) = self.draft.as_ref().map(|slot| Arc::clone(&slot.model)) else {
            return false;
        };
        let Some(last_pass) = passes.last() else {
            return false;
        };
        let Ok(last_rows) = last_pass.rows() else {
            return false;
        };
        // Walk backward to locate the contiguous suffix covered by `passes`
        // (tolerates skipped earlier chunks without failing `tapped_rows`).
        let mut covered_start = last_pass.first;
        let covered_end = last_pass.first.saturating_add(last_rows);
        for pass in passes.iter().rev().skip(1) {
            let Ok(rows) = pass.rows() else {
                break;
            };
            if pass.first.saturating_add(rows) == covered_start {
                covered_start = pass.first;
            } else {
                break;
            }
        }
        let mut lo = from.max(covered_start);
        let hi = to.min(covered_end);
        if hi <= lo {
            return false;
        }
        if hi - lo > slots as usize {
            lo = hi - slots as usize;
        }
        if let Some(win) = self.prefix_states.draft_windows.get(&seq) {
            let win_end = win.end() as usize;
            if win_end >= hi {
                return false;
            }
            if win_end > lo {
                lo = win_end;
            }
        }
        let tapped = match super::decoder::tapped_rows(passes, lo, hi) {
            Ok(tapped) => tapped,
            Err(err) => {
                tracing::debug!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    lo,
                    hi,
                    error = %err,
                    "skipping draft context window tap slice"
                );
                return false;
            }
        };
        let fused = match draft_model.fuse_context(&tapped) {
            Ok(fused) => fused,
            Err(err) => {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    lo,
                    hi,
                    error = %err,
                    "DFlash2 fuse_context failed while capturing DraftContextWindow; skipping"
                );
                return false;
            }
        };
        let Ok(lo_u32) = u32::try_from(lo) else {
            return false;
        };
        let win = match self.prefix_states.draft_windows.entry(seq) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                match crate::models::qwen3_5::draft_context::DraftContextWindow::new(width, slots) {
                    Ok(window) => entry.insert(window),
                    Err(err) => {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp::prefix",
                            seq,
                            error = %err,
                            "failed to allocate DraftContextWindow; skipping"
                        );
                        return false;
                    }
                }
            }
        };
        if win.end() != lo_u32 {
            win.restart(lo_u32);
        }
        if let Err(err) = win.store_rows(&fused, lo_u32) {
            tracing::warn!(
                target: "mlx_core::qwen4_exp::prefix",
                seq,
                lo = lo_u32,
                hi,
                error = %err,
                "DraftContextWindow::store_rows failed; resetting live draft window"
            );
            self.prefix_states.draft_windows.remove(&seq);
            return false;
        }
        true
    }

    fn flush_live_draft_window_async(&mut self, seq: SeqId) {
        let submit_err = self.prefix_states.draft_windows.get(&seq).and_then(|win| {
            let mut bufs = Vec::with_capacity(1);
            win.collect_arrays(&mut bufs);
            if bufs.is_empty() {
                None
            } else {
                MxArray::async_eval_arrays_with_context(&bufs, "qwen4::flush_live_draft_window")
                    .err()
            }
        });
        if let Some(err) = submit_err {
            tracing::warn!(
                target: "mlx_core::qwen4_exp::prefix",
                seq,
                error = %err,
                "live DraftContextWindow async_eval failed; discarding live window and unverified device snapshots"
            );
            self.prefix_states.draft_windows.remove(&seq);
            self.discard_unverified_device_draft_windows_after_gpu_failure(None);
        }
    }

    /// Best-effort restoration of a persisted 4-bit [`StoredDraftWindow`] on a
    /// warm prefix hit (`ram_state` or `ssd_state`):
    /// 1. Seeds `self.prefix_states.draft_windows[seq]` so subsequent checkpoints
    ///    on this turn extend the ring seamlessly across multi-turn prefixes
    ///    (zero host round-trip when restoring from a [`StoredDraftWindow::Device`]).
    /// 2. Stages the `Arc<PackedDraftWindow>` in `restored_draft_windows[seq]`
    ///    for DFlash2 lane initialization (`begin_draft_turn` / `draft_stepper`),
    ///    lazily packing a `Device` entry into `Host` in place.
    /// 3. Under `test-hooks` / unit tests, if a draft lane already exists for
    ///    `seq`, eagerly rehydrates its `DFlash2ContextCache`.
    fn restore_draft_window_for_hit(
        &mut self,
        seq: SeqId,
        hit_id: EntryId,
        cached: usize,
        lineage: &[u32],
    ) {
        self.prefix_states.clear_seq_draft_window(seq);
        let Some((width, slots)) = self.draft_window_geometry() else {
            return;
        };
        let Some(current_fp) = self.current_draft_fusion_fingerprint() else {
            return;
        };
        let Some(draft_model) = self.draft.as_ref().map(|slot| Arc::clone(&slot.model)) else {
            return;
        };
        let mut fingerprint_mismatch = false;
        let mut device_window_state: Option<(bool, Stream)> = None;
        match self.prefix_states.entry_stored_draft_window(hit_id) {
            Some(stored) => {
                if stored.fusion_fingerprint() != &current_fp {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp::prefix",
                        seq,
                        cached,
                        "discarding stored DFlash2 draft window due to fusion_fingerprint mismatch; preserving target prefix hit"
                    );
                    fingerprint_mismatch = true;
                } else if !stored.matches_draft(&draft_model.config)
                    || stored.width() != width
                    || stored.end() as usize != cached
                {
                    return;
                } else if let prefix_state::StoredDraftWindow::Device {
                    gpu_verified,
                    producer_stream,
                    ..
                } = stored
                {
                    device_window_state = Some((*gpu_verified, *producer_stream));
                }
            }
            None => return,
        }
        if fingerprint_mismatch {
            self.prefix_states.remove_entry_draft_window(hit_id);
            self.telemetry.sync(&self.prefix_states);
            return;
        }
        if let Some((gpu_verified, producer_stream)) = device_window_state {
            if self.decoder.has_pending_tree_commit()
                && let Err(err) = self.confirm_pending_tree_commit_for_peer(
                    None,
                    "qwen4::restore_draft_window::confirm_pending_tree_commit",
                )
            {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    cached,
                    error = %err,
                    "pending target tree commit failed before draft window GPU restore; skipping draft window restore"
                );
                if !gpu_verified {
                    self.prefix_states
                        .discard_unverified_device_draft_windows_for_stream(producer_stream);
                }
                self.telemetry.sync(&self.prefix_states);
                return;
            }
            if !gpu_verified
                && !self
                    .prefix_states
                    .verify_device_draft_windows_gpu(&[hit_id])
            {
                self.telemetry.sync(&self.prefix_states);
                return;
            }
        }
        let (live_win, restored_window) = match self.prefix_states.entry_stored_draft_window(hit_id)
        {
            Some(prefix_state::StoredDraftWindow::Device {
                window,
                fusion_fingerprint,
                ..
            }) => {
                // Keep hot RAM entries directly on GPU: snapshot into `seq`'s
                // mutable live window and share the immutable
                // `Arc<DraftContextWindow>` for DFlash2 lane restoration
                // without a GPU->CPU `to_uint8()` pack + CPU->GPU re-upload.
                let live_res = if window.slots() == slots {
                    window.snapshot()
                } else {
                    window.repack_into_slots(slots)
                };
                match live_res {
                    Ok(live_win) => (
                        live_win,
                        prefix_state::RestoredDraftWindow::Device {
                            window: Arc::clone(window),
                            fusion_fingerprint: *fusion_fingerprint,
                        },
                    ),
                    Err(err) => {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp::prefix",
                            seq,
                            cached,
                            error = %err,
                            "failed to snapshot device DraftContextWindow on warm prefix hit; falling back to cold draft context"
                        );
                        return;
                    }
                }
            }
            Some(prefix_state::StoredDraftWindow::Host(packed)) => {
                if !packed.matches_draft_with_fingerprint(&draft_model.config, &current_fp)
                    || packed.width() != width
                    || packed.end() as usize != cached
                {
                    if packed.fusion_fingerprint() != &current_fp {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp::prefix",
                            seq,
                            cached,
                            "discarding packed DFlash2 draft window due to fusion_fingerprint mismatch; preserving target prefix hit"
                        );
                        self.prefix_states.remove_entry_draft_window(hit_id);
                        self.telemetry.sync(&self.prefix_states);
                    }
                    return;
                }
                let live_win = match packed.to_window_with_slots(slots) {
                    Ok(win) => win,
                    Err(err) => {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp::prefix",
                            seq,
                            cached,
                            error = %err,
                            "failed to upload restored PackedDraftWindow into live DraftContextWindow; falling back to cold draft context"
                        );
                        return;
                    }
                };
                (
                    live_win,
                    prefix_state::RestoredDraftWindow::Host(Arc::clone(packed)),
                )
            }
            None => return,
        };
        self.prefix_states.draft_windows.insert(seq, live_win);
        self.prefix_states
            .set_restored_draft_window(seq, restored_window.clone());
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(ctx) = self.draft_lane_context_mut(seq) {
            let fresh = crate::models::qwen3_5::dflash2::DFlash2ContextCache::new_with_guard_slots(
                &draft_model.config,
                crate::models::qwen3_5::dflash2::DRAFT_RING_GUARD_SLOTS,
            );
            let ring = std::mem::replace(ctx, fresh);
            match restored_window.restore_dflash2_context(ring, &draft_model, lineage) {
                Ok(restored) => {
                    *ctx = restored;
                    let _ = self.prefix_states.take_restored_draft_window(seq);
                }
                Err(err) => {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp::prefix",
                        seq,
                        cached,
                        error = %err,
                        "failed to eagerly rehydrate DFlash2ContextCache from restored draft window"
                    );
                }
            }
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = lineage;
    }

    /// Splash `Engine::stop` ends a lane at its pass boundary; see
    /// `Decoder::decode_pass`.
    pub(super) fn in_decode_pass<R>(&mut self, pass: impl FnOnce(&mut Self) -> R) -> R {
        let prior = std::mem::replace(&mut self.decoder.decode_pass, true);
        let result = pass(self);
        self.decoder.decode_pass = prior;
        result
    }
    fn decode_step_rows_greedy(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        let mut seen = std::collections::HashSet::new();
        if rows.is_empty() || rows.iter().any(|(seq, _)| !seen.insert(*seq)) {
            return Err(Error::from_reason(
                "Qwen4 greedy decode requires a nonempty batch of distinct sequences",
            ));
        }
        if rows.len() > self.scheduler_capacity() {
            return Err(Error::from_reason(
                "Qwen4 scheduled greedy batch exceeds owner capacity",
            ));
        }
        if rows.len() > 1 {
            if rows.len() <= super::decoder::LANE_ROWS
                && (self.decoder.weights.plan.direct || self.decoder.ssd_kv.is_some())
            {
                return self.decode_lanes_greedy(rows);
            }
            let logits = self.decode_shared_layers(rows)?;
            return logits
                .squeeze(Some(&[1]))?
                .argmax(-1, Some(false))?
                .astype(crate::array::DType::Int32);
        }
        let (seq, token) = rows[0];
        self.confirm_pending_tree_commit_for_peer(Some(seq), "qwen4::decoder::decode_step_greedy")?;
        self.decoder.check_tree_commit_failed(seq)?;
        self.activate_paged_seq(seq)?;
        self.check_ssd_kv_slab_headroom(
            &[(seq, self.decoder.history.len().saturating_add(1))],
            "Qwen4::decode_step_rows_greedy",
        )?;
        let tok = self.decoder.step_greedy(token)?;
        if self.mtp.has_owner(seq) {
            let hidden = self.decoder.last_chunk_hidden.clone();
            self.observe_mtp(seq, &[token], &hidden)?;
        }
        if self.metal_int8_decode_prefix_enabled() {
            if self.seq_needs_rolling_decode_checkpoint(seq) {
                if let Err(err) = MxArray::eval_arrays_with_context(
                    &[&tok],
                    "qwen4::decoder::decode_step_greedy_ckpt",
                )
                .and_then(|()| {
                    crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                        "qwen4::decoder::decode_step_greedy_ckpt::sync",
                    )
                }) {
                    if let Some(adapter) = &mut self.decoder.paged {
                        drain_paged_writes_before_release(adapter);
                    } else {
                        synchronize_gpu_streams();
                    }
                    self.decoder.reset();
                    self.clear_saved_history();
                    self.decoder
                        .mark_tree_commit_failed(seq, err.reason.clone());
                    return Err(err);
                }
                if let Err(err) = self.maybe_capture_bf16_decode_checkpoint_checked(seq) {
                    crate::array::synchronize();
                    self.decoder
                        .mark_tree_commit_failed(seq, err.reason.clone());
                    return Err(err);
                }
            }
        } else {
            self.maybe_capture_bf16_decode_checkpoint(seq);
        }
        Ok(tok)
    }
    fn decode_lanes_greedy(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        if self.decoder.has_pending_tree_commit() {
            let _ = self.decoder.eval_and_quarantine_pending_tree_commit(
                rows[0].0,
                "qwen4::decoder::decode_lanes_greedy",
            );
        }
        for &(seq, _) in rows {
            self.decoder.check_tree_commit_failed(seq)?;
        }
        let started = std::time::Instant::now();
        let capture_taps = self.draft.is_some() && self.decoder.hidden_tap_layers().is_some();
        let mut lanes = Vec::with_capacity(rows.len());
        let mut result = (|| {
            for &(seq, token) in rows {
                self.activate_paged_seq(seq)?;
                lanes.push(super::decoder::Lane {
                    seq,
                    token,
                    state: self.take_active_state(seq),
                });
            }
            let growths: Vec<(SeqId, usize)> = lanes
                .iter()
                .map(|lane| (lane.seq, lane.state.history().len().saturating_add(1)))
                .collect();
            self.check_ssd_kv_slab_headroom(&growths, "Qwen4::decode_lanes_greedy")?;
            self.decoder
                .lanes_step_greedy_with_taps(&mut lanes, capture_taps)
        })();
        let mut hidden = Vec::with_capacity(lanes.len());
        for lane in lanes {
            hidden.push(lane.state.last_chunk_hidden().to_vec());
            self.rows.insert(lane.seq, lane.state);
        }
        if let Ok((ref tokens, ref mut lane_taps)) = result {
            let mut post_err = None;
            let metal_int8_ckpt = self.metal_int8_decode_prefix_enabled();
            if metal_int8_ckpt
                && rows
                    .iter()
                    .any(|&(seq, _)| self.seq_needs_rolling_decode_checkpoint(seq))
                && let Err(err) = MxArray::eval_arrays_with_context(
                    &[tokens],
                    "qwen4::decoder::decode_lanes_greedy_ckpt",
                )
                .and_then(|()| {
                    crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                        "qwen4::decoder::decode_lanes_greedy_ckpt::sync",
                    )
                })
            {
                post_err = Some(err);
            }
            if post_err.is_none() {
                for ((&(seq, token), hidden), tap) in
                    rows.iter().zip(&hidden).zip(lane_taps.iter_mut())
                {
                    self.reset_lane_last_full_accept(seq);
                    if let Some(t) = tap.take() {
                        self.record_earlier_draft_taps(seq, vec![t]);
                    }
                    if let Err(err) = self
                        .activate_paged_seq(seq)
                        .and_then(|()| self.observe_mtp(seq, &[token], hidden))
                    {
                        post_err = Some(err);
                        break;
                    }
                    if metal_int8_ckpt {
                        if let Err(err) = self.maybe_capture_bf16_decode_checkpoint_checked(seq) {
                            post_err = Some(err);
                            break;
                        }
                    } else {
                        self.maybe_capture_bf16_decode_checkpoint(seq);
                    }
                }
            }
            if let Some(err) = post_err {
                result = Err(err);
            }
        }
        match result {
            Ok((tokens, _)) => {
                self.decoder.observe_pass(rows.len(), started.elapsed());
                Ok(tokens)
            }
            Err(err) => {
                // `is_kv_capacity_error` (paged block or SSD virtual slab
                // exhaustion) fails atomically before layer 0 runs, and
                // `lanes_step_inner` already rolled back any earlier lanes'
                // `record_tokens` — preserve every lane's KV table and
                // recurrent state so the scheduler can reclaim/preempt a peer
                // and retry cleanly.
                if !self.is_kv_capacity_error(&err) {
                    if self.ssd_kv_is_poisoned() {
                        let _ = self.recover_poisoned_ssd_kv_pool();
                    } else {
                        if let Some(adapter) = &mut self.decoder.paged {
                            drain_paged_writes_before_release(adapter);
                        } else {
                            if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                                ssd_kv.discard_pending_gpu_writes();
                            }
                            synchronize_gpu_streams();
                        }
                        for &(seq, _) in rows {
                            if let Some(adapter) = &mut self.decoder.paged
                                && adapter.activate_request(seq).is_ok()
                            {
                                let _ = adapter.release_request();
                            } else if let Some(ssd_kv) = &mut self.decoder.ssd_kv
                                && self.ssd_kv_owner.is_none()
                                && ssd_kv.has_seq(seq)
                            {
                                let _ = ssd_kv.release_seq(seq);
                                self.decoder.clear_ssd_kv_prefetch_for_seq(seq);
                            }
                            self.release_scheduled_recurrent_for(seq);
                        }
                        self.prune_orphaned_ssd_kv_slabs();
                    }
                }
                Err(err)
            }
        }
    }
    fn decode_step_rows(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        let mut seen = std::collections::HashSet::new();
        if rows.is_empty() || rows.iter().any(|(seq, _)| !seen.insert(*seq)) {
            return Err(Error::from_reason(
                "Qwen4 decode requires a nonempty batch of distinct sequences",
            ));
        }
        if rows.len() > self.scheduler_capacity() {
            return Err(Error::from_reason(
                "Qwen4 scheduled batch exceeds owner capacity",
            ));
        }
        if rows.len() > 1 {
            // Read at every step: a turn's close can move the store up to
            // whole (`promote_store`).
            if rows.len() <= super::decoder::LANE_ROWS
                && (self.decoder.weights.plan.direct || self.decoder.ssd_kv.is_some())
            {
                return self.decode_lanes(rows);
            }
            return self.decode_shared_layers(rows);
        }
        let &(seq, token) = &rows[0];
        self.confirm_pending_tree_commit_for_peer(Some(seq), "qwen4::decoder::decode_step")?;
        self.decoder.check_tree_commit_failed(seq)?;
        self.activate_paged_seq(seq)?;
        self.check_ssd_kv_slab_headroom(
            &[(seq, self.decoder.history.len().saturating_add(1))],
            "Qwen4::decode_step_rows",
        )?;
        // The shared scheduler slices [batch, 1, vocabulary] before sampling
        // each row; retain the singleton token dimension. On CUDA fast mode,
        // keep `logits` lazy while submitting pending states + dirty pool
        // writes + taps asynchronously so `batch_sampling` drains the step in
        // 1 GPU sync instead of 2.
        let lazy = super::cuda_qwen4_fast_enabled();
        let prev = std::mem::replace(&mut self.decoder.cuda_ar_lazy_logits, lazy);
        let step_res = self.decoder.step(token);
        self.decoder.cuda_ar_lazy_logits = prev;
        let logits = step_res?;
        self.reset_lane_last_full_accept(seq);
        if lazy && let Err(err) = self.decoder.flush_cuda_solo_scheduled_ar_step(&logits) {
            if let Some(adapter) = &mut self.decoder.paged {
                drain_paged_writes_before_release(adapter);
            } else {
                synchronize_gpu_streams();
            }
            self.decoder.reset();
            self.clear_saved_history();
            return Err(err);
        }
        if self.mtp.has_owner(seq) {
            let hidden = self.decoder.last_chunk_hidden.clone();
            self.observe_mtp(seq, &[token], &hidden)?;
        }
        if self.metal_int8_decode_prefix_enabled() {
            if self.seq_needs_rolling_decode_checkpoint(seq) {
                if let Err(err) = MxArray::eval_arrays_with_context(
                    &[&logits],
                    "qwen4::decoder::decode_step_ckpt",
                )
                .and_then(|()| {
                    crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                        "qwen4::decoder::decode_step_ckpt::sync",
                    )
                }) {
                    if let Some(adapter) = &mut self.decoder.paged {
                        drain_paged_writes_before_release(adapter);
                    } else {
                        synchronize_gpu_streams();
                    }
                    self.decoder.reset();
                    self.clear_saved_history();
                    self.decoder
                        .mark_tree_commit_failed(seq, err.reason.clone());
                    return Err(err);
                }
                if let Err(err) = self.maybe_capture_bf16_decode_checkpoint_checked(seq) {
                    crate::array::synchronize();
                    self.decoder
                        .mark_tree_commit_failed(seq, err.reason.clone());
                    return Err(err);
                }
            }
        } else {
            self.maybe_capture_bf16_decode_checkpoint(seq);
        }
        Ok(logits)
    }
    /// `rows` through `Decoder::lanes_step`: each row's state leaves its
    /// parked slot for the step and returns to it advanced.
    fn decode_lanes(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        if self.decoder.has_pending_tree_commit() {
            let _ = self
                .decoder
                .eval_and_quarantine_pending_tree_commit(rows[0].0, "qwen4::decoder::decode_lanes");
        }
        for &(seq, _) in rows {
            self.decoder.check_tree_commit_failed(seq)?;
        }
        let started = std::time::Instant::now();
        let mut lanes = Vec::with_capacity(rows.len());
        let mut result = (|| {
            for &(seq, token) in rows {
                self.activate_paged_seq(seq)?;
                lanes.push(super::decoder::Lane {
                    seq,
                    token,
                    state: self.take_active_state(seq),
                });
            }
            let growths: Vec<(SeqId, usize)> = lanes
                .iter()
                .map(|lane| (lane.seq, lane.state.history().len().saturating_add(1)))
                .collect();
            self.check_ssd_kv_slab_headroom(&growths, "Qwen4::decode_lanes")?;
            self.decoder.lanes_step(&mut lanes)
        })();
        let mut hidden = Vec::with_capacity(lanes.len());
        for lane in lanes {
            hidden.push(lane.state.last_chunk_hidden().to_vec());
            self.rows.insert(lane.seq, lane.state);
        }
        if let Ok(ref logits) = result {
            let mut post_err = None;
            let metal_int8_ckpt = self.metal_int8_decode_prefix_enabled();
            if metal_int8_ckpt
                && rows
                    .iter()
                    .any(|&(seq, _)| self.seq_needs_rolling_decode_checkpoint(seq))
                && let Err(err) = MxArray::eval_arrays_with_context(
                    &[logits],
                    "qwen4::decoder::decode_lanes_ckpt",
                )
                .and_then(|()| {
                    crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                        "qwen4::decoder::decode_lanes_ckpt::sync",
                    )
                })
            {
                post_err = Some(err);
            }
            if post_err.is_none() {
                for (&(seq, token), hidden) in rows.iter().zip(&hidden) {
                    self.reset_lane_last_full_accept(seq);
                    if let Err(err) = self
                        .activate_paged_seq(seq)
                        .and_then(|()| self.observe_mtp(seq, &[token], hidden))
                    {
                        post_err = Some(err);
                        break;
                    }
                    if metal_int8_ckpt {
                        if let Err(err) = self.maybe_capture_bf16_decode_checkpoint_checked(seq) {
                            post_err = Some(err);
                            break;
                        }
                    } else {
                        self.maybe_capture_bf16_decode_checkpoint(seq);
                    }
                }
            }
            if let Some(err) = post_err {
                result = Err(err);
            }
        }
        if let Err(ref err) = result {
            // `is_kv_capacity_error` fails atomically in `lane_start`
            // before layer 0 runs, and `lanes_step_inner` already rolled back
            // earlier lanes' `record_tokens` — preserve every lane for retry.
            if !self.is_kv_capacity_error(err) {
                if self.ssd_kv_is_poisoned() {
                    let _ = self.recover_poisoned_ssd_kv_pool();
                } else {
                    // Flush lazy pool writes and drain both GPU streams before releasing KV blocks / state.
                    if let Some(adapter) = &mut self.decoder.paged {
                        drain_paged_writes_before_release(adapter);
                    } else {
                        if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                            ssd_kv.discard_pending_gpu_writes();
                        }
                        synchronize_gpu_streams();
                    }
                    // A failed layer has no trusted frontier in any participating row.
                    for &(seq, _) in rows {
                        if let Some(adapter) = &mut self.decoder.paged
                            && adapter.activate_request(seq).is_ok()
                        {
                            let _ = adapter.release_request();
                        } else if let Some(ssd_kv) = &mut self.decoder.ssd_kv
                            && self.ssd_kv_owner.is_none()
                            && ssd_kv.has_seq(seq)
                        {
                            let _ = ssd_kv.release_seq(seq);
                            self.decoder.clear_ssd_kv_prefetch_for_seq(seq);
                        }
                        self.release_scheduled_recurrent_for(seq);
                    }
                    self.prune_orphaned_ssd_kv_slabs();
                }
            }
        } else {
            self.decoder.observe_pass(rows.len(), started.elapsed());
        }
        result
    }
    fn decode_shared_layers(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        if self.decoder.has_pending_tree_commit() {
            let _ = self.decoder.eval_and_quarantine_pending_tree_commit(
                rows[0].0,
                "qwen4::decoder::decode_shared_layers",
            );
        }
        for &(seq, _) in rows {
            self.decoder.check_tree_commit_failed(seq)?;
        }
        let started = std::time::Instant::now();
        let mut recorded = Vec::with_capacity(rows.len());
        let result = (|| {
            let mut hidden = Vec::with_capacity(rows.len());
            for &(seq, token) in rows {
                self.activate_paged_seq(seq)?;
                hidden.push(self.decoder.scheduled_start(token)?);
                recorded.push(seq);
            }
            for layer in 0..self.decoder.config.num_hidden_layers {
                for (j, &(seq, token)) in rows.iter().enumerate() {
                    self.activate_paged_seq(seq)?;
                    hidden[j] =
                        self.decoder
                            .scheduled_attention(hidden[j].clone(), token, layer)?;
                }
                hidden = self.decoder.scheduled_mlp(&hidden, layer)?;
            }
            let mut logits = Vec::with_capacity(rows.len());
            for (h, &(seq, token)) in hidden.iter().zip(rows) {
                self.reset_lane_last_full_accept(seq);
                self.activate_paged_seq(seq)?;
                logits.push(self.decoder.scheduled_finish(h, token)?);
                self.observe_mtp(seq, &[token], std::slice::from_ref(h))?;
            }
            MxArray::concatenate_many(logits.iter().collect(), Some(0))
        })();
        if let Err(ref err) = result {
            if self.is_kv_capacity_error(err) {
                if let Some(adapter) = &mut self.decoder.paged {
                    for seq in recorded {
                        if adapter.activate_request(seq).is_ok() {
                            let _ = adapter.rollback_last_tokens(1);
                        }
                    }
                }
            } else if self.ssd_kv_is_poisoned() {
                let _ = self.recover_poisoned_ssd_kv_pool();
            } else {
                // Flush lazy pool writes and drain both GPU streams before releasing KV blocks / state.
                if let Some(adapter) = &mut self.decoder.paged {
                    drain_paged_writes_before_release(adapter);
                } else {
                    synchronize_gpu_streams();
                }
                // A failed layer has no trusted frontier in any participating row.
                for &(seq, _) in rows {
                    if let Some(adapter) = &mut self.decoder.paged
                        && adapter.activate_request(seq).is_ok()
                    {
                        let _ = adapter.release_request();
                    }
                    self.release_scheduled_recurrent_for(seq);
                }
            }
        } else {
            self.decoder.observe_pass(rows.len(), started.elapsed());
        }
        result
    }
}
