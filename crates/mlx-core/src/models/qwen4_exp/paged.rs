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
    ScheduledStateCapacity,
};
use crate::engine::paged_stepper::PagedStepper;
use crate::engine::scheduler::MeasuredConfig;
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
        let mut max_step = geometric_max_step_blocks(extent, plan.max_blocks, bpb);
        if plan.max_blocks >= 4096 && adapter.layer_kv_pool().is_zero_copy_resizable() {
            max_step = max_step.max(extent.saturating_mul(16));
        }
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
    let (dtype, index_dtype) = match config.kv_format {
        crate::transformer::KvFormat::Int8 => (
            mlx_paged_attn::metal::MetalDtype::Int8,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ),
        crate::transformer::KvFormat::Bf16 => (
            mlx_paged_attn::metal::MetalDtype::BFloat16,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ),
        crate::transformer::KvFormat::Nvfp4 => (
            mlx_paged_attn::metal::MetalDtype::Nvfp4,
            mlx_paged_attn::metal::MetalDtype::Fp8E4M3,
        ),
        crate::transformer::KvFormat::Fp8 => {
            return Err(Error::from_reason(
                "Qwen4 paged KV pool does not support fp8 kvFormat; load with 'bf16', 'int8', or 'nvfp4'",
            ));
        }
    };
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
    let index_dtype = match config.kv_format {
        crate::transformer::KvFormat::Nvfp4 => mlx_paged_attn::metal::MetalDtype::Fp8E4M3,
        crate::transformer::KvFormat::Int8 | crate::transformer::KvFormat::Bf16 => {
            mlx_paged_attn::metal::MetalDtype::BFloat16
        }
        crate::transformer::KvFormat::Fp8 => {
            return Err(Error::from_reason(
                "Qwen4 paged KV pool does not support fp8 kvFormat; load with 'bf16', 'int8', or 'nvfp4'",
            ));
        }
    };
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

fn record_base_gpu_stream(stream: Stream) {
    let generation = Stream::generation();
    if stream.inner.index != generation.inner.index {
        BASE_GPU_STREAM.with(|slot| slot.set(Some(stream)));
    }
}

/// Synchronize `Stream::generation()`, `Stream::default(DeviceType::Gpu)`, any
/// thread-local recorded base GPU stream (for callers nested inside
/// `StreamContext`), and the thread's active default stream
/// (`crate::array::synchronize()`).
pub(super) fn synchronize_gpu_streams() {
    Stream::generation().synchronize();
    Stream::default(DeviceType::Gpu).synchronize();
    if let Some(base) = BASE_GPU_STREAM.with(std::cell::Cell::get) {
        base.synchronize();
    }
    crate::array::synchronize();
}

/// Flush any lazy native pool-write graphs while the sequence still owns its
/// physical pages — discarding retained dirty graphs if evaluation fails so an
/// aborted request can never write into recycled pages later — and drain both
/// `Stream::generation()` and `Stream::default(DeviceType::Gpu)` before
/// releasing pages back to the pool.
pub fn drain_paged_writes_before_release(adapter: &mut PagedKVCacheAdapter) {
    Stream::generation().synchronize();
    Stream::default(DeviceType::Gpu).synchronize();
    if let Some(base) = BASE_GPU_STREAM.with(std::cell::Cell::get) {
        base.synchronize();
    }
    if adapter.eval_pending_pool_writes().is_err() {
        adapter.discard_pending_pool_writes();
    }
    synchronize_gpu_streams();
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
        self.paged_prefill_with_options(tokens, &[], true, total_prompt_len, stream)?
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
        self.prefix_states.clear_seq_prefix_breakpoints(seq);
        self.decoder.clear_scheduled_chunk_ple_for(seq);
        if self.exclusive_draft_armed {
            self.exclusive_draft_armed = false;
            self.end_draft_turn(seq);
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
        self.close_prefix_turn_with_final(seq, final_id);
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
            let owns_ssd_kv = self
                .ssd_kv_owner
                .is_some_and(|(owner_seq, _)| owner_seq == seq);
            if owns_ssd_kv {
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
                        crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                            "qwen4::ssd_kv::finalize_paged_turn",
                        )?;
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
            } else if !keep_reuse {
                self.decoder.reset();
                self.clear_saved_history();
            }
        } else if !keep_reuse {
            self.decoder.reset();
            self.clear_saved_history();
        }
        if !keep_reuse {
            self.decoder.clear_gather_block_cache();
            self.reset_draft_lane(seq);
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
            && self.ssd_kv_owner.is_some_and(|(owner, _)| owner == seq)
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
        self.discard_bf16_decode_checkpoint(seq);
        self.close_prefix_turn(seq);
        let owns_ssd_kv = self
            .ssd_kv_owner
            .is_some_and(|(owner_seq, _)| owner_seq == seq);
        if let Some(adapter) = &mut self.decoder.paged {
            drain_paged_writes_before_release(adapter);
            let _ = adapter.release_request();
        } else if self.decoder.ssd_kv.is_some() {
            if owns_ssd_kv {
                if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                    ssd_kv.discard_pending_gpu_writes();
                }
                self.decoder.reset();
                self.clear_saved_history();
                let _ = self.deactivate_ssd_kv_and_restore_paged();
            }
        } else {
            synchronize_gpu_streams();
        }
        self.reset_draft_lane(seq);
        let _ = self.decoder.take_prefill_ckpt();
        if self.decoder.ssd_kv.is_some() && !owns_ssd_kv {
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
        if self.decoder.paged.is_none() {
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
        if tokens.len() < prefix_state::BLOCK_ROWS
            || self.prefix_states.store.entries().next().is_none()
            || tokens.contains(&(IMAGE_TOKEN_ID as u32))
        {
            return 0;
        }
        let Some(adapter) = self.decoder.paged.as_ref() else {
            return 0;
        };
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
        self.activate_row(seq)?;
        if let Some(media) = self.media_prefill.as_mut() {
            media.cache_salt = salt;
        }
        let mut media_spec = self.media_specs.get(&seq).cloned();
        let healthy_warm_ssd_owner = self.ssd_kv_owner.is_some_and(|(owner, _)| owner == seq)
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
            self.ssd_kv_owner == Some((seq, salt))
                && ssd_kv.check_writer_health().is_ok()
                && ssd_kv.has_normal_kv_planes()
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
        let (cuts, anchors, mut ends, keys) = if text {
            let cuts = prefix_state::boundaries(tokens, &self.prefix_states.open);
            let anchors = self.prefix_states.anchors_for_seq(Some(seq), tokens);
            let ends = if text_single_pass_eligible {
                // Recomputed below once prefix lookup, pool allocation, and
                // checkpoint headroom resolve; pass-invariant text keys do not
                // depend on `ends`.
                Vec::new()
            } else {
                let pass_cuts = prefix_state::merge_cuts(&cuts, &anchors);
                prefix_state::pass_ends(tokens.len(), &pass_cuts, |row| {
                    self.decoder.prefill_rows_at(row)
                })
            };
            let pass_invariant = self.pass_invariant_text_keys_enabled();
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
            (cuts, anchors, ends, keys)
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
                        (plan.cuts, Vec::new(), plan.ends, plan.keys)
                    }
                    Err(plan_arc) => {
                        precomputed_chain = Some(plan_arc.chain.clone());
                        (
                            plan_arc.cuts.clone(),
                            Vec::new(),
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
                (cuts, Vec::new(), ends, keys)
            }
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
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
            self.prefix_states.counters.restored += 1;
            if !restored_cell_is_media && cached > 0 {
                self.restore_draft_window_for_hit(seq, hit.id, cached, &tokens[..cached]);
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
                prefix_state::pass_ends_from(cached, tokens.len(), &anchors, |row| {
                    self.decoder.prefill_rows_at(row)
                })
            };
        } else if text_single_pass_eligible {
            // Tight-fit host fallback: split at assistant openings and anchors
            // so checkpoints publish at pass boundaries with zero extra
            // `prefill_ckpt` frontier retained.
            let pass_cuts = prefix_state::merge_cuts(&cuts, &anchors);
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
                    self.ssd_kv_owner = Some((seq, salt));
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
            if let Some(ssd_kv) = old_ssd.as_ref() {
                log_ssd_kv_deactivating(ssd_kv.stats());
            }
            let prev_owner = self.ssd_kv_owner.take();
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
        if self.decoder.ssd_kv.is_none() {
            self.ssd_kv_owner = None;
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
        if let Some(guard) = &self._pool_guard {
            crate::cache_limit::coordinator().update_pool(guard.id(), 0);
        }
        crate::array::memory::clear_cache();
        self.restore_paged_pool_locked()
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
        if let Some(adapter) = &mut self.decoder.paged
            && had_table
        {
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
        let had_row = self.rows.contains_key(&victim) || self.active_seq == Some(victim);
        self.release_scheduled_recurrent_for(victim);
        if record_barrier_eviction {
            self.evicted_barrier_seqs.push(victim);
        }
        had_table || had_row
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
            let step = {
                let adapter = self.decoder.paged.as_mut().ok_or_else(|| {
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
                let required = needed.saturating_add(adapter.held_blocks());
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
        let (step, before_blocks, after_blocks) = {
            let Some(adapter) = self.decoder.paged.as_mut() else {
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
            let required = needed.saturating_add(adapter.held_blocks());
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
        super::memory::state_room(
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
        if !self.decoder.has_pending_tree_commit() {
            return Ok(());
        }
        let owners = self.decoder.pending_tree_commit_owners().to_vec();
        let fallback = caller_seq.or(self.active_seq).unwrap_or(0);
        if let Err(err) = self
            .decoder
            .eval_and_quarantine_pending_tree_commit(fallback, ctx)
        {
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(Stream::default(
                    crate::accelerator::default_stream_device(),
                ));
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(Stream::generation());
            if let Some(seq) = caller_seq {
                if owners.is_empty() || owners.contains(&seq) {
                    return Err(err);
                }
            } else {
                return Err(err);
            }
        }
        Ok(())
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
            ends,
            mut keys,
            single_pass_ckpt,
        } = passes;
        let points = if publish {
            let replay = prefix_state::replay_row(&cuts, &ends, tokens.len());
            prefix_state::plan_points_with_anchors(
                resume,
                replay,
                &ends,
                grid,
                states.interval,
                &anchors,
            )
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
    /// onto a persistent SSD tier on CUDA so concurrent worker turns never
    /// starve `DFlash2State` persistence behind `DELAY = 10s` or active peers.
    fn close_prefix_turn_with_final(&mut self, seq: SeqId, final_id: Option<EntryId>) {
        let expedite = final_id.filter(|_| {
            self.decode_checkpoint_enabled()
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
        if let Some(disk) = self.disk.as_mut() {
            disk.drops(memory_drops(&self.prefix_states.counters));
            if let Some(id) = expedite {
                disk.expedite_point(id);
                self.prefix_states.mark_entry_draft_window_expedited(id);
            }
            disk.close(seq);
        }
        self.prefix_states.end_turn(seq);
        let closing = self.disk.as_ref().is_some_and(|disk| {
            disk.closer
                .closing
                .load(std::sync::atomic::Ordering::Acquire)
        });
        let allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(closing);
        if (had_turn || had_open_cursor || expedite.is_some())
            && let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut())
            && (allow_gpu_sync
                || closing
                || !self.prefix_states.has_unpacked_disk_device_draft_windows())
        {
            // Run `step_now` when an active prefix turn/cursor actually closed
            // (or a final state was expedited) so closed cursors, blocks beyond
            // `MAX_PINNED_BLOCKS`, and due state points never strand under
            // exclusive or overlapping Metal turns, while skipping redundant
            // synchronous passes on fresh turn admission (`prime_prefix_state_inner`)
            // and already-closed finalize/evict calls.
            disk.with_draft_windows(&mut self.prefix_states, allow_gpu_sync, |disk, store| {
                disk.step_now(store, adapter);
            });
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
        // Avoid packing freshly detached `Device` draft windows during active
        // decode polling unless a close flush was requested or `disk.delay`
        // elapsed; closed turns pack their windows in
        // `close_prefix_turn_with_final`.
        let prev_min_age = self.prefix_states.draft_window_pack_min_age;
        self.prefix_states.draft_window_pack_min_age = (!closing).then_some(disk.delay);
        let out =
            disk.with_draft_windows(&mut self.prefix_states, allow_gpu_sync, |disk, store| {
                disk.poll_landings(store, adapter)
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
            || self.decoder.ssd_kv.is_some()
            || self.paged_restore_pending
        {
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
        adapter.grow_for(u32::try_from(blocks - cached.min(blocks)).unwrap_or(u32::MAX));
        Some(())
    }

    /// What stored states may hold now (see [`super::memory::state_room`]).
    pub fn state_room(&self) -> u64 {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(room) = self.prefix_states.room_override {
            return room;
        }
        let c = &self.decoder.config;
        let held = (self.rows.len() + usize::from(self.active_seq.is_some())) as u64
            * super::memory::row_state_bytes(c)
            + self.mtp.held_bytes(c)
            + self.reserved_draft_lane_bytes()
            + self.extra_draft_state_bytes()
            + self.prefill_ckpt_held_bytes()
            + self.prefix_states.live_draft_windows_bytes();
        super::memory::state_room(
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
        if let Some(old) = retired_old {
            states.remove_entry_draft_window(old);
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
            // On live macOS Metal (`StorageModeShared`), defer `top_up_shared`
            // until turn close (`close_prefix_turn_with_final`) / idle `step`
            // so mid-prefill checkpoints never trigger `PoolBlocks::begin`
            // synchronous GPU stream drains while prefill chunks are in flight.
            // `seq`'s KV blocks stay pinned in its active block table until
            // `close_prefix_turn_with_final` runs `disk.step_now`.
            let defer_metal_mid_prefill_top_up = !cfg!(any(test, feature = "test-hooks"))
                && crate::accelerator::host_has_metal()
                && adapter.layer_kv_pool().is_all_shared();
            if !defer_metal_mid_prefill_top_up {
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
        self.design_b_bf16_enabled()
            || self.metal_single_pass_prefix_enabled()
            || self.metal_int8_decode_prefix_capable()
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
        if let Some(track) = self.prefix_states.decode_tracks.remove(&seq)
            && let Some((cp_id, cp_pub, _)) = track.checkpoint
        {
            self.retire_rolling_decode_checkpoint(cp_id, cp_pub);
            self.telemetry.sync(&self.prefix_states);
        }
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
        crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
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
        if self.decoder.history.len() < depth {
            return Ok(());
        }
        let keys = vec![Vec::new(); blocks];
        let chain =
            match crate::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes(
                &self.decoder.history[..depth],
                depth as u32,
                prefix_state::BLOCK_ROWS as u32,
                &keys,
                track.salt,
            ) {
                Some(c) if c.len() == blocks => c,
                _ => return Ok(()),
            };
        {
            let Some(adapter) = self.decoder.paged.as_ref() else {
                return Ok(());
            };
            if adapter.request_tokens().len() < depth
                || adapter.request_tokens()[..depth] != self.decoder.history[..depth]
            {
                return Ok(());
            }
            self.prefix_states.prune(adapter, grid);
        }
        // Check for an existing RAM entry on this lineage BEFORE evicting any
        // victims so a duplicate lineage never evicts useful peer/cached state
        // or the shared checkpoint itself.
        let lineage = Lineage {
            tokens: &self.decoder.history[..depth],
            extra_keys: &keys,
            salt: track.salt,
        };
        let (_, on_block) = self.prefix_states.store.locate(lineage);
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
                register_committed_blocks_incremental(adapter, depth, &keys, track.salt, &chain)
            });
            if !registered {
                self.prefix_states.counters.refused_register += 1;
                return Ok(());
            }
            drop(cell);
            self.prefix_states.store.reuse(existing_id, true);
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
                register_committed_blocks_incremental(adapter, depth, &keys, track.salt, &chain);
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
            extra_keys: &keys,
            salt: track.salt,
        };
        let (_, on_block) = states.store.locate(lineage);
        let disk_only =
            on_block.filter(|&id| states.store.get(id).is_some_and(|e| e.ram().is_none()));
        let (id, is_new) = if let Some(id) = disk_only {
            states.store.promote(id, cell);
            states.store.reuse(id, true);
            (id, true)
        } else {
            match states.store.insert(lineage, cell, StateClass::Checkpoint) {
                Ok(inserted) => (inserted.id, inserted.new),
                Err(_) => {
                    states.counters.refused_register += 1;
                    return Ok(());
                }
            }
        };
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
        if self.decoder.history.len() >= depth {
            use crate::models::qwen3_5::dflash2_state::store::Lineage;
            let keys = vec![Vec::new(); blocks];
            let lineage = Lineage {
                tokens: &self.decoder.history[..depth],
                extra_keys: &keys,
                salt: track.salt,
            };
            let (_, on_block) = self.prefix_states.store.locate(lineage);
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

    fn paged_prefill_with_options(
        &mut self,
        tokens: &[u32],
        next_hint: &[u32],
        project_final: bool,
        total_prompt_len: usize,
        stream: Stream,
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
                                self.record_earlier_draft_taps(seq, passes);
                                self.reach_prefix_point(seq, to, cut_ok);
                                if queued {
                                    self.flush_live_draft_window_async(seq);
                                }
                            } else {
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
    ) -> Result<MxArray> {
        if from == 0
            && to == tokens.len()
            && self.media_prefill.is_none()
            && !self.media_specs.contains_key(&seq)
            && !self.mtp_tracking(seq)
            && !self.mtp.has_owner(seq)
            && !self.prefix_states.turns.contains_key(&seq)
            && self.decoder.can_use_ssd_kv_layer_prefill(tokens)
        {
            let chunk_skip =
                self.draft_tap_skip_before_row_for_range(seq, 0, Some(total_prompt_len));
            self.decoder.set_hidden_taps_skip_before_row(chunk_skip);
            if let Some(logits) = self
                .decoder
                .try_prefill_ssd_kv_layer_grouped(tokens, project_final)?
            {
                let reached = tokens.len();
                let cut_ok = self
                    .prefix_states
                    .turns
                    .get(&seq)
                    .is_some_and(|turn| turn.cold_pass(0, reached));
                if self.should_capture_draft_window(seq) {
                    let passes = self.decoder.take_hidden_taps();
                    let queued = self.record_taps_range_to_draft_window(seq, &passes, 0, reached);
                    self.record_earlier_draft_taps(seq, passes);
                    self.reach_prefix_point(seq, reached, cut_ok);
                    if queued {
                        self.flush_live_draft_window_async(seq);
                    }
                } else {
                    self.reach_prefix_point(seq, reached, cut_ok);
                }
                if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                    ssd_kv.log_phase_delta("prefill_end");
                }
                return Ok(logits);
            }
        }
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
            let end = (start + planned.max(1)).min(to);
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
                self.record_earlier_draft_taps(seq, passes);
                self.reach_prefix_point(seq, reached, cut_ok);
                if queued {
                    self.flush_live_draft_window_async(seq);
                }
            } else {
                if let (Some(point), Some(ckpt_caches)) = (interior, ckpt_caches) {
                    self.reach_interior_prefix_point(seq, point.row, cut_ok, ckpt_caches);
                }
                self.reach_prefix_point(seq, reached, cut_ok);
            }
            start = end;
        }
        if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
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
    fn next_resumable_subchunk_end(
        &self,
        seq: SeqId,
        slice_start: usize,
        sub_start: usize,
        slice_end: usize,
        max_resumable: usize,
    ) -> usize {
        if slice_end.saturating_sub(slice_start) <= max_resumable {
            return slice_end;
        }
        let max_end = slice_end.min(sub_start.saturating_add(max_resumable.max(1)));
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
        if self.decoder.history.len() + queries > self.decoder.context_window {
            return Ok(false);
        }
        Ok(self
            .decoder
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen4 speculative reservation has no paged cache"))?
            .reserve_rows(queries as u32)
            .is_ok())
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
            self.commit_scheduled_multi_lane_verify_tree_impl(commits)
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
            self.commit_scheduled_multi_lane_verify_tree_impl(commits)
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
            self.close_prefix_turn(seq);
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
    }
    fn scheduled_prefix_probe_generation(&self) -> u64 {
        self.prefix_states.probe_generation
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
        _base: &Self::PrefixState,
        start: usize,
        end: usize,
        generation_stream: Stream,
        _first_chunk: bool,
    ) -> Result<Option<MxArray>> {
        set_last_prefill_slice_synchronized(self, false);
        self.decoder.last_prefill_ple_wait_ns = 0;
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
        let max_resumable = self.max_resumable_prefill_chunk();
        let chunk_end = self.next_resumable_subchunk_end(seq, start, start, end, max_resumable);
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
        set_last_prefill_slice_synchronized(self, false);
        self.decoder.last_prefill_ple_wait_ns = 0;
        self.confirm_pending_tree_commit_for_peer(Some(seq), "qwen4::decoder::scheduled_prefill")?;
        self.decoder.check_tree_commit_failed(seq)?;
        let has_paused = self.prefill_runs.contains_key(&seq);
        let slice_len = end.saturating_sub(start);
        let max_resumable = self.max_resumable_prefill_chunk();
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
            let res = self.run_scheduled_prefill_slice(
                seq,
                source,
                base,
                start,
                end,
                stream,
                first_chunk,
            );
            return res.map(ScheduledPrefillPass::Done);
        }

        record_base_gpu_stream(Stream::default(DeviceType::Gpu));
        crate::transformer::paged_kv_cache_adapter::record_base_gpu_stream_if_default();
        self.activate_paged_seq(seq)?;
        let skip_before = self.draft_tap_skip_before_row_for_range(seq, start, Some(source.len()));
        self.decoder.set_hidden_taps_skip_before_row(skip_before);
        let capture_mode = if self.mtp_tracking(seq) {
            super::decoder::ChunkHiddenCapture::ContiguousWindow
        } else {
            super::decoder::ChunkHiddenCapture::Off
        };
        let prev_capture = self.decoder.set_capture_chunk_hidden(capture_mode);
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
        let mut pass_ple_wait_ns: u64 = 0;
        let pass_started = std::time::Instant::now();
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
                        let e = self.next_resumable_subchunk_end(seq, start, s, end, max_resumable);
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
                            self.next_resumable_subchunk_end(seq, start, e, end, max_resumable)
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
                                self.record_earlier_draft_taps(seq, passes);
                                if self.reach_prefix_point(seq, sub_end, cut_ok) {
                                    post_eval_async_work = true;
                                }
                                if queued {
                                    self.flush_live_draft_window_async(seq);
                                    post_eval_async_work = true;
                                }
                            } else {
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
                            subchunks_in_pass += 1;
                            if sub_end < end {
                                let elapsed = pass_started.elapsed().as_secs_f64() * 1000.0;
                                if budget > 0.0 && budget.is_finite() && elapsed >= budget * 0.5 {
                                    if post_eval_async_work {
                                        crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                                            stream,
                                            "qwen4::prefill::between_chunks::sync",
                                        )?;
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
        if outcome.is_err() {
            let _ = self.decoder.take_prefill_ckpt();
            let _ = self.decoder.take_next_chunk_ple();
            self.decoder.clear_scheduled_chunk_ple_for(seq);
            self.prefill_runs.remove(&seq);
            if let Some(turn) = self.prefix_states.turns.get_mut(&seq) {
                turn.single_pass_ckpt = false;
            }
            let _ = self.decoder.pause_taps();
            stream.synchronize();
            if let Some(adapter) = &mut self.decoder.paged {
                drain_paged_writes_before_release(adapter);
            } else {
                synchronize_gpu_streams();
            }
            stream.synchronize();
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(stream);
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(Stream::default(
                    crate::accelerator::default_stream_device(),
                ));
            self.prefix_states
                .discard_unverified_device_draft_windows_for_stream(Stream::generation());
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
                if !post_eval_async_work && no_pending_writes && all_state_available {
                    let default_gpu = Stream::default(DeviceType::Gpu);
                    let thread_gen = Stream::generation();
                    if !self.decoder.last_resumable_prefill_synced_gpu_streams {
                        // `prefill.rs` skipped `synchronize_gpu_streams_checked`
                        // (e.g., unbudgeted non-`DirectIdentity` resume on
                        // `Stream::generation()`): checked-sync `stream`,
                        // `thread_gen`, and `default_gpu` now.
                        if let Err(err) =
                            crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                                stream,
                                "qwen4::resumable_prefill::prefill_stream",
                            )
                        {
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
                            self.prefix_states
                                .discard_unverified_device_draft_windows_for_stream(default_gpu);
                            crate::array::clear_cache();
                            return Err(err);
                        }
                    } else if stream.inner.index != default_gpu.inner.index
                        && stream.inner.index != thread_gen.inner.index
                        && default_gpu.inner.index != thread_gen.inner.index
                    {
                        // `prefill.rs` already ran `synchronize_gpu_streams_checked`
                        // inside `StreamContext::new(stream)` (which synced
                        // `thread_gen` and `stream`, plus `BASE_GPU_STREAM` ==
                        // `default_gpu` when `stream == thread_gen`). Only a
                        // third distinct GPU stream still needs `default_gpu`
                        // synced.
                        if let Err(err) = crate::array::memory::synchronize_checked(
                            "qwen4::resumable_prefill::default_stream",
                        ) {
                            self.prefix_states
                                .discard_unverified_device_draft_windows_for_stream(default_gpu);
                            crate::array::clear_cache();
                            return Err(err);
                        }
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
        let window = self
            .memory_plan
            .pool
            .as_ref()
            .map(|pool| pool.lane.window.maximum())
            .or_else(|| self.ssd_kv_plan.map(|ssd| ssd.physical_window_tokens))?;
        Some(window.min(self.context_cap()))
    }
    fn supports_exclusive_ssd_kv(&self) -> bool {
        self.ssd_kv_plan.is_some()
    }
    fn has_active_ssd_kv(&self) -> bool {
        self.decoder.ssd_kv.is_some() || self.paged_restore_pending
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
                + self.prefix_states.bytes(),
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
        let Some(adapter) = self.decoder.paged.as_mut() else {
            return Ok(());
        };
        if adapter.block_table_for(seq).is_some() {
            adapter.activate_request(seq)
        } else {
            adapter.begin_request(seq)
        }
        .map_err(Error::from_reason)
    }
    fn park_active_scheduled_recurrent(&mut self) -> Result<()> {
        self.park_row()
    }
    fn release_scheduled_cache(&mut self, seq: SeqId) -> Result<()> {
        set_last_prefill_slice_synchronized(self, false);
        self.active_scheduled_seqs.remove(&seq);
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
        if self.decoder.pending_tree_commit_only_owner(seq) {
            if self
                .decoder
                .flush_pending_tree_commit("qwen4::decoder::release_cache")
                .is_err()
            {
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
        if self.ssd_kv_owner.is_some_and(|(s, _)| s == seq) {
            self.decoder.clear_gather_block_cache();
            self.deactivate_ssd_kv_and_restore_paged()?;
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
    /// A preempted turn's blocks go back without publication: its rows past
    /// the last stored state include decode rows, which are not what a cold
    /// prefill writes. Its replay resumes from its stored states.
    fn preempt_scheduled_cache(
        &mut self,
        seq: SeqId,
        _: u64,
        _: crate::engine::scheduler::PreemptionMode,
    ) -> Result<()> {
        set_last_prefill_slice_synchronized(self, false);
        self.media_specs.remove(&seq);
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
        let _ = self.decoder.pause_taps();
        self.decoder.clear_rotary_tables();
        self.close_prefix_turn(seq);
        self.reset_draft_lane(seq);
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
    fn tick_state_disk(
        &mut self,
        _tick: crate::models::qwen3_5::dflash2_state::disk::Tick,
    ) -> bool {
        if !cfg!(any(test, feature = "test-hooks"))
            && (crate::accelerator::host_has_metal() || super::cuda_qwen4_fast_enabled())
            && (!self.open_turns.is_empty() || self.exclusive_turn)
        {
            return self.poll_disk_landings();
        }
        let landed = self.top_up_disk();
        self.maybe_demote_idle_prefixes();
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
        let (ssd_kv, hydration) = match alloc_res {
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
            crate::cache_limit::coordinator().update_pool(guard.id(), allocated);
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
            let step = {
                let adapter = decoder.paged.as_mut().ok_or_else(|| {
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
                let required = needed.saturating_add(adapter.held_blocks());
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
                    if let Some(adapter) = decoder.paged.as_mut()
                        && had_table
                    {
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
                        window: frozen,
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
        let ring = slot.model.config.sliding_window.saturating_sub(1);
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
                    cutoff = cutoff.min(point.row.saturating_sub(ring));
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
        let live_from_device = match self.prefix_states.entry_stored_draft_window(hit_id) {
            Some(prefix_state::StoredDraftWindow::Device { window, .. }) => {
                let res = if window.slots() == slots {
                    window.snapshot()
                } else {
                    window.repack_into_slots(slots)
                };
                Some(res)
            }
            Some(prefix_state::StoredDraftWindow::Host(_)) => None,
            None => return,
        };
        let live_win_opt = match live_from_device {
            Some(Ok(win)) => Some(win),
            Some(Err(err)) => {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp::prefix",
                    seq,
                    cached,
                    error = %err,
                    "failed to snapshot device DraftContextWindow on warm prefix hit; falling back to cold draft context"
                );
                return;
            }
            None => None,
        };
        let Some(packed) = self.prefix_states.pack_entry_draft_window(hit_id) else {
            return;
        };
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
        let live_win = match live_win_opt {
            Some(win) => win,
            None => match packed.to_window_with_slots(slots) {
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
            },
        };
        self.prefix_states.draft_windows.insert(seq, live_win);
        self.prefix_states
            .set_restored_draft_window(seq, Arc::clone(&packed));
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(ctx) = self.draft_lane_context_mut(seq) {
            let fresh = crate::models::qwen3_5::dflash2::DFlash2ContextCache::new_with_guard_slots(
                &draft_model.config,
                crate::models::qwen3_5::dflash2::DRAFT_RING_GUARD_SLOTS,
            );
            let ring = std::mem::replace(ctx, fresh);
            match prefix_state::restore_dflash2_context_from_packed(
                ring,
                &draft_model,
                &packed,
                lineage,
            ) {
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
            if rows.len() <= super::decoder::LANE_ROWS && self.decoder.weights.plan.direct {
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
                // `is_paged_allocation_blocked` fails atomically in
                // `lane_start` before layer 0 runs, and `lanes_step_inner`
                // already rolled back any earlier lanes' `record_tokens` —
                // preserve every lane's KV table and recurrent state so the
                // scheduler can reclaim/preempt a peer and retry cleanly.
                if !crate::engine::scheduler::is_paged_allocation_blocked(&err.reason) {
                    if let Some(adapter) = &mut self.decoder.paged {
                        drain_paged_writes_before_release(adapter);
                    } else {
                        synchronize_gpu_streams();
                    }
                    for &(seq, _) in rows {
                        if let Some(adapter) = &mut self.decoder.paged
                            && adapter.activate_request(seq).is_ok()
                        {
                            let _ = adapter.release_request();
                        }
                        self.release_scheduled_recurrent_for(seq);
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
            if rows.len() <= super::decoder::LANE_ROWS && self.decoder.weights.plan.direct {
                return self.decode_lanes(rows);
            }
            return self.decode_shared_layers(rows);
        }
        let &(seq, token) = &rows[0];
        self.confirm_pending_tree_commit_for_peer(Some(seq), "qwen4::decoder::decode_step")?;
        self.decoder.check_tree_commit_failed(seq)?;
        self.activate_paged_seq(seq)?;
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
            // `is_paged_allocation_blocked` fails atomically in `lane_start`
            // before layer 0 runs, and `lanes_step_inner` already rolled back
            // earlier lanes' `record_tokens` — preserve every lane for retry.
            if !crate::engine::scheduler::is_paged_allocation_blocked(&err.reason) {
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
                self.activate_paged_seq(seq)?;
                logits.push(self.decoder.scheduled_finish(h, token)?);
                self.observe_mtp(seq, &[token], std::slice::from_ref(h))?;
            }
            MxArray::concatenate_many(logits.iter().collect(), Some(0))
        })();
        if let Err(ref err) = result {
            if crate::engine::scheduler::is_paged_allocation_blocked(&err.reason) {
                if let Some(adapter) = &mut self.decoder.paged {
                    for seq in recorded {
                        if adapter.activate_request(seq).is_ok() {
                            let _ = adapter.rollback_last_tokens(1);
                        }
                    }
                }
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
