//! Grouped block-paged KV cache coordinator for Inkling-2-Mini.
//!
//! Inkling-2-Mini executes 24 physical layers across 48 logical visits:
//! - Group 0: **8 Global visits** (`5, 11, 17, 23, 29, 35, 41, 47`), `AttentionKind::Full`,
//!   `num_kv_heads = 8`, `head_size = 128`, `block_size = 32`.
//! - Group 1: **40 SWA visits**, `AttentionKind::SlidingWindow { sliding_window: 1024 }`,
//!   `num_kv_heads = 8`, `head_size = 128`, `block_size = 32`.
//!
//! Defaults to **INT8 32-token KTM** (`PageLayout { keys_token_major: true, .. }`,
//! `MetalDtype::Int8`) on Metal with `KvFormat::Bf16` opt-in fallback.
//! Expired SWA blocks beyond `sliding_window = 1024` are retired to a reserved null-block
//! sentinel while absolute logical positions stay intact for `tau(p)` and `rel_bias`.

use std::sync::{Arc, Mutex};

use mlx_paged_attn::metal::MetalDtype;
use mlx_paged_attn::{BlockAllocator, CacheRecency, LayerKVPool, PageLayout, PagedAttentionConfig};
use napi::bindgen_prelude::{Error, Result};

use crate::engine::backend::SpecFrontier;
use crate::engine::governor::governor::{Governor, ModelGuard, ModelRegistration};
use crate::engine::spec_paged::SpecPagedCache;
use crate::transformer::kv_cache::KvFormat;
use crate::transformer::kv_cache_spec::{
    AttentionKind, KVCacheDType, KVCacheGroup, KVCachePhysicalLayout, LayerKVCacheRoute,
    LayerKVCacheSpec, group_layer_kv_cache_specs,
};
use crate::transformer::paged_kv_cache_adapter::{ColdTierContext, PagedKVCacheAdapter};
use crate::transformer::{Activations, HybridKVCacheCoordinator, PruneOnlySpecPagedCache};

use super::config::Inkling2Config;
use super::kernels::Inkling2KvDtype;
use super::memory::Inkling2PoolPlan;

/// Default page size (tokens per block) for Inkling-2-Mini.
/// INT8 KTM requires `block_size = 32`; BF16 supports `16` or `32` (default `32`).
pub const INKLING2_PAGED_BLOCK_SIZE: u32 = 32;

/// Maximum prefill chunk size (rows per in-place MPP chunk) on Metal/default backends.
pub const INKLING2_PAGED_PREFILL_MAX_CHUNK: u32 = 2048;

/// Maximum prefill chunk size on CUDA (4096 rows doubles expert batching and aligns
/// with the 4096-token rolling checkpoint interval).
pub const INKLING2_PAGED_PREFILL_MAX_CHUNK_CUDA: u32 = 4096;

/// Effective maximum prefill chunk size for the active backend.
pub fn default_inkling2_paged_prefill_max_chunk() -> u32 {
    if crate::accelerator::cuda_ops_available() {
        INKLING2_PAGED_PREFILL_MAX_CHUNK_CUDA
    } else {
        INKLING2_PAGED_PREFILL_MAX_CHUNK
    }
}

/// Default logical context window budgeted for paged KV pools (grows/configures up to
/// `config.max_position_embeddings`). 32K tokens is ~786 MiB in INT8 KTM across both groups.
pub const INKLING2_DEFAULT_MAX_MODEL_LEN: u32 = 32_768;

/// Default concurrent sequence lanes sized into the grouped pools.
pub const INKLING2_DEFAULT_MAX_CONCURRENT_SEQS: u32 = 4;

const BYTES_PER_MIB: u64 = 1024 * 1024;
const MIN_POOL_MEMORY_MB: u64 = mlx_paged_attn::MIN_GPU_MEMORY_MB as u64;

/// Geometric KV pool growth step cap scaled to the planned pool budget.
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
/// On Windows (`is_windows == true`), caps `max_step` to at most `512 MiB` worth of blocks
/// (floored at `extent_blocks`) so any rare mid-run VMM grow stays small and avoids multi-second
/// WDDM `D3DKMTMakeResident` stalls.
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

/// Default KV format for Inkling-2-Mini: **INT8 32-token KTM** on Metal and CUDA GPU, BF16 elsewhere.
pub fn default_inkling2_kv_format() -> KvFormat {
    let gpu_paged = crate::engine::persistence::paged_kv_backend_available()
        && unsafe { mlx_sys::mlx_default_device() } == 1;
    if gpu_paged {
        KvFormat::Int8
    } else {
        KvFormat::Bf16
    }
}

/// Configuration for [`Inkling2KVCacheCoordinator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inkling2PagedConfig {
    pub kv_format: KvFormat,
    pub block_size: u32,
    pub max_model_len: u32,
    pub max_chunk: u32,
    pub max_concurrent_sequences: u32,
    pub gpu_memory_mb: Option<u32>,
}

impl Inkling2PagedConfig {
    pub fn default_for_config(config: &Inkling2Config) -> Self {
        let model_cap = u32::try_from(config.max_position_embeddings).unwrap_or(u32::MAX);
        Self {
            kv_format: default_inkling2_kv_format(),
            block_size: INKLING2_PAGED_BLOCK_SIZE,
            max_model_len: model_cap.clamp(1, INKLING2_DEFAULT_MAX_MODEL_LEN),
            max_chunk: default_inkling2_paged_prefill_max_chunk(),
            max_concurrent_sequences: INKLING2_DEFAULT_MAX_CONCURRENT_SEQS,
            gpu_memory_mb: None,
        }
    }

    pub fn with_kv_format(mut self, kv_format: KvFormat) -> Self {
        self.kv_format = kv_format;
        self
    }

    pub fn with_block_size(mut self, block_size: u32) -> Self {
        self.block_size = block_size;
        self
    }

    pub fn with_max_model_len(mut self, max_model_len: u32) -> Self {
        self.max_model_len = max_model_len;
        self
    }

    pub fn with_max_chunk(mut self, max_chunk: u32) -> Self {
        self.max_chunk = max_chunk;
        self
    }

    pub fn with_max_concurrent_sequences(mut self, max_concurrent_sequences: u32) -> Self {
        self.max_concurrent_sequences = max_concurrent_sequences.max(1);
        self
    }

    pub fn with_gpu_memory_mb(mut self, gpu_memory_mb: u32) -> Self {
        self.gpu_memory_mb = Some(gpu_memory_mb);
        self
    }
}

/// Convert [`KvFormat`] to [`KVCacheDType`] for model-independent KV grouping specs.
pub fn kv_format_to_spec_dtype(kv_format: KvFormat) -> KVCacheDType {
    match kv_format {
        KvFormat::Int8 => KVCacheDType::Int8,
        KvFormat::Bf16 | KvFormat::Nvfp4 | KvFormat::Fp8 => KVCacheDType::BFloat16,
    }
}

/// Convert [`KvFormat`] to [`MetalDtype`], [`PageLayout`], and [`Inkling2KvDtype`].
pub fn kv_format_metal_layout(kv_format: KvFormat) -> (MetalDtype, PageLayout, Inkling2KvDtype) {
    match kv_format {
        KvFormat::Int8 => (
            MetalDtype::Int8,
            PageLayout {
                keys_token_major: true,
                ..PageLayout::default()
            },
            Inkling2KvDtype::Int8,
        ),
        KvFormat::Bf16 | KvFormat::Nvfp4 | KvFormat::Fp8 => (
            MetalDtype::BFloat16,
            PageLayout::default(),
            Inkling2KvDtype::Bf16,
        ),
    }
}

/// Build per-visit [`LayerKVCacheSpec`]s for all logical visits (`0..config.num_layer_visits()`).
pub fn compute_visit_kv_cache_specs(
    config: &Inkling2Config,
    block_size: u32,
    kv_format: KvFormat,
) -> std::result::Result<Vec<LayerKVCacheSpec>, String> {
    if block_size == 0 {
        return Err("Inkling2 KV cache block_size must be > 0".to_string());
    }
    if kv_format == KvFormat::Int8 && block_size != 32 {
        return Err(format!(
            "Inkling2 INT8 KTM KV cache requires block_size=32, got {block_size}"
        ));
    }
    if kv_format == KvFormat::Bf16 && !matches!(block_size, 16 | 32) {
        return Err(format!(
            "Inkling2 BF16 KV cache requires block_size in {{16, 32}}, got {block_size}"
        ));
    }
    let num_kv_heads = u32::try_from(config.num_key_value_heads)
        .map_err(|_| format!("invalid num_key_value_heads={}", config.num_key_value_heads))?;
    let head_size = u32::try_from(config.head_dim)
        .map_err(|_| format!("invalid head_dim={}", config.head_dim))?;
    let sliding_window = u32::try_from(config.sliding_window)
        .map_err(|_| format!("invalid sliding_window={}", config.sliding_window))?;
    let layout = KVCachePhysicalLayout::new(
        block_size,
        num_kv_heads,
        head_size,
        kv_format_to_spec_dtype(kv_format),
    );

    let visits = config.visits();
    let mut specs = Vec::with_capacity(visits.len());
    for v in visits {
        let spec = if v.is_local {
            LayerKVCacheSpec::sliding_window(v.visit_idx, sliding_window, layout)
        } else {
            LayerKVCacheSpec::full(v.visit_idx, layout)
        };
        specs.push(spec);
    }
    Ok(specs)
}

/// Group all visit specs into deterministic physical KV cache groups:
/// - Group 0: `AttentionKind::Full` (8 global visits: `5, 11, 17, 23, 29, 35, 41, 47`)
/// - Group 1: `AttentionKind::SlidingWindow { sliding_window: 1024 }` (40 SWA visits)
pub fn compute_visit_kv_cache_groups(
    config: &Inkling2Config,
    block_size: u32,
    kv_format: KvFormat,
    max_model_len: u32,
    max_chunk: u32,
) -> std::result::Result<(Vec<LayerKVCacheSpec>, Vec<KVCacheGroup>), String> {
    let specs = compute_visit_kv_cache_specs(config, block_size, kv_format)?;
    let groups = group_layer_kv_cache_specs(&specs, max_model_len, max_chunk)
        .map_err(|e| format!("Inkling2 KV cache grouping failed: {e}"))?;
    Ok((specs, groups))
}

/// Hybrid grouped block-paged KV cache coordinator for Inkling-2-Mini (8 Global + 40 SWA visits).
///
/// Thin wrapper over [`HybridKVCacheCoordinator`] carrying Inkling2's KV format/dtype/block
/// metadata and strict-extension continuation semantics (`prompt.len() > live.len()`).
/// Implements [`SpecPagedCache`] by delegating to [`PruneOnlySpecPagedCache`] so Phase 5
/// DSpark verify/commit/rollback stays atomic across both the Global and SWA cache groups.
pub struct Inkling2KVCacheCoordinator {
    inner: HybridKVCacheCoordinator,
    kv_format: KvFormat,
    kv_dtype: Inkling2KvDtype,
    block_size: u32,
}

impl Inkling2KVCacheCoordinator {
    /// Construct a new coordinator with physical Metal pools sized for `config` and `paged_cfg`.
    pub fn new_for_config(config: &Inkling2Config, paged_cfg: Inkling2PagedConfig) -> Result<Self> {
        Self::new_for_config_with_recency(config, paged_cfg, Arc::new(CacheRecency::new()))
    }

    /// Construct a new coordinator sharing `cache_recency` with Group 0's `BlockAllocator`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new_for_config_with_recency(
        config: &Inkling2Config,
        paged_cfg: Inkling2PagedConfig,
        cache_recency: Arc<CacheRecency>,
    ) -> Result<Self> {
        Self::new_for_config_with_recency_inner(config, paged_cfg, cache_recency)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new_for_config_with_recency(
        config: &Inkling2Config,
        paged_cfg: Inkling2PagedConfig,
        cache_recency: Arc<CacheRecency>,
    ) -> Result<Self> {
        Self::new_for_config_with_recency_inner(config, paged_cfg, cache_recency)
    }

    fn new_for_config_with_recency_inner(
        config: &Inkling2Config,
        paged_cfg: Inkling2PagedConfig,
        cache_recency: Arc<CacheRecency>,
    ) -> Result<Self> {
        let block_size = paged_cfg.block_size;
        let max_model_len = paged_cfg.max_model_len.max(1);
        let max_chunk = paged_cfg.max_chunk.max(1);
        let (specs, groups) = compute_visit_kv_cache_groups(
            config,
            block_size,
            paged_cfg.kv_format,
            max_model_len,
            max_chunk,
        )
        .map_err(Error::from_reason)?;

        let (metal_dtype, page_layout, kv_dtype) = kv_format_metal_layout(paged_cfg.kv_format);

        // Compute exact per-block byte cost for each group (including INT8 scale planes).
        let mut group_bytes_per_block = Vec::with_capacity(groups.len());
        for group in &groups {
            let num_layers = u32::try_from(group.physical_layer_indices.len())
                .map_err(|_| Error::from_reason("Inkling2 KV group layer count overflows u32"))?;
            let bpb = mlx_paged_attn::profile::bytes_per_block(
                num_layers,
                group.physical_layout.num_kv_heads,
                group.physical_layout.head_size,
                block_size,
                metal_dtype,
            )
            .map_err(|e| Error::from_reason(format!("Inkling2 bytes_per_block failed: {e}")))?;
            group_bytes_per_block.push(bpb);
        }

        // Minimum blocks needed for one full-context sequence + reserved null block on SWA.
        let one_seq_bytes =
            groups
                .iter()
                .zip(&group_bytes_per_block)
                .fold(0u64, |acc, (group, &bpb)| {
                    let extra_null = u64::from(matches!(
                        group.attention_kind,
                        AttentionKind::SlidingWindow { .. }
                    ));
                    let blocks = u64::from(group.max_admission_blocks).saturating_add(extra_null);
                    acc.saturating_add(blocks.saturating_mul(bpb))
                });

        let required_bytes_for_width = |width: u32| -> u64 {
            groups
                .iter()
                .zip(&group_bytes_per_block)
                .fold(0u64, |acc, (group, &bpb)| {
                    let blocks = group_reserved_blocks(
                        group.attention_kind,
                        group.max_admission_blocks,
                        width,
                        block_size,
                    );
                    acc.saturating_add(u64::from(blocks).saturating_mul(bpb))
                })
        };

        let mut max_concurrent_sequences = paged_cfg.max_concurrent_sequences.clamp(1, 32);
        let memory_bytes = if let Some(mb) = paged_cfg.gpu_memory_mb {
            let bytes = u64::from(mb).saturating_mul(BYTES_PER_MIB);
            if bytes < one_seq_bytes {
                return Err(Error::from_reason(format!(
                    "Inkling2 KV cache: gpu_memory_mb={mb} is smaller than one sequence's \
                     coordinated Global+SWA requirement ({} MiB)",
                    one_seq_bytes.div_ceil(BYTES_PER_MIB)
                )));
            }
            bytes
        } else {
            required_bytes_for_width(max_concurrent_sequences).max(one_seq_bytes)
        };

        while max_concurrent_sequences > 1
            && required_bytes_for_width(max_concurrent_sequences) > memory_bytes
        {
            max_concurrent_sequences -= 1;
        }
        let reserved_bytes = required_bytes_for_width(max_concurrent_sequences);
        let mut unassigned_bytes = memory_bytes.saturating_sub(reserved_bytes);

        let mut adapters = Vec::with_capacity(groups.len());
        for (group, &bpb) in groups.iter().zip(&group_bytes_per_block) {
            let mut desired_blocks = group_reserved_blocks(
                group.attention_kind,
                group.max_admission_blocks,
                max_concurrent_sequences,
                block_size,
            );
            if matches!(group.attention_kind, AttentionKind::Full) && bpb > 0 {
                let extra = u32::try_from(unassigned_bytes / bpb).unwrap_or(u32::MAX);
                desired_blocks = desired_blocks.saturating_add(extra);
                unassigned_bytes =
                    unassigned_bytes.saturating_sub(u64::from(extra).saturating_mul(bpb));
            }
            let group_memory_mb = bpb
                .saturating_mul(u64::from(desired_blocks))
                .div_ceil(BYTES_PER_MIB)
                .max(MIN_POOL_MEMORY_MB);
            let group_memory_mb = u32::try_from(group_memory_mb).unwrap_or(u32::MAX);
            let num_layers = u32::try_from(group.physical_layer_indices.len())
                .map_err(|_| Error::from_reason("Inkling2 KV group layer count overflows u32"))?;
            let pa_config = PagedAttentionConfig {
                block_size,
                gpu_memory_mb: group_memory_mb,
                head_size: group.physical_layout.head_size,
                num_kv_heads: group.physical_layout.num_kv_heads,
                num_layers,
                max_seq_len: Some(max_model_len),
                max_batch_size: Some(max_concurrent_sequences),
            };
            let allocator =
                match group.attention_kind {
                    AttentionKind::Full => Arc::new(Mutex::new(BlockAllocator::with_recency(
                        desired_blocks,
                        desired_blocks,
                        block_size,
                        Arc::clone(&cache_recency),
                    ))),
                    AttentionKind::SlidingWindow { .. } => Arc::new(Mutex::new(
                        BlockAllocator::new(desired_blocks, desired_blocks, block_size),
                    )),
                };
            let pool = LayerKVPool::new_with_layout(
                pa_config,
                desired_blocks,
                desired_blocks,
                metal_dtype,
                page_layout,
            )
            .map_err(|e| {
                Error::from_reason(format!(
                    "Failed to construct Inkling2 KV group {} pool: {e}",
                    group.group_id
                ))
            })?;
            // Every Inkling2 paged attention reader strictly clamps reads to `seq_lens` and
            // `sliding_window`, and null sentinel block 0 is zero-initialized at plane creation.
            pool.set_zero_on_vmm_grow(false);
            let adapter = match group.attention_kind {
                AttentionKind::Full => {
                    PagedKVCacheAdapter::new(allocator, Arc::new(pool), block_size)
                }
                AttentionKind::SlidingWindow { sliding_window } => {
                    PagedKVCacheAdapter::new_sliding(
                        allocator,
                        Arc::new(pool),
                        block_size,
                        sliding_window,
                        max_model_len,
                    )
                }
            }
            .map_err(|e| {
                Error::from_reason(format!(
                    "Failed to construct Inkling2 KV group {} adapter: {e}",
                    group.group_id
                ))
            })?;
            adapters.push(adapter);
        }

        Self::from_adapters(
            &specs,
            groups,
            adapters,
            paged_cfg.kv_format,
            kv_dtype,
            block_size,
            max_concurrent_sequences,
        )
        .map_err(Error::from_reason)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    #[doc(hidden)]
    pub fn new_extent_grown_for_test(
        config: &Inkling2Config,
        kv_format: KvFormat,
        block_size: u32,
        max_model_len: u32,
        max_chunk: u32,
        max_concurrent_sequences: u32,
        full_initial_blocks: u32,
        full_max_blocks: u32,
        full_extent_blocks: u32,
        cache_recency: Arc<CacheRecency>,
    ) -> Result<Self> {
        let (specs, groups) =
            compute_visit_kv_cache_groups(config, block_size, kv_format, max_model_len, max_chunk)
                .map_err(Error::from_reason)?;
        let (metal_dtype, page_layout, kv_dtype) = kv_format_metal_layout(kv_format);
        let mut adapters = Vec::with_capacity(groups.len());
        for group in &groups {
            let (initial_blocks, max_blocks) = match group.attention_kind {
                AttentionKind::Full => (full_initial_blocks, full_max_blocks),
                AttentionKind::SlidingWindow { .. } => {
                    let b = group_reserved_blocks(
                        group.attention_kind,
                        group.max_admission_blocks,
                        max_concurrent_sequences,
                        block_size,
                    );
                    (b, b)
                }
            };
            let num_layers = u32::try_from(group.physical_layer_indices.len())
                .map_err(|_| Error::from_reason("Inkling2 KV group layer count overflows u32"))?;
            let pa_config = PagedAttentionConfig {
                block_size,
                gpu_memory_mb: MIN_POOL_MEMORY_MB as u32,
                head_size: group.physical_layout.head_size,
                num_kv_heads: group.physical_layout.num_kv_heads,
                num_layers,
                max_seq_len: Some(max_model_len),
                max_batch_size: Some(max_concurrent_sequences),
            };
            let allocator =
                match group.attention_kind {
                    AttentionKind::Full => Arc::new(Mutex::new(BlockAllocator::with_recency(
                        initial_blocks,
                        max_blocks,
                        block_size,
                        Arc::clone(&cache_recency),
                    ))),
                    AttentionKind::SlidingWindow { .. } => Arc::new(Mutex::new(
                        BlockAllocator::new(initial_blocks, max_blocks, block_size),
                    )),
                };
            let pool = LayerKVPool::new_with_layout(
                pa_config,
                initial_blocks,
                max_blocks,
                metal_dtype,
                page_layout,
            )
            .map_err(Error::from_reason)?;
            pool.set_zero_on_vmm_grow(false);
            let mut adapter = match group.attention_kind {
                AttentionKind::Full => {
                    PagedKVCacheAdapter::new(allocator, Arc::new(pool), block_size)
                }
                AttentionKind::SlidingWindow { sliding_window } => {
                    PagedKVCacheAdapter::new_sliding(
                        allocator,
                        Arc::new(pool),
                        block_size,
                        sliding_window,
                        max_model_len,
                    )
                }
            }
            .map_err(Error::from_reason)?;
            if matches!(group.attention_kind, AttentionKind::Full) && initial_blocks < max_blocks {
                adapter.set_extent_growth(full_extent_blocks.max(1));
            }
            adapters.push(adapter);
        }
        Self::from_adapters(
            &specs,
            groups,
            adapters,
            kv_format,
            kv_dtype,
            block_size,
            max_concurrent_sequences,
        )
        .map_err(Error::from_reason)
    }

    /// Construct a new coordinator sized from a unified [`Inkling2PoolPlan`], registering
    /// the Global extent-grown pool with [`Governor`] (`load_pool`), sharing `cache_recency`
    /// with Group 0's `BlockAllocator`, configuring extent growth + memory ceiling + activations,
    /// and holding both Group 0 and Group 1 Metal pools resident (`PoolResidency`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new_with_memory_plan(
        config: &Inkling2Config,
        plan: &Inkling2PoolPlan,
        model_id: u64,
        governor: &'static Governor,
        cache_recency: Arc<CacheRecency>,
        activations: Activations,
    ) -> Result<(ModelGuard<'static>, Self)> {
        Self::new_with_memory_plan_inner(
            config,
            plan,
            model_id,
            governor,
            cache_recency,
            activations,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new_with_memory_plan(
        config: &Inkling2Config,
        plan: &Inkling2PoolPlan,
        model_id: u64,
        governor: &'static Governor,
        cache_recency: Arc<CacheRecency>,
        activations: Activations,
    ) -> Result<(ModelGuard<'static>, Self)> {
        Self::new_with_memory_plan_inner(
            config,
            plan,
            model_id,
            governor,
            cache_recency,
            activations,
        )
    }

    fn new_with_memory_plan_inner(
        config: &Inkling2Config,
        plan: &Inkling2PoolPlan,
        model_id: u64,
        governor: &'static Governor,
        cache_recency: Arc<CacheRecency>,
        activations: Activations,
    ) -> Result<(ModelGuard<'static>, Self)> {
        let block_size = plan.block_size;
        let max_model_len = plan.effective_window_tokens.max(block_size);
        let max_chunk = plan.max_chunk.max(1);
        let (specs, groups) = compute_visit_kv_cache_groups(
            config,
            block_size,
            plan.kv_format,
            max_model_len,
            max_chunk,
        )
        .map_err(Error::from_reason)?;

        let (metal_dtype, page_layout, kv_dtype) = kv_format_metal_layout(plan.kv_format);
        let registration = ModelRegistration {
            model_id,
            hard_budget: plan.memory_plan.hard_budget_bytes,
            untracked: plan.memory_plan.untracked_reserve_bytes(),
            page_bytes: plan.global_bytes_per_block,
        };
        let ceiling_bytes = plan.memory_plan.ceiling_bytes();

        let global_runway_blocks = plan.global_runway_blocks.min(plan.global_max_blocks).max(1);
        let target_global_initial = plan
            .global_initial_blocks
            .max(global_runway_blocks)
            .min(plan.global_max_blocks)
            .max(1);
        let swa_runway_blocks = if plan.swa_max_blocks == 0 {
            0
        } else {
            plan.swa_runway_blocks.min(plan.swa_max_blocks).max(1)
        };
        let target_swa_initial = if plan.swa_max_blocks == 0 {
            0
        } else {
            plan.swa_initial_blocks
                .max(swa_runway_blocks)
                .min(plan.swa_max_blocks)
                .max(1)
        };

        let build_for_initial =
            |global_initial_blocks: u32,
             swa_initial_blocks: u32|
             -> std::result::Result<(ModelGuard<'static>, Self), String> {
                // Compute each group's pool config up front so the governor admission
                // reserves the actual projected physical bytes (including CUDA VMM
                // per-plane granularity rounding on growable pools) rather than logical
                // bytes alone.
                let mut group_configs = Vec::with_capacity(groups.len());
                let mut runway_bytes = 0u64;
                for group in &groups {
                    let num_layers = u32::try_from(group.physical_layer_indices.len())
                        .map_err(|_| "Inkling2 KV group layer count overflows u32".to_string())?;
                    let (initial_blocks, runway_blocks, max_blocks, bpb, extent_blocks) =
                        match group.attention_kind {
                            AttentionKind::Full => (
                                global_initial_blocks
                                    .max(global_runway_blocks)
                                    .min(plan.global_max_blocks)
                                    .max(1),
                                global_runway_blocks,
                                plan.global_max_blocks,
                                plan.global_bytes_per_block,
                                plan.global_extent_blocks,
                            ),
                            AttentionKind::SlidingWindow { .. } => (
                                swa_initial_blocks
                                    .max(swa_runway_blocks)
                                    .min(plan.swa_max_blocks),
                                swa_runway_blocks,
                                plan.swa_max_blocks,
                                plan.swa_bytes_per_block,
                                plan.swa_extent_blocks,
                            ),
                        };
                    let group_memory_mb = bpb
                        .saturating_mul(u64::from(max_blocks))
                        .div_ceil(BYTES_PER_MIB)
                        .max(MIN_POOL_MEMORY_MB);
                    let group_memory_mb = u32::try_from(group_memory_mb).unwrap_or(u32::MAX);
                    let pa_config = PagedAttentionConfig {
                        block_size,
                        gpu_memory_mb: group_memory_mb,
                        head_size: group.physical_layout.head_size,
                        num_kv_heads: group.physical_layout.num_kv_heads,
                        num_layers,
                        max_seq_len: Some(max_model_len),
                        max_batch_size: Some(plan.lanes.max(1)),
                    };
                    let group_runway_bytes =
                        LayerKVPool::projected_initial_resident_bytes_with_layout(
                            &pa_config,
                            initial_blocks,
                            max_blocks,
                            metal_dtype,
                            page_layout,
                        )
                        .unwrap_or_else(|_| u64::from(initial_blocks).saturating_mul(bpb));
                    runway_bytes = runway_bytes.saturating_add(group_runway_bytes);
                    group_configs.push((
                        pa_config,
                        initial_blocks,
                        runway_blocks,
                        max_blocks,
                        bpb,
                        extent_blocks,
                    ));
                }
                let recency_clone = Arc::clone(&cache_recency);
                governor.load_pool(registration, runway_bytes, || {
                    let mut adapters = Vec::with_capacity(groups.len());
                    for (
                        group,
                        (pa_config, initial_blocks, runway_blocks, max_blocks, bpb, extent_blocks),
                    ) in groups.iter().zip(group_configs)
                    {
                        let allocator = match group.attention_kind {
                            AttentionKind::Full => {
                                Arc::new(Mutex::new(BlockAllocator::with_recency(
                                    initial_blocks,
                                    max_blocks,
                                    block_size,
                                    Arc::clone(&recency_clone),
                                )))
                            }
                            AttentionKind::SlidingWindow { .. } => Arc::new(Mutex::new(
                                BlockAllocator::new(initial_blocks, max_blocks, block_size),
                            )),
                        };
                        let pool = LayerKVPool::new_with_layout(
                            pa_config,
                            initial_blocks,
                            max_blocks,
                            metal_dtype,
                            page_layout,
                        )
                        .map_err(|e| {
                            format!(
                                "Failed to construct Inkling2 KV group {} pool: {e}",
                                group.group_id
                            )
                        })?;
                        // Every Inkling2 paged attention reader strictly clamps reads to `seq_lens`
                        // and `sliding_window`, and null sentinel block 0 is zero-initialized at plane
                        // creation; skip redundant VMM grow memset & alloc-stream sync on both groups.
                        pool.set_zero_on_vmm_grow(false);
                        let mut adapter = match group.attention_kind {
                            AttentionKind::Full => {
                                PagedKVCacheAdapter::new(allocator, Arc::new(pool), block_size)
                            }
                            AttentionKind::SlidingWindow { sliding_window } => {
                                PagedKVCacheAdapter::new_sliding(
                                    allocator,
                                    Arc::new(pool),
                                    block_size,
                                    sliding_window,
                                    max_model_len,
                                )
                            }
                        }
                        .map_err(|e| {
                            format!(
                                "Failed to construct Inkling2 KV group {} adapter: {e}",
                                group.group_id
                            )
                        })?;
                        adapter.set_admission(Arc::new(governor));
                        if runway_blocks < max_blocks {
                            match group.attention_kind {
                                AttentionKind::Full => {
                                    let extent = extent_blocks.max(1);
                                    let max_step = effective_vmm_growth_max_step_blocks(
                                        extent,
                                        max_blocks,
                                        bpb,
                                        adapter.layer_kv_pool().is_zero_copy_resizable(),
                                        cfg!(target_os = "windows"),
                                    );
                                    adapter.set_extent_growth_geometric(extent, max_step);
                                    adapter.set_extent_runway_blocks(
                                        runway_blocks.min(initial_blocks),
                                    );
                                }
                                AttentionKind::SlidingWindow { .. } => {
                                    adapter.set_extent_growth(extent_blocks.max(1));
                                    adapter.set_extent_runway_blocks(
                                        runway_blocks.min(initial_blocks),
                                    );
                                }
                            }
                        }
                        adapter.set_memory_ceiling(ceiling_bytes);
                        adapter.set_activations(activations);
                        adapters.push(adapter);
                    }

                    Self::from_adapters(
                        &specs,
                        groups.clone(),
                        adapters,
                        plan.kv_format,
                        kv_dtype,
                        block_size,
                        plan.lanes.max(1),
                    )
                })
            };

        let (guard, mut coordinator) =
            match build_for_initial(target_global_initial, target_swa_initial) {
                Ok(loaded) => loaded,
                Err(first_err)
                    if target_global_initial > global_runway_blocks
                        || target_swa_initial > swa_runway_blocks =>
                {
                    tracing::warn!(
                        target_global_initial,
                        global_runway_blocks,
                        target_swa_initial,
                        swa_runway_blocks,
                        error = %first_err,
                        "Inkling2 upfront KV pool allocation fell back to compact runways"
                    );
                    build_for_initial(global_runway_blocks, swa_runway_blocks)
                        .map_err(Error::from_reason)?
                }
                Err(err) => return Err(Error::from_reason(err)),
            };

        coordinator.hold_resident_all()?;
        Ok((guard, coordinator))
    }

    /// Hold every KV group's Metal pool resident under the global residency clock (`--idle-release`).
    pub fn hold_resident_all(&mut self) -> Result<()> {
        self.inner.hold_resident_all().map_err(Error::from_reason)
    }

    /// Host-transfer `(key_blob, value_blob)` byte lengths of one SWA block in one layer.
    pub fn sliding_block_blob_bytes(&self) -> std::result::Result<Option<(u64, u64)>, String> {
        self.inner.sliding_block_blob_bytes()
    }

    /// Read raw physical SWA blocks covering the live window ending at block-aligned `boundary`.
    pub fn read_sliding_raw_blocks_for(
        &self,
        seq_id: u32,
        boundary: u32,
    ) -> std::result::Result<Vec<Vec<(Vec<u8>, Vec<u8>)>>, String> {
        self.inner.read_sliding_raw_blocks_for(seq_id, boundary)
    }

    /// Restore raw physical SWA blocks into Group 1 at block-aligned `boundary`.
    pub fn restore_sliding_raw_blocks_for(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        boundary: u32,
        raw_blocks: &[Vec<(Vec<u8>, Vec<u8>)>],
    ) -> std::result::Result<(), String> {
        self.inner
            .restore_sliding_raw_blocks_for(seq_id, prompt_tokens, boundary, raw_blocks)
    }

    /// Read raw physical SWA blocks covering the live window ending at block-aligned `boundary`
    /// into one contiguous flat buffer (`live_blocks * num_layers * (key_blob + value_blob)`).
    pub fn read_sliding_raw_blocks_flat_for(
        &self,
        seq_id: u32,
        boundary: u32,
    ) -> std::result::Result<Vec<u8>, String> {
        self.inner
            .read_sliding_raw_blocks_flat_for(seq_id, boundary)
    }

    /// Restore raw physical SWA blocks from a contiguous flat buffer into Group 1 at block-aligned
    /// `boundary`.
    pub fn restore_sliding_raw_blocks_flat_for(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        boundary: u32,
        flat_bytes: &[u8],
    ) -> std::result::Result<(), String> {
        self.inner
            .restore_sliding_raw_blocks_flat_for(seq_id, prompt_tokens, boundary, flat_bytes)
    }

    /// Register Group 0 (8 Global visits) committed blocks up to `boundary` in the prefix cache.
    pub fn register_full_committed_blocks(
        &mut self,
        seq_id: u32,
        boundary: u32,
        cache_salt: u64,
    ) -> std::result::Result<(), String> {
        self.register_full_committed_blocks_with_extra_keys(seq_id, boundary, &[], cache_salt)
    }

    /// Register Group 0 (8 Global visits) committed blocks up to `boundary` in the prefix cache
    /// with per-block `extra_keys_per_block` (blocks past the slice carry no extra keys).
    pub fn register_full_committed_blocks_with_extra_keys(
        &mut self,
        seq_id: u32,
        boundary: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> std::result::Result<(), String> {
        let full = self.inner.full_adapter_mut();
        full.activate_request(seq_id)?;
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
    }

    /// Register Group 0 full blocks for reuse during preemption/finalization.
    pub fn register_full_blocks_for_reuse_for(
        &mut self,
        seq_id: u32,
        cache_salt: u64,
        capture_cold: bool,
    ) -> std::result::Result<u32, String> {
        self.register_full_blocks_for_reuse_for_with_extra_keys(
            seq_id,
            &[],
            cache_salt,
            capture_cold,
        )
    }

    /// Register Group 0 full blocks for reuse during preemption/finalization with per-block
    /// `extra_keys_per_block` (blocks past the slice carry no extra keys).
    pub fn register_full_blocks_for_reuse_for_with_extra_keys(
        &mut self,
        seq_id: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        capture_cold: bool,
    ) -> std::result::Result<u32, String> {
        let full = self.inner.full_adapter_mut();
        if extra_keys_per_block.iter().all(Vec::is_empty) {
            return full.register_full_blocks_for_reuse_for(seq_id, &[], cache_salt, capture_cold);
        }
        full.activate_request(seq_id)?;
        let num_tokens = full.request_tokens().len();
        let bs = full.block_size().max(1) as usize;
        let num_blocks = num_tokens / bs;
        if num_blocks == 0 {
            return Ok(0);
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
        if capture_cold {
            full.register_full_blocks_for_reuse_per_block(keys, cache_salt)
        } else {
            full.register_committed_blocks(num_blocks * bs, keys, cache_salt)?;
            Ok(num_blocks as u32)
        }
    }

    /// Update Group 0's pinned state-mark block hashes (blocks referenced by StateStore entries).
    pub fn set_full_state_marks(&self, hashes: impl IntoIterator<Item = u64>) {
        self.inner.full_adapter().set_state_marks(hashes);
    }

    /// Install a `ColdTierContext` (`ColdContextBacking::StateOnly`) on Group 0.
    pub fn set_full_cold_tier(&mut self, context: ColdTierContext) {
        self.inner.full_adapter_mut().set_cold_tier(context);
    }

    /// Remove and return Group 0's `ColdTierContext` (if any).
    pub fn take_full_cold_tier(&mut self) -> Option<ColdTierContext> {
        self.inner.full_adapter_mut().take_cold_tier()
    }

    fn from_adapters(
        specs: &[LayerKVCacheSpec],
        groups: Vec<KVCacheGroup>,
        adapters: Vec<PagedKVCacheAdapter>,
        kv_format: KvFormat,
        kv_dtype: Inkling2KvDtype,
        block_size: u32,
        max_concurrent_sequences: u32,
    ) -> std::result::Result<Self, String> {
        let inner =
            HybridKVCacheCoordinator::new(specs, groups, adapters, max_concurrent_sequences)?;
        Ok(Self {
            inner,
            kv_format,
            kv_dtype,
            block_size,
        })
    }

    pub fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    pub fn kv_dtype(&self) -> Inkling2KvDtype {
        self.kv_dtype
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    pub fn max_concurrent_sequences(&self) -> u32 {
        self.inner.max_concurrent_sequences()
    }

    pub fn groups(&self) -> &[KVCacheGroup] {
        self.inner.groups()
    }

    pub fn routes(&self) -> &[LayerKVCacheRoute] {
        self.inner.routes()
    }

    pub fn route_for_visit(&self, visit_idx: usize) -> Option<&LayerKVCacheRoute> {
        self.inner.route_for_layer(visit_idx)
    }

    pub fn full_group_id(&self) -> usize {
        self.inner.full_group_id()
    }

    pub fn sliding_group_id(&self) -> Option<usize> {
        self.inner.sliding_group_id()
    }

    pub fn full_adapter(&self) -> &PagedKVCacheAdapter {
        self.inner.full_adapter()
    }

    pub fn full_adapter_mut(&mut self) -> &mut PagedKVCacheAdapter {
        self.inner.full_adapter_mut()
    }

    pub fn sliding_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        self.inner.sliding_adapter()
    }

    pub fn sliding_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        self.inner.sliding_adapter_mut()
    }

    pub fn adapter(&self, group_id: usize) -> std::result::Result<&PagedKVCacheAdapter, String> {
        self.inner.adapter(group_id)
    }

    pub fn adapter_mut(
        &mut self,
        group_id: usize,
    ) -> std::result::Result<&mut PagedKVCacheAdapter, String> {
        self.inner.adapter_mut(group_id)
    }

    pub fn sliding_capacity_summary(&self) -> (usize, u32, u32) {
        self.inner.sliding_capacity_summary()
    }

    pub fn pool_allocated_bytes(&self) -> std::result::Result<u64, String> {
        self.inner.pool_allocated_bytes()
    }

    /// Reset `seq_id` cleanly across every KV group and begin a fresh empty request.
    pub fn reset_scheduled_request(&mut self, seq_id: u32) -> std::result::Result<(), String> {
        self.inner.reset_scheduled_request(seq_id)
    }

    pub fn activate_request_all(&mut self, seq_id: u32) -> std::result::Result<(), String> {
        self.inner.activate_request_all(seq_id)
    }

    /// Strict continuation check (`prompt_tokens.len() > live.len()`), requiring at least
    /// one new suffix token past the cached prefix.
    pub fn can_continue_all(&self, seq_id: u32, prompt_tokens: &[u32]) -> bool {
        self.inner.can_continue_strict_all(seq_id, prompt_tokens)
    }

    pub fn is_live_all(&self, seq_id: u32) -> bool {
        self.inner.is_live_all(seq_id)
    }

    pub fn request_token_count_all(&self, seq_id: u32) -> std::result::Result<u32, String> {
        self.inner.request_token_count_all(seq_id)
    }

    pub fn continue_turn_all(
        &mut self,
        seq_id: u32,
        prompt_tokens: &[u32],
        total_budget: u32,
    ) -> std::result::Result<u32, String> {
        self.inner
            .continue_turn_all(seq_id, prompt_tokens, total_budget)
    }

    pub fn check_wave_fits_all(&self, rows: &[(u32, u32)]) -> std::result::Result<(), String> {
        self.inner.check_wave_fits_all(rows)
    }

    /// Atomically record `tokens` across every KV group, rolling back earlier groups on error.
    pub fn record_tokens_all(
        &mut self,
        seq_id: u32,
        tokens: &[u32],
    ) -> std::result::Result<(), String> {
        self.inner.record_tokens_all(seq_id, tokens)
    }

    /// Patch the trailing `tokens.len()` placeholder (`u32::MAX`) entries across every KV group
    /// with their real verified token IDs (used when `verify_device` books KV slots before
    /// device-resident draft IDs are materialized on the host).
    pub fn patch_last_recorded_tokens_all(
        &mut self,
        seq_id: u32,
        tokens: &[u32],
    ) -> std::result::Result<(), String> {
        self.inner.patch_last_recorded_tokens_all(seq_id, tokens)
    }

    /// Compact accepted speculative verify-tree KV slots `[anchor + accepted_rows[d]] -> [anchor + d]`
    /// in-place across both Global (Group 0) and SWA (Group 1) pools.
    pub fn compact_kv_path_all(
        &mut self,
        seq_id: u32,
        anchor: u32,
        accepted_rows: &[usize],
    ) -> std::result::Result<(), String> {
        self.inner
            .compact_kv_path_all(seq_id, anchor, accepted_rows)
    }

    /// Compact accepted speculative verify-tree KV slots across multiple distinct sequences in
    /// ONE batched GPU launch per KV group (Global + SWA).
    pub fn compact_kv_paths_batch_all(
        &mut self,
        lanes: &[(u32, u32, &[usize])],
    ) -> std::result::Result<(), String> {
        self.inner.compact_kv_paths_batch_all(lanes)
    }

    /// Compact the trailing `tree_len` recorded token IDs along `accepted_rows` across both KV
    /// groups without truncating (call immediately before `commit_cycle`).
    pub fn compact_recorded_tree_tokens_all(
        &mut self,
        seq_id: u32,
        tree_len: usize,
        accepted_rows: &[usize],
    ) -> std::result::Result<(), String> {
        self.inner
            .compact_recorded_tree_tokens_all(seq_id, tree_len, accepted_rows)
    }

    /// Reserve speculative lookahead rows atomically across every KV group (all or none).
    pub fn reserve_rows_all(&mut self, seq_id: u32, rows: u32) -> std::result::Result<u32, String> {
        self.inner.reserve_rows_all(seq_id, rows)
    }

    pub fn eval_pending_pool_writes_all(&mut self) -> std::result::Result<(), String> {
        self.inner.eval_pending_pool_writes_all()
    }

    pub(crate) fn snapshot_pending_pool_writes_all(
        &self,
    ) -> Vec<(
        usize,
        crate::transformer::paged_kv_cache_adapter::PendingPoolWritesSnapshot,
    )> {
        self.inner.snapshot_pending_pool_writes_all()
    }

    pub(crate) fn restore_pending_pool_writes_all(
        &mut self,
        snapshots: Vec<(
            usize,
            crate::transformer::paged_kv_cache_adapter::PendingPoolWritesSnapshot,
        )>,
    ) {
        self.inner.restore_pending_pool_writes_all(snapshots);
    }

    /// Prune expired SWA blocks beyond `sliding_window = 1024` (replaces with null sentinel while
    /// keeping absolute logical positions intact for `tau(p)` and `rel_bias`).
    pub fn prune_sliding_all(&mut self, seq_id: u32) -> std::result::Result<u32, String> {
        self.inner.prune_sliding_all(seq_id)
    }

    /// Committed-frontier SWA prune: never retires any block that a speculative rollback may
    /// rewind back into.
    pub fn prune_sliding_all_committed(
        &mut self,
        seq_id: u32,
        committed_tokens: u32,
    ) -> std::result::Result<u32, String> {
        self.inner
            .prune_sliding_all_committed(seq_id, committed_tokens)
    }

    pub fn rollback_last_tokens_all(
        &mut self,
        seq_id: u32,
        token_count: u32,
    ) -> std::result::Result<(), String> {
        self.inner.rollback_last_tokens_all(seq_id, token_count)
    }

    pub fn finalize_keep_live_all(
        &mut self,
        seq_id: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> std::result::Result<(), String> {
        self.inner
            .finalize_keep_live_all(seq_id, extra_keys_per_block, cache_salt)
    }

    pub fn release_request_all(&mut self, seq_id: u32) -> std::result::Result<u32, String> {
        self.inner.release_request_all(seq_id)
    }

    pub fn release_all_and_purge(&mut self) -> std::result::Result<u32, String> {
        self.inner.release_all_and_purge()
    }

    /// Test helper: simulate hot-RAM eviction under memory pressure (releasing live requests and
    /// purging hot prefix blocks WITHOUT arming `suppress_cold_restore_once`, which is reserved
    /// for user-triggered `reset_caches()`).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn evict_all_hot_blocks_without_suppress(&mut self) -> std::result::Result<u32, String> {
        self.inner.evict_all_hot_blocks_without_suppress()
    }

    /// Common attention frontier across both Global and SWA groups for `seq_id`.
    pub(crate) fn spec_frontier(&self, seq_id: u32) -> Option<SpecFrontier> {
        self.inner.spec_frontier(seq_id)
    }

    /// Tightest logical token capacity across all KV groups (Global physical max & SWA logical max).
    pub(crate) fn max_capacity_tokens(&self) -> u32 {
        let mut cap = u32::MAX;
        for gid in 0..self.groups().len() {
            if let Ok(adapter) = self.adapter(gid) {
                cap = cap.min(adapter.max_capacity_tokens());
                if adapter.sliding_window() == 0
                    && let Ok(tel) = adapter.block_telemetry()
                {
                    cap = cap.min(tel.max_total_blocks.saturating_mul(adapter.block_size()));
                }
            }
        }
        if cap == u32::MAX { 0 } else { cap }
    }

    /// Whether a sequence of `total_tokens` fits within the hard logical/Global capacity of every
    /// KV group (independent of transient occupancy by other idle owners).
    pub(crate) fn can_fit_logical_tokens(&self, total_tokens: u32) -> bool {
        for gid in 0..self.groups().len() {
            let Ok(adapter) = self.adapter(gid) else {
                return false;
            };
            if total_tokens > adapter.max_capacity_tokens() {
                return false;
            }
            let bs = adapter.block_size();
            if bs == 0 {
                return false;
            }
            if adapter.sliding_window() == 0 {
                let Ok(tel) = adapter.block_telemetry() else {
                    return false;
                };
                if total_tokens.div_ceil(bs) > tel.max_total_blocks {
                    return false;
                }
            }
        }
        true
    }

    /// Whether advancing `seq_id` to `new_total_tokens` in ONE allocation step fits within the
    /// hard single-sequence physical capacity of every KV group (accounting for SWA's reserved
    /// null block and already-pruned blocks on `seq_id`).
    pub(crate) fn can_fit_single_allocation(&self, seq_id: u32, new_total_tokens: u32) -> bool {
        if !self.can_fit_logical_tokens(new_total_tokens) {
            return false;
        }
        for gid in 0..self.groups().len() {
            let Ok(adapter) = self.adapter(gid) else {
                return false;
            };
            if adapter.sliding_window() == 0 {
                continue;
            }
            let bs = adapter.block_size();
            if bs == 0 {
                return false;
            }
            let Ok(tel) = adapter.block_telemetry() else {
                return false;
            };
            let current_logical_blocks = adapter
                .block_table_for(seq_id)
                .map_or(0, |t| t.num_blocks() as u32);
            let to_allocate = new_total_tokens
                .div_ceil(bs)
                .saturating_sub(current_logical_blocks);
            let held_by_seq = adapter.releasable_blocks_of(&[seq_id]).len() as u32;
            let usable_max = tel.max_total_blocks.saturating_sub(1);
            if held_by_seq.saturating_add(to_allocate) > usable_max {
                return false;
            }
        }
        true
    }

    /// Whether restoring `live_blocks` raw SWA blocks fits within the sliding pool's physical max
    /// (excluding the reserved null block).
    pub(crate) fn can_fit_sliding_raw_blocks(&self, live_blocks: usize) -> bool {
        let Some(swa) = self.sliding_adapter() else {
            return true;
        };
        let Ok(tel) = swa.block_telemetry() else {
            return false;
        };
        let usable_max = tel.max_total_blocks.saturating_sub(1);
        u32::try_from(live_blocks).is_ok_and(|n| n <= usable_max)
    }

    /// Grow any extent-backed KV group whose current pool lacks blocks for `rows` lookahead rows
    /// past `seq_id`'s cursor (preserving grow-before-reclaim since `reserve_rows_all` pre-flights
    /// without growing). Returns `true` if at least one group grew.
    pub(crate) fn try_grow_all_for_rows(&mut self, seq_id: u32, rows: u32) -> bool {
        let mut grew = false;
        for gid in 0..self.groups().len() {
            let Ok(adapter) = self.adapter_mut(gid) else {
                continue;
            };
            let bs = adapter.block_size();
            if bs == 0 {
                continue;
            }
            let Some(current_tokens) = adapter
                .request_tokens_for(seq_id)
                .map(|tokens| tokens.len() as u32)
            else {
                continue;
            };
            let Some(new_total) = current_tokens.checked_add(rows) else {
                continue;
            };
            let current_blocks = adapter
                .block_table_for(seq_id)
                .map_or(0, |table| table.num_blocks() as u32);
            let needed_blocks = new_total.div_ceil(bs).saturating_sub(current_blocks);
            if needed_blocks == 0 {
                continue;
            }
            let Ok(tel) = adapter.block_telemetry() else {
                continue;
            };
            let available = tel.free_blocks.saturating_add(tel.evictable_blocks);
            if needed_blocks > available && tel.total_blocks < tel.max_total_blocks {
                let shortfall = needed_blocks - available;
                if adapter.try_grow_pool(shortfall) {
                    grew = true;
                }
            }
        }
        grew
    }
}

impl SpecPagedCache for Inkling2KVCacheCoordinator {
    fn reserve_lookahead(&mut self, seq_id: u32, rows: usize) -> std::result::Result<bool, String> {
        PruneOnlySpecPagedCache::new(&mut self.inner).reserve_lookahead(seq_id, rows)
    }

    fn record_rows(&mut self, seq_id: u32, tokens: &[u32]) -> std::result::Result<(), String> {
        PruneOnlySpecPagedCache::new(&mut self.inner).record_rows(seq_id, tokens)
    }

    fn patch_recorded_tokens(
        &mut self,
        seq_id: u32,
        tokens: &[u32],
    ) -> std::result::Result<(), String> {
        self.patch_last_recorded_tokens_all(seq_id, tokens)
    }

    fn rollback_rows(&mut self, seq_id: u32, rows: usize) -> std::result::Result<(), String> {
        PruneOnlySpecPagedCache::new(&mut self.inner).rollback_rows(seq_id, rows)
    }

    fn settle_committed(
        &mut self,
        seq_id: u32,
        committed_tokens: u64,
    ) -> std::result::Result<(), String> {
        PruneOnlySpecPagedCache::new(&mut self.inner).settle_committed(seq_id, committed_tokens)
    }

    fn settle_captures_durable_state(&self) -> bool {
        // Coordinator-scope settle evaluates pending pool writes and prunes expired
        // SWA blocks strictly below the committed cutoff; no durable sidecar capture.
        false
    }

    fn frontier(&self, seq_id: u32) -> Option<SpecFrontier> {
        self.spec_frontier(seq_id)
    }
}

fn group_reserved_blocks(
    attention_kind: AttentionKind,
    max_admission_blocks: u32,
    concurrent_sequences: u32,
    block_size: u32,
) -> u32 {
    let extra_seqs = concurrent_sequences.saturating_sub(1);
    match attention_kind {
        AttentionKind::Full => {
            // One full-context sequence + starter blocks for concurrent lanes.
            max_admission_blocks.saturating_add(extra_seqs.saturating_mul(4))
        }
        AttentionKind::SlidingWindow { sliding_window } => {
            // One full chunk+window admission + decode window per concurrent lane + 1 reserved null block.
            let decode_window_blocks = sliding_window.div_ceil(block_size.max(1)).saturating_add(1);
            max_admission_blocks
                .saturating_add(extra_seqs.saturating_mul(decode_window_blocks))
                .saturating_add(1)
        }
    }
}
