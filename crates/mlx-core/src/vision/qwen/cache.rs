//! Shared Qwen image-feature cache, live memory budget, and image encoding.

use super::encoder::QwenVisionEncoder;
use super::prompt::IMAGE_TOKEN_ID;
use crate::array::{DType, MxArray};
use crate::engine;
use crate::engine::vision::VisionMerge;
use crate::inference_trace::elapsed_ms;
use crate::nn::Embedding;
use crate::stream::{Stream, StreamContext};
use crate::vision::processing::{ProcessedImage, ProcessedImages, aggregate_processed_images};
use crate::vision::qwen::prompt::{
    get_rope_index, merge_input_ids_with_image_features, plan_prompt_splice,
    splice_planned_embeddings,
};
use napi::{Error, Result, Status};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

/// Hard cap on inactive per-image feature entries retained by the vision LRU.
/// The active request is protected from eviction even when it is larger than
/// this cap; this prevents scan thrash while one large prompt is being built.
pub const VISION_CACHE_MAX_ENTRIES: usize = 128;

pub const VISION_GIB: u64 = 1024 * 1024 * 1024;

/// Used only when neither MLX nor Metal can report a usable cap. Do not derive
/// this from physical RAM: unified-memory pressure and the configured MLX limit
/// are the constraints that matter to inference.
const VISION_FALLBACK_EFFECTIVE_CAP_BYTES: u64 = 8 * VISION_GIB;
const VISION_SAFETY_RESERVE_MIN_BYTES: u64 = 2 * VISION_GIB;
const VISION_SAFETY_RESERVE_MAX_BYTES: u64 = 16 * VISION_GIB;
pub const VISION_CACHE_MAX_BYTES: u64 = VISION_GIB;
const VISION_MISS_BATCH_MIN_PATCHES: u64 = 1;
const VISION_MISS_BATCH_MAX_PATCHES: u64 = 32 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionMemoryCapSource {
    TotalUnifiedMemory,
    MlxMemoryLimit,
    MetalWorkingSet,
    ConservativeFallback,
    MemoryGovernor,
}

impl VisionMemoryCapSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::TotalUnifiedMemory => "total_unified_memory_85pct",
            Self::MlxMemoryLimit => "mlx_memory_limit",
            Self::MetalWorkingSet => "metal_recommended_working_set",
            Self::ConservativeFallback => "conservative_fallback",
            Self::MemoryGovernor => "memory_governor_limit",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VisionMemorySnapshot {
    pub total_system_memory_bytes: u64,
    pub mlx_memory_limit_bytes: u64,
    pub metal_working_set_bytes: u64,
    pub allocator_active_bytes: u64,
    pub allocator_active_probe_ok: bool,
    /// Process-wide Metal allocation snapshot. This includes MLX allocations
    /// plus external LayerKVPool buffers that MLX's active counter omits.
    pub metal_current_allocated_bytes: u64,
    pub metal_current_probe_ok: bool,
    /// Informational only. The caller drains MLX's reclaimable allocator cache
    /// immediately before probing, and this value is deliberately not charged
    /// against headroom. Any residue is logged for diagnosis.
    pub allocator_cache_bytes: u64,
    /// The memory governor's `(limit, charged)` for a model it registered:
    /// the cap and the bytes in use instead of MLX's limit and counters.
    pub ledger: Option<(u64, u64)>,
}

#[derive(Debug, Clone, Copy)]
pub struct VisionMemoryBudget {
    pub cap_source: VisionMemoryCapSource,
    pub effective_cap_bytes: u64,
    pub safety_reserve_bytes: u64,
    pub usage_probe_available: bool,
    pub metal_nonreclaimable_bytes: u64,
    pub used_memory_bytes: u64,
    pub output_headroom_bytes: u64,
    pub projected_output_fits: bool,
    pub headroom_bytes: u64,
    pub projected_output_bytes: u64,
    pub transient_budget_bytes: u64,
    pub cache_budget_bytes: u64,
    pub peak_bytes_per_patch: u64,
    pub miss_batch_patch_budget: i64,
}

fn percentage_of(value: u64, percent: u64) -> u64 {
    ((u128::from(value) * u128::from(percent)) / 100)
        .try_into()
        .unwrap_or(u64::MAX)
}

fn lower_nonzero_cap(snapshot: VisionMemorySnapshot) -> (u64, VisionMemoryCapSource) {
    if let Some((limit, _)) = snapshot.ledger {
        return (limit, VisionMemoryCapSource::MemoryGovernor);
    }
    let candidates = [
        (
            percentage_of(snapshot.total_system_memory_bytes, 85),
            VisionMemoryCapSource::TotalUnifiedMemory,
        ),
        (
            snapshot.mlx_memory_limit_bytes,
            VisionMemoryCapSource::MlxMemoryLimit,
        ),
        (
            percentage_of(snapshot.metal_working_set_bytes, 95),
            VisionMemoryCapSource::MetalWorkingSet,
        ),
    ];
    candidates
        .into_iter()
        .filter(|(bytes, _)| *bytes > 0)
        .min_by_key(|(bytes, _)| *bytes)
        .unwrap_or((
            VISION_FALLBACK_EFFECTIVE_CAP_BYTES,
            VisionMemoryCapSource::ConservativeFallback,
        ))
}

fn probe_u64(probe: unsafe extern "C-unwind" fn(*mut u64) -> i32) -> u64 {
    probe_u64_with_status(probe).0
}

fn probe_u64_with_status(probe: unsafe extern "C-unwind" fn(*mut u64) -> i32) -> (u64, bool) {
    let mut value = 0u64;
    // SAFETY: every accepted MLX probe writes at most one u64 to a valid
    // pointer and reports failure through its return code.
    if unsafe { probe(&mut value) } == 0 {
        (value, true)
    } else {
        (0, false)
    }
}

pub fn resolve_vision_memory_budget(
    snapshot: VisionMemorySnapshot,
    current_vision_cache_bytes: u64,
    protected_feature_bytes: u64,
    hidden_size: u64,
    intermediate_size: u64,
    activation_dtype_bytes: u64,
    raw_pixel_bytes_per_patch: u64,
    projected_output_bytes: u64,
) -> VisionMemoryBudget {
    let (effective_cap_bytes, cap_source) = lower_nonzero_cap(snapshot);

    // Keep 12.5% of the effective cap free for text prefill, paged KV growth,
    // command buffers, and process allocations outside MLX. Clamps keep the
    // reserve useful on both small and workstation-class systems.
    let reserve_ceiling = VISION_SAFETY_RESERVE_MAX_BYTES.min(effective_cap_bytes / 2);
    let reserve_floor = VISION_SAFETY_RESERVE_MIN_BYTES.min(reserve_ceiling);
    let safety_reserve_bytes = (effective_cap_bytes / 8).clamp(reserve_floor, reserve_ceiling);
    // Metal's current allocation includes both active MLX buffers, MLX's
    // reclaimable free pool, and external paged-KV buffers. Remove the
    // allocator cache, then take the larger non-reclaimable counter rather
    // than summing and double charging MLX-owned arrays.
    let usage_probe_available = snapshot.ledger.is_some()
        || (snapshot.allocator_active_probe_ok && snapshot.allocator_active_bytes > 0)
        || (snapshot.metal_current_probe_ok && snapshot.metal_current_allocated_bytes > 0);
    let metal_nonreclaimable_bytes = snapshot
        .metal_current_allocated_bytes
        .saturating_sub(snapshot.allocator_cache_bytes);
    let measured_used_memory_bytes = match snapshot.ledger {
        Some((_, charged)) => charged,
        None => snapshot
            .allocator_active_bytes
            .max(metal_nonreclaimable_bytes),
    };
    // A loaded vision model cannot genuinely consume zero bytes. If both
    // probes fail/return zero, fail closed by exposing no headroom; the caller
    // can still satisfy an all-hit request but must not start new encoding.
    let used_memory_bytes = if usage_probe_available {
        measured_used_memory_bytes
    } else {
        effective_cap_bytes.saturating_sub(safety_reserve_bytes)
    };
    let output_headroom_bytes = effective_cap_bytes
        .saturating_sub(safety_reserve_bytes)
        .saturating_sub(used_memory_bytes);
    let projected_output_fits = projected_output_bytes <= output_headroom_bytes;
    let headroom_bytes = output_headroom_bytes
        // Miss outputs become protected active cache entries and remain live
        // while later batches encode. Reserve their full request total before
        // choosing any batch size so the initial snapshot cannot overcommit.
        .saturating_sub(projected_output_bytes);

    // Per-image feature arrays are active MLX allocations, so subtract them
    // from active usage before resolving the total cache allowance. This
    // avoids charging the current cache twice. Allocate at most one quarter of
    // the non-model capacity to retained vision features.
    let active_without_vision_cache =
        used_memory_bytes.saturating_sub(current_vision_cache_bytes.min(used_memory_bytes));
    let cache_capacity = effective_cap_bytes
        .saturating_sub(safety_reserve_bytes)
        .saturating_sub(active_without_vision_cache);
    // The active request is the floor; only inactive retention is capped at
    // one GiB. Spend at most one quarter of remaining live capacity beyond the
    // protected request. When usage probes are unavailable, advertise zero so
    // no optional retention or new encoding is authorized.
    let cache_budget_bytes = if usage_probe_available {
        protected_feature_bytes.max(
            protected_feature_bytes
                .saturating_add(cache_capacity / 4)
                .min(VISION_CACHE_MAX_BYTES),
        )
    } else {
        0
    };

    // One barrier-delimited encoder block can retain normalized residuals,
    // QKV/rotary projections, attention/output residuals, and FC1/GELU/FC2.
    // 14H + 3I is intentionally conservative for those simultaneously-live
    // linear tensors. The saturating calculation makes invalid/extreme model
    // metadata resolve to the minimum patch batch instead of wrapping large.
    let live_elements_per_patch = hidden_size
        .saturating_mul(14)
        .saturating_add(intermediate_size.saturating_mul(3));
    let peak_bytes_per_patch = live_elements_per_patch
        .saturating_mul(activation_dtype_bytes.max(1))
        .saturating_add(raw_pixel_bytes_per_patch)
        .max(1);
    // Spend no more than one quarter of currently free headroom on one vision
    // layer; the remainder stays available to SDPA workspaces, the input
    // aggregate, text prefill, and non-MLX allocations.
    let transient_budget_bytes = headroom_bytes / 4;
    let raw_patch_budget = transient_budget_bytes / peak_bytes_per_patch;
    let miss_batch_patch_budget = if raw_patch_budget == 0 {
        0
    } else {
        raw_patch_budget
            .clamp(VISION_MISS_BATCH_MIN_PATCHES, VISION_MISS_BATCH_MAX_PATCHES)
            .try_into()
            .unwrap_or(i64::MAX)
    };

    VisionMemoryBudget {
        cap_source,
        effective_cap_bytes,
        safety_reserve_bytes,
        usage_probe_available,
        metal_nonreclaimable_bytes,
        used_memory_bytes,
        output_headroom_bytes,
        projected_output_fits,
        headroom_bytes,
        projected_output_bytes,
        transient_budget_bytes,
        cache_budget_bytes,
        peak_bytes_per_patch,
        miss_batch_patch_budget,
    }
}

fn probe_vision_memory() -> VisionMemorySnapshot {
    let (allocator_active_bytes, allocator_active_probe_ok) =
        probe_u64_with_status(mlx_sys::mlx_get_active_memory);
    let allocator_cache_bytes = probe_u64(mlx_sys::mlx_get_cache_memory);
    #[cfg(target_os = "macos")]
    let (metal_current_allocated_bytes, metal_current_probe_ok) =
        match mlx_paged_attn::metal::MetalState::get() {
            Ok(state) => (state.device.current_allocated_size(), true),
            Err(_) => (0, false),
        };
    #[cfg(not(target_os = "macos"))]
    let (metal_current_allocated_bytes, metal_current_probe_ok) = (0, false);

    VisionMemorySnapshot {
        total_system_memory_bytes: probe_u64(mlx_sys::mlx_total_system_memory),
        mlx_memory_limit_bytes: probe_u64(mlx_sys::mlx_get_memory_limit),
        metal_working_set_bytes: probe_u64(mlx_sys::mlx_max_recommended_working_set_size),
        allocator_active_bytes,
        allocator_active_probe_ok,
        metal_current_allocated_bytes,
        metal_current_probe_ok,
        allocator_cache_bytes,
        ledger: crate::engine::governor::governor().scope_budget(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VisionFeatureCacheKey {
    pub image_hash: engine::ImageCacheDigest,
    pub grid_thw: [i32; 3],
}

pub struct VisionFeatureCacheEntry {
    features: MxArray,
    bytes: usize,
    pub lru_generation: u64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct VisionCacheEviction {
    pub entries: usize,
    pub bytes: usize,
}

impl VisionCacheEviction {
    fn merge(&mut self, other: Self) {
        self.entries = self.entries.saturating_add(other.entries);
        self.bytes = self.bytes.saturating_add(other.bytes);
    }
}

/// LRU cache for individually materialized vision encoder embeddings. The
/// content hash makes features reusable when a later cumulative turn appends
/// new images; including the processed grid prevents reuse across a different
/// resize/processor geometry.
pub struct VisionCacheInner {
    pub entries: HashMap<VisionFeatureCacheKey, VisionFeatureCacheEntry>,
    /// Monotonically increasing counter for LRU generation tracking.
    generation: u64,
    pub retained_bytes: usize,
}

impl VisionCacheInner {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            generation: 0,
            retained_bytes: 0,
        }
    }

    pub fn get(&mut self, key: &VisionFeatureCacheKey) -> Option<MxArray> {
        self.generation = self.generation.wrapping_add(1);
        let generation = self.generation;
        self.entries.get_mut(key).map(|entry| {
            entry.lru_generation = generation;
            entry.features.clone()
        })
    }

    pub fn insert(
        &mut self,
        key: VisionFeatureCacheKey,
        features: MxArray,
        bytes: usize,
        protected: &HashSet<VisionFeatureCacheKey>,
        max_bytes: usize,
    ) -> VisionCacheEviction {
        if let Some(previous) = self.entries.remove(&key) {
            self.retained_bytes = self.retained_bytes.saturating_sub(previous.bytes);
        }
        self.generation = self.generation.wrapping_add(1);
        self.entries.insert(
            key,
            VisionFeatureCacheEntry {
                features,
                bytes,
                lru_generation: self.generation,
            },
        );
        self.retained_bytes = self.retained_bytes.saturating_add(bytes);
        self.evict_to_limits(protected, VISION_CACHE_MAX_ENTRIES, max_bytes)
    }

    pub fn evict_to_limits(
        &mut self,
        protected: &HashSet<VisionFeatureCacheKey>,
        max_entries: usize,
        max_bytes: usize,
    ) -> VisionCacheEviction {
        let mut eviction = VisionCacheEviction::default();
        while self.entries.len() > max_entries || self.retained_bytes > max_bytes {
            let Some(oldest_key) = self
                .entries
                .iter()
                .filter(|(key, _)| !protected.contains(key))
                .min_by_key(|(_, entry)| entry.lru_generation)
                .map(|(key, _)| *key)
            else {
                // The active request itself is the cache floor. Keeping it for
                // the duration of this request avoids evict/re-encode scanning;
                // a later request can evict these entries once unprotected.
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest_key) {
                self.retained_bytes = self.retained_bytes.saturating_sub(evicted.bytes);
                eviction.entries = eviction.entries.saturating_add(1);
                eviction.bytes = eviction.bytes.saturating_add(evicted.bytes);
            }
        }
        eviction
    }

    fn unheld(entry: &VisionFeatureCacheEntry) -> bool {
        Arc::strong_count(&entry.features.handle) == 1
    }

    /// `(lru generation, bytes)` of every entry nothing outside the cache
    /// holds.
    pub fn unheld_units(&self) -> Vec<(u64, u64)> {
        self.entries
            .values()
            .filter(|entry| Self::unheld(entry))
            .map(|entry| (entry.lru_generation, entry.bytes as u64))
            .collect()
    }

    /// Drops the unheld entry of `generation`; its bytes.
    pub fn release_unheld(&mut self, generation: u64) -> Option<usize> {
        let key = self
            .entries
            .iter()
            .find(|(_, entry)| entry.lru_generation == generation && Self::unheld(entry))
            .map(|(key, _)| *key)?;
        let entry = self.entries.remove(&key)?;
        self.retained_bytes = self.retained_bytes.saturating_sub(entry.bytes);
        Some(entry.bytes)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn insert_for_test(&mut self, word: u64, features: MxArray, bytes: usize) {
        let key = VisionFeatureCacheKey {
            image_hash: engine::ImageCacheDigest::from_test_word(word),
            grid_thw: [1, 1, 1],
        };
        self.insert(key, features, bytes, &HashSet::new(), usize::MAX);
    }
}

pub type VisionCache = Arc<Mutex<VisionCacheInner>>;

/// [`VisionCacheInner::unheld_units`] of `cache`; none while it is locked.
pub fn unheld_vision_units(cache: &VisionCache) -> Vec<(u64, u64)> {
    lock_now(cache).map_or_else(Vec::new, |cache| cache.unheld_units())
}

/// The bytes `cache` retains; 0 while another thread holds it.
pub fn vision_cache_bytes(cache: &VisionCache) -> u64 {
    lock_now(cache).map_or(0, |cache| cache.retained_bytes as u64)
}

/// [`VisionCacheInner::release_unheld`] of `cache`.
pub fn release_unheld_vision(cache: &VisionCache, generation: u64) -> bool {
    lock_now(cache).is_some_and(|mut cache| cache.release_unheld(generation).is_some())
}

fn lock_now(cache: &VisionCache) -> Option<std::sync::MutexGuard<'_, VisionCacheInner>> {
    match cache.try_lock() {
        Ok(guard) => Some(guard),
        Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// Image token ID used by Qwen3.5-VL

#[derive(Debug, Clone, Copy)]
pub struct VisionImageRequest {
    pub key: VisionFeatureCacheKey,
    pub patch_start: i64,
    pub patch_count: i64,
    pub feature_count: i64,
}

#[derive(Debug)]
pub struct VisionCacheMiss {
    pub request: VisionImageRequest,
    pub request_indices: Vec<usize>,
}

pub fn plan_vision_image_requests(
    grid_data: &[i32],
    per_image_hashes: &[engine::ImageCacheDigest],
    total_patches: i64,
    spatial_merge_size: i32,
) -> Result<Vec<VisionImageRequest>> {
    if spatial_merge_size <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("spatial_merge_size must be positive, got {spatial_merge_size}"),
        ));
    }
    if grid_data.len() != per_image_hashes.len().saturating_mul(3) {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "vision grid/digest cardinality mismatch: {} grid values for {} image digests",
                grid_data.len(),
                per_image_hashes.len()
            ),
        ));
    }

    let merge = i64::from(spatial_merge_size);
    let merge_area = merge
        .checked_mul(merge)
        .ok_or_else(|| Error::from_reason("vision spatial merge area overflow"))?;
    let mut patch_start = 0i64;
    let mut requests = Vec::with_capacity(per_image_hashes.len());
    for (image_index, image_hash) in per_image_hashes.iter().copied().enumerate() {
        let grid = [
            grid_data[image_index * 3],
            grid_data[image_index * 3 + 1],
            grid_data[image_index * 3 + 2],
        ];
        let [t, h, w] = grid.map(i64::from);
        if t <= 0 || h <= 0 || w <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("vision grid {image_index} must be positive, got {grid:?}"),
            ));
        }
        if h % merge != 0 || w % merge != 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "vision grid {image_index} {grid:?} is not divisible by spatial merge size {spatial_merge_size}"
                ),
            ));
        }
        let patch_count = t
            .checked_mul(h)
            .and_then(|value| value.checked_mul(w))
            .ok_or_else(|| Error::from_reason("vision patch count overflow"))?;
        let feature_count = patch_count / merge_area;
        requests.push(VisionImageRequest {
            key: VisionFeatureCacheKey {
                image_hash,
                grid_thw: grid,
            },
            patch_start,
            patch_count,
            feature_count,
        });
        patch_start = patch_start
            .checked_add(patch_count)
            .ok_or_else(|| Error::from_reason("vision cumulative patch count overflow"))?;
    }
    if patch_start != total_patches {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "vision grids cover {patch_start} patches but processed pixels contain {total_patches}"
            ),
        ));
    }
    Ok(requests)
}

pub fn partition_vision_cache_misses(
    misses: &[VisionCacheMiss],
    max_batch_patches: i64,
) -> Vec<std::ops::Range<usize>> {
    let mut batches = Vec::new();
    let mut batch_start = 0usize;
    let mut batch_patches = 0i64;
    for (index, miss) in misses.iter().enumerate() {
        if index > batch_start
            && batch_patches.saturating_add(miss.request.patch_count) > max_batch_patches
        {
            batches.push(batch_start..index);
            batch_start = index;
            batch_patches = 0;
        }
        batch_patches = batch_patches.saturating_add(miss.request.patch_count);
    }
    if batch_start < misses.len() {
        batches.push(batch_start..misses.len());
    }
    batches
}

pub fn lookup_vision_feature_cache(
    cache: &mut VisionCacheInner,
    requests: &[VisionImageRequest],
) -> (Vec<Option<MxArray>>, Vec<VisionCacheMiss>, usize) {
    let mut ordered_features = vec![None; requests.len()];
    let mut misses: Vec<VisionCacheMiss> = Vec::new();
    let mut miss_by_key: HashMap<VisionFeatureCacheKey, usize> = HashMap::new();
    let mut cache_hits = 0usize;
    for (request_index, request) in requests.iter().copied().enumerate() {
        if let Some(features) = cache.get(&request.key) {
            ordered_features[request_index] = Some(features);
            cache_hits += 1;
        } else if let Some(&miss_index) = miss_by_key.get(&request.key) {
            misses[miss_index].request_indices.push(request_index);
        } else {
            miss_by_key.insert(request.key, misses.len());
            misses.push(VisionCacheMiss {
                request,
                request_indices: vec![request_index],
            });
        }
    }
    (ordered_features, misses, cache_hits)
}

/// Apple Silicon Metal `vm_page_size` (16 KiB). MLX's `MetalAllocator::malloc`
/// (`mlx/backend/metal/allocator.cpp`) rounds allocations above one page up to
/// whole 16 KiB pages and standalone `MTLBuffer` allocations occupy whole pages
/// in `device.current_allocated_size()`.
pub const METAL_ALLOC_PAGE_BYTES: usize = 16 * 1024;

fn round_up_metal_page_usize(bytes: usize) -> Result<usize> {
    if bytes == 0 {
        return Ok(0);
    }
    bytes
        .checked_next_multiple_of(METAL_ALLOC_PAGE_BYTES)
        .ok_or_else(|| Error::from_reason("vision feature byte count overflow"))
}

fn round_up_metal_page_u64(bytes: u64) -> u64 {
    if bytes == 0 {
        0
    } else {
        bytes
            .checked_next_multiple_of(METAL_ALLOC_PAGE_BYTES as u64)
            .unwrap_or(u64::MAX)
    }
}

pub fn vision_array_bytes(array: &MxArray) -> Result<usize> {
    let elements = array.shape()?.iter().try_fold(1usize, |product, &dim| {
        let dim = usize::try_from(dim).map_err(|_| {
            Error::from_reason("vision feature shape contains a negative dimension")
        })?;
        product
            .checked_mul(dim)
            .ok_or_else(|| Error::from_reason("vision feature element count overflow"))
    })?;
    let raw_bytes = elements
        .checked_mul(array.dtype()?.byte_size())
        .ok_or_else(|| Error::from_reason("vision feature byte count overflow"))?;
    round_up_metal_page_usize(raw_bytes)
}

pub fn projected_vision_feature_bytes(
    requests: &[VisionImageRequest],
    output_size: u64,
    dtype_bytes: u64,
) -> (u64, u64) {
    let raw_bytes_for = |request: &VisionImageRequest| {
        u64::try_from(request.feature_count)
            .unwrap_or(u64::MAX)
            .saturating_mul(output_size)
            .saturating_mul(dtype_bytes)
    };
    let raw_request_bytes = requests.iter().fold(0u64, |bytes, request| {
        bytes.saturating_add(raw_bytes_for(request))
    });
    let request_bytes = round_up_metal_page_u64(raw_request_bytes);
    let mut accounted_keys = HashSet::with_capacity(requests.len());
    let protected_bytes = requests
        .iter()
        .filter(|request| accounted_keys.insert(request.key))
        .fold(0u64, |bytes, request| {
            bytes.saturating_add(round_up_metal_page_u64(raw_bytes_for(request)))
        });
    (request_bytes, protected_bytes)
}

/// Shared VLM prefill steps 1-3: per-image vision cache lookup, bounded vision
/// encoder miss batches, embedding merge, and M-RoPE position computation.
///
/// Returns (inputs_embeds, position_ids, rope_deltas) ready for the
/// language model forward pass, and the request's image features: while the
/// caller holds them no reclaim takes their entries. Used by both dense and
/// MoE VLM prefill.
#[allow(clippy::too_many_arguments, dead_code)]
pub fn vlm_prepare_vision_features(
    input_ids: &MxArray,
    per_image_hashes: &[engine::ImageCacheDigest],
    pre_processed: &ProcessedImages,
    vision_encoder: &QwenVisionEncoder,
    spatial_merge_size: i32,
    text_model_embedding: &Embedding,
    generation_stream: Stream,
    vision_cache: &VisionCache,
) -> Result<(VisionMerge, Vec<MxArray>)> {
    vlm_prepare_vision_features_with_token_id(
        input_ids,
        per_image_hashes,
        pre_processed,
        vision_encoder,
        spatial_merge_size,
        text_model_embedding,
        generation_stream,
        vision_cache,
        IMAGE_TOKEN_ID,
    )
}

/// Like [`vlm_prepare_vision_features`], using a caller-specified `image_token_id`
/// when merging vision embeddings and computing M-RoPE positions.
#[allow(clippy::too_many_arguments, dead_code)]
pub fn vlm_prepare_vision_features_with_token_id(
    input_ids: &MxArray,
    per_image_hashes: &[engine::ImageCacheDigest],
    pre_processed: &ProcessedImages,
    vision_encoder: &QwenVisionEncoder,
    spatial_merge_size: i32,
    text_model_embedding: &Embedding,
    generation_stream: Stream,
    vision_cache: &VisionCache,
    image_token_id: i32,
) -> Result<(VisionMerge, Vec<MxArray>)> {
    // Build the text-embedding graph once up front. The packed backend gathers
    // and dequantizes only the referenced rows; keeping this handle also gives
    // the vision cache planner the exact merge dtype without materializing the
    // full vocabulary table.
    let text_embeds = {
        let _stream_ctx = StreamContext::new(generation_stream);
        text_model_embedding.forward(input_ids)?
    };
    let embed_dtype = text_embeds.dtype()?;
    let (vision_features, held) = encode_images_cached(
        per_image_hashes,
        pre_processed,
        vision_encoder,
        spatial_merge_size,
        embed_dtype,
        generation_stream,
        vision_cache,
    )?;

    let inputs_embeds = {
        let _stream_ctx = StreamContext::new(generation_stream);
        let vf_cast = if vision_features.dtype()? != embed_dtype {
            vision_features.astype(embed_dtype)?
        } else {
            vision_features
        };
        merge_input_ids_with_image_features(image_token_id, &vf_cast, &text_embeds, input_ids)?
    };

    let grid = pre_processed.grid_thw();
    let (position_ids, rope_deltas) =
        get_rope_index(input_ids, Some(&grid), spatial_merge_size, image_token_id)?;

    tracing::debug!(
        "VLM prefill: seq_len={}, rope_deltas={}",
        inputs_embeds.shape_at(1)?,
        rope_deltas
    );

    Ok((
        VisionMerge {
            inputs_embeds,
            position_ids,
            rope_deltas,
        },
        held,
    ))
}

#[cfg(any(test, feature = "test-hooks"))]
pub static SUFFIX_VISION_ENCODE_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Prepare suffix-only vision embeddings and `[3, 1, suffix_len]` M-RoPE
/// positions for `[cached_prefix_len..prompt_len)`.
///
/// Only images whose placeholder span overlaps `[cached_prefix_len..)` are
/// decoded, resized, and encoded (through `vision_cache`). Cached images and
/// cached prefix tokens incur zero pixel decoding, zero ViT compute, and zero
/// token embedding / merge work.
#[allow(clippy::too_many_arguments)]
pub fn vlm_prepare_suffix_vision_features(
    suffix_tokens: &[u32],
    cached_prefix_len: usize,
    images: &[&[u8]],
    per_image_hashes: &[engine::ImageCacheDigest],
    rope_plan: &crate::vision::qwen::prompt::ImageRopePlan,
    image_processor: &crate::vision::qwen::processing::QwenImageProcessor,
    vision_encoder: &QwenVisionEncoder,
    spatial_merge_size: i32,
    text_model_embedding: &Embedding,
    generation_stream: Stream,
    vision_cache: &VisionCache,
) -> Result<(VisionMerge, Vec<MxArray>)> {
    #[cfg(any(test, feature = "test-hooks"))]
    SUFFIX_VISION_ENCODE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    let needed_indices: Vec<usize> = rope_plan
        .image_spans
        .iter()
        .enumerate()
        .filter_map(|(idx, &(_, run_end))| (run_end > cached_prefix_len).then_some(idx))
        .collect();
    if needed_indices.is_empty() {
        return Err(Error::new(
            Status::InvalidArg,
            "vlm_prepare_suffix_vision_features called when suffix contains no images",
        ));
    }

    let needed_images: Vec<&[u8]> = needed_indices
        .iter()
        .map(|&i| {
            images.get(i).copied().ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    format!(
                        "vision image index {i} out of bounds for {} images",
                        images.len()
                    ),
                )
            })
        })
        .collect::<Result<_>>()?;
    let needed_hashes: Vec<engine::ImageCacheDigest> = needed_indices
        .iter()
        .map(|&i| {
            per_image_hashes.get(i).copied().ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    format!(
                        "vision image hash index {i} out of bounds for {} hashes",
                        per_image_hashes.len()
                    ),
                )
            })
        })
        .collect::<Result<_>>()?;
    let needed_grids: Vec<[i32; 3]> = needed_indices
        .iter()
        .map(|&i| {
            rope_plan.image_grids.get(i).copied().ok_or_else(|| {
                Error::new(
                    Status::InvalidArg,
                    format!(
                        "vision grid index {i} out of bounds for {} planned grids",
                        rope_plan.image_grids.len()
                    ),
                )
            })
        })
        .collect::<Result<_>>()?;

    // Partition suffix tokens on CPU so we only gather embeddings for actual
    // text tokens (skipping dummy placeholder rows) and splice image features
    // without any GPU->CPU readback.
    let splice_plan = plan_prompt_splice(suffix_tokens, IMAGE_TOKEN_ID)?;
    let (text_embeds, embed_dtype) = if splice_plan.text_tokens.is_empty() {
        let probe_ids = MxArray::from_uint32(&[0], &[1, 1])?;
        let probe_embeds = {
            let _stream_ctx = StreamContext::new(generation_stream);
            text_model_embedding.forward(&probe_ids)?
        };
        (None, probe_embeds.dtype()?)
    } else {
        let text_ids = MxArray::from_uint32(
            &splice_plan.text_tokens,
            &[1, splice_plan.text_tokens.len() as i64],
        )?;
        let embeds = {
            let _stream_ctx = StreamContext::new(generation_stream);
            text_model_embedding.forward(&text_ids)?
        };
        let dtype = embeds.dtype()?;
        (Some(embeds), dtype)
    };

    // Check `vision_cache` BEFORE `process_many` using header-probed grids and
    // image digests so cache-hit images skip pixel decoding, CatmullRom resize,
    // LUT patch extraction, FP32 upload, and ViT execution completely.
    let (mut vision_features, held) = encode_images_cached_inner(
        VisionPixelSource::Raw {
            images: &needed_images,
            grids: &needed_grids,
            image_processor,
        },
        &needed_hashes,
        vision_encoder,
        spatial_merge_size,
        embed_dtype,
        generation_stream,
        vision_cache,
    )?;

    // If the first needed image straddles `cached_prefix_len` (its run began
    // before the cached boundary), slice off the already-cached leading rows so
    // the remaining feature rows match the image placeholder tokens in
    // `suffix_tokens` 1-to-1.
    let first_needed_start = rope_plan.image_spans[needed_indices[0]].0;
    if first_needed_start < cached_prefix_len {
        let trim = (cached_prefix_len - first_needed_start) as i64;
        let total_rows = vision_features.shape_at(0)?;
        vision_features = vision_features.slice_axis(0, trim, total_rows)?;
    }

    let inputs_embeds = {
        let _stream_ctx = StreamContext::new(generation_stream);
        let vf_cast = if vision_features.dtype()? != embed_dtype {
            vision_features.astype(embed_dtype)?
        } else {
            vision_features
        };
        splice_planned_embeddings(&splice_plan, text_embeds.as_ref(), &vf_cast)?
    };

    let position_ids = rope_plan.build_suffix_position_ids(cached_prefix_len)?;

    Ok((
        VisionMerge {
            inputs_embeds,
            position_ids,
            rope_deltas: rope_plan.rope_deltas,
        },
        held,
    ))
}

#[derive(Clone, Copy)]
enum VisionPixelSource<'a> {
    PreProcessed {
        pre_processed: &'a ProcessedImages,
    },
    Raw {
        images: &'a [&'a [u8]],
        grids: &'a [[i32; 3]],
        image_processor: &'a crate::vision::qwen::processing::QwenImageProcessor,
    },
}

/// Encode and cache a single preprocessed image through `vision_encoder` +
/// `vision_cache`, returning its feature tensor `[num_tokens, hidden_size]`
/// in `cache_feature_dtype`.
#[allow(clippy::too_many_arguments, dead_code)]
pub fn encode_single_image_cached(
    image_hash: engine::ImageCacheDigest,
    pre_processed: &ProcessedImage,
    vision_encoder: &QwenVisionEncoder,
    spatial_merge_size: i32,
    cache_feature_dtype: DType,
    generation_stream: Stream,
    vision_cache: &VisionCache,
) -> Result<MxArray> {
    let aggregated = aggregate_processed_images(vec![ProcessedImage::new(
        pre_processed.pixel_values(),
        pre_processed.image_grid_thw(),
    )])?;
    let (features, _held) = encode_images_cached(
        &[image_hash],
        &aggregated,
        vision_encoder,
        spatial_merge_size,
        cache_feature_dtype,
        generation_stream,
        vision_cache,
    )?;
    Ok(features)
}

/// Per-image vision cache lookup and bounded vision encoder miss execution.
///
/// Returns `(concatenated_features, held_per_image_features)` cast to
/// `cache_feature_dtype`.
#[allow(clippy::too_many_arguments)]
pub fn encode_images_cached(
    per_image_hashes: &[engine::ImageCacheDigest],
    pre_processed: &ProcessedImages,
    vision_encoder: &QwenVisionEncoder,
    spatial_merge_size: i32,
    cache_feature_dtype: DType,
    generation_stream: Stream,
    vision_cache: &VisionCache,
) -> Result<(MxArray, Vec<MxArray>)> {
    encode_images_cached_inner(
        VisionPixelSource::PreProcessed { pre_processed },
        per_image_hashes,
        vision_encoder,
        spatial_merge_size,
        cache_feature_dtype,
        generation_stream,
        vision_cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_images_cached_inner(
    source: VisionPixelSource<'_>,
    per_image_hashes: &[engine::ImageCacheDigest],
    vision_encoder: &QwenVisionEncoder,
    spatial_merge_size: i32,
    cache_feature_dtype: DType,
    generation_stream: Stream,
    vision_cache: &VisionCache,
) -> Result<(MxArray, Vec<MxArray>)> {
    let (
        grid_data,
        total_patches,
        raw_pixel_dtype,
        raw_pixel_bytes_per_patch,
        pre_processed_pixels,
        pre_processed_pixel_bytes,
    ) = match &source {
        VisionPixelSource::PreProcessed { pre_processed } => {
            let grids_raw = pre_processed.grids_thw_raw();
            let grid_data: Vec<i32> = if !grids_raw.is_empty() {
                grids_raw.iter().flat_map(|g| g.iter().copied()).collect()
            } else {
                pre_processed.grid_thw().to_int32()?.to_vec()
            };
            let pv = pre_processed.pixel_values();
            let pv_shape = pv.shape()?;
            if pv_shape.len() != 4 {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "processed vision pixels must have rank 4 [patches,C,H,W], got {:?}",
                        pv_shape.as_ref()
                    ),
                ));
            }
            let raw_dtype = pv.dtype()?;
            let raw_dtype_bytes = u64::try_from(raw_dtype.byte_size()).unwrap_or(u64::MAX);
            let raw_bytes_per_patch =
                pv_shape[1..]
                    .iter()
                    .fold(raw_dtype_bytes, |bytes, &dimension| {
                        bytes.saturating_mul(u64::try_from(dimension).unwrap_or(u64::MAX))
                    });
            let pixel_bytes = vision_array_bytes(&pv)?;
            (
                grid_data,
                pv_shape[0],
                raw_dtype,
                raw_bytes_per_patch,
                Some((pv, pv_shape.as_ref().to_vec())),
                Some(pixel_bytes),
            )
        }
        VisionPixelSource::Raw {
            images,
            grids,
            image_processor,
        } => {
            if images.len() != grids.len() {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "vision raw image/grid cardinality mismatch: {} images for {} grids",
                        images.len(),
                        grids.len()
                    ),
                ));
            }
            let mut grid_data = Vec::with_capacity(grids.len() * 3);
            let mut total_patches = 0i64;
            for (idx, &[t, h, w]) in grids.iter().enumerate() {
                if t <= 0 || h <= 0 || w <= 0 {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!("vision grid {idx} must be positive, got [{t}, {h}, {w}]"),
                    ));
                }
                let patches = i64::from(t)
                    .checked_mul(i64::from(h))
                    .and_then(|v| v.checked_mul(i64::from(w)))
                    .ok_or_else(|| Error::from_reason("vision patch count overflow"))?;
                total_patches = total_patches
                    .checked_add(patches)
                    .ok_or_else(|| Error::from_reason("vision cumulative patch count overflow"))?;
                grid_data.extend_from_slice(&[t, h, w]);
            }
            let raw_dtype = DType::Float32;
            let patch_size = u64::try_from(image_processor.patch_size().max(1)).unwrap_or(16);
            let raw_bytes_per_patch = u64::try_from(raw_dtype.byte_size())
                .unwrap_or(4)
                .saturating_mul(3)
                .saturating_mul(patch_size)
                .saturating_mul(patch_size);
            (
                grid_data,
                total_patches,
                raw_dtype,
                raw_bytes_per_patch,
                None,
                None,
            )
        }
    };

    // `resolve_vision_memory_budget` already discounts `allocator_cache_bytes`
    // from Metal's current allocation, so avoid unconditional `soft_trim_cache`
    // before probing (especially on all-hit requests).
    let memory_snapshot = probe_vision_memory();
    let (vision_hidden_size, vision_intermediate_size, vision_output_size) =
        vision_encoder.memory_widths();
    let effective_act_dtype = vision_encoder.effective_activation_dtype(raw_pixel_dtype)?;
    let activation_dtype_bytes = u64::try_from(effective_act_dtype.byte_size()).unwrap_or(u64::MAX);
    let cache_feature_dtype_bytes =
        u64::try_from(cache_feature_dtype.byte_size()).unwrap_or(u64::MAX);
    let requests = plan_vision_image_requests(
        &grid_data,
        per_image_hashes,
        total_patches,
        spatial_merge_size,
    )?;
    let protected_keys: HashSet<VisionFeatureCacheKey> =
        requests.iter().map(|request| request.key).collect();
    let (
        mut ordered_features,
        misses,
        cache_hits,
        cache_entries_before,
        cache_bytes_before,
        cache_entries_after_prune,
        cache_bytes_after_prune,
        initial_eviction,
        memory_budget,
    ) = {
        let mut cache = vision_cache
            .lock()
            .map_err(|_| Error::from_reason("Vision cache mutex poisoned"))?;
        let (ordered_features, misses, cache_hits) =
            lookup_vision_feature_cache(&mut cache, &requests);
        let cache_entries_before = cache.entries.len();
        let cache_bytes_before = cache.retained_bytes;
        let (request_feature_bytes, protected_feature_bytes) = projected_vision_feature_bytes(
            &requests,
            vision_output_size,
            cache_feature_dtype_bytes,
        );
        let projected_miss_output_bytes = misses.iter().fold(0u64, |bytes, miss| {
            let feature_count = u64::try_from(miss.request.feature_count).unwrap_or(u64::MAX);
            let raw = feature_count
                .saturating_mul(vision_output_size)
                .saturating_mul(cache_feature_dtype_bytes);
            bytes.saturating_add(round_up_metal_page_u64(raw))
        });
        let projected_concat_output_bytes = if requests.len() > 1 {
            request_feature_bytes
        } else {
            0
        };
        let projected_output_bytes =
            projected_miss_output_bytes.saturating_add(projected_concat_output_bytes);
        let memory_budget = resolve_vision_memory_budget(
            memory_snapshot,
            u64::try_from(cache.retained_bytes).unwrap_or(u64::MAX),
            protected_feature_bytes,
            vision_hidden_size,
            vision_intermediate_size,
            activation_dtype_bytes,
            raw_pixel_bytes_per_patch,
            projected_output_bytes,
        );
        // Prune after touches even when every request image is a cache hit. A
        // previous oversized protected request is allowed to exceed the floor;
        // once entries are no longer active they must become evictable.
        let initial_eviction = cache.evict_to_limits(
            &protected_keys,
            VISION_CACHE_MAX_ENTRIES,
            usize::try_from(memory_budget.cache_budget_bytes).unwrap_or(usize::MAX),
        );
        (
            ordered_features,
            misses,
            cache_hits,
            cache_entries_before,
            cache_bytes_before,
            cache.entries.len(),
            cache.retained_bytes,
            initial_eviction,
            memory_budget,
        )
    };
    if initial_eviction.entries > 0 {
        // Dropping MLX arrays moves their buffers into the allocator cache.
        // Release excess buffers only after the mutex guard has been dropped.
        crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
    }

    // This applies even when every image is a cache hit: joining multiple
    // cached feature arrays still allocates a request-sized output. Without an
    // explicit fit check, saturating the transient headroom to zero would only
    // reject cache misses and an all-hit request could overcommit unified
    // memory during the final concatenate.
    if !memory_budget.projected_output_fits {
        tracing::error!(
            target: "mlx_core::inference",
            event = "vision_output_headroom_insufficient",
            projected_output_bytes = memory_budget.projected_output_bytes,
            output_headroom_bytes = memory_budget.output_headroom_bytes,
            effective_cap_bytes = memory_budget.effective_cap_bytes,
            allocator_active_bytes = memory_snapshot.allocator_active_bytes,
            metal_current_allocated_bytes = memory_snapshot.metal_current_allocated_bytes,
            metal_nonreclaimable_bytes = memory_budget.metal_nonreclaimable_bytes,
            usage_probe_available = memory_budget.usage_probe_available,
            used_memory_bytes = memory_budget.used_memory_bytes,
            safety_reserve_bytes = memory_budget.safety_reserve_bytes,
            "Qwen3.5 vision request outputs cannot fit in the available memory budget"
        );
        return Err(Error::from_reason(format!(
            "insufficient MLX memory headroom for Qwen3.5 vision outputs: the request needs {} bytes for new/collated features, but only {} bytes remain after live allocations and the safety reserve",
            memory_budget.projected_output_bytes, memory_budget.output_headroom_bytes
        )));
    }

    let largest_miss_patches = misses
        .iter()
        .map(|miss| miss.request.patch_count)
        .max()
        .unwrap_or(0);
    let largest_miss_peak_bytes = u64::try_from(largest_miss_patches)
        .unwrap_or(u64::MAX)
        .saturating_mul(memory_budget.peak_bytes_per_patch);
    let largest_miss_exceeds_patch_budget =
        largest_miss_patches > memory_budget.miss_batch_patch_budget;
    if !misses.is_empty()
        && (largest_miss_peak_bytes > memory_budget.transient_budget_bytes
            || largest_miss_exceeds_patch_budget)
    {
        tracing::error!(
            target: "mlx_core::inference",
            event = "vision_memory_headroom_insufficient",
            largest_image_patches = largest_miss_patches,
            dynamic_patch_budget = memory_budget.miss_batch_patch_budget,
            exceeds_dynamic_patch_budget = largest_miss_exceeds_patch_budget,
            estimated_peak_bytes = largest_miss_peak_bytes,
            transient_budget_bytes = memory_budget.transient_budget_bytes,
            effective_cap_bytes = memory_budget.effective_cap_bytes,
            allocator_active_bytes = memory_snapshot.allocator_active_bytes,
            metal_current_allocated_bytes = memory_snapshot.metal_current_allocated_bytes,
            metal_nonreclaimable_bytes = memory_budget.metal_nonreclaimable_bytes,
            usage_probe_available = memory_budget.usage_probe_available,
            used_memory_bytes = memory_budget.used_memory_bytes,
            safety_reserve_bytes = memory_budget.safety_reserve_bytes,
            "Qwen3.5 vision image cannot fit in the available transient memory budget"
        );
        return Err(Error::from_reason(format!(
            "insufficient MLX memory headroom for Qwen3.5 vision image: largest miss has {largest_miss_patches} patches with an estimated {}-byte layer peak, but the safe batch limit is {} patches / {} bytes after the safety reserve",
            largest_miss_peak_bytes,
            memory_budget.miss_batch_patch_budget,
            memory_budget.transient_budget_bytes
        )));
    }
    // Self-attention cannot split one image across batches, so the check above
    // rejects any image above the dynamic/hard limit rather than silently
    // raising it and overcommitting memory. For multi-image batches on GPU
    // backends with a deferred per-layer barrier cutoff, cap each batch at that
    // cutoff so multi-image batches stay on the fused cross-layer fast path
    // while keeping single large images admitted above.
    let resolved_miss_batch_patch_budget = memory_budget.miss_batch_patch_budget.max(1);
    let partition_patch_budget = match vision_encoder.deferred_layer_barrier_max_patches() {
        Some(deferred_limit) => resolved_miss_batch_patch_budget.min(deferred_limit.max(1)),
        None => resolved_miss_batch_patch_budget,
    };
    let miss_batches = partition_vision_cache_misses(&misses, partition_patch_budget);
    let processed_pixel_bytes = match pre_processed_pixel_bytes {
        Some(bytes) => bytes,
        None => {
            let unique_miss_patches = misses.iter().fold(0u64, |sum, miss| {
                sum.saturating_add(u64::try_from(miss.request.patch_count).unwrap_or(u64::MAX))
            });
            usize::try_from(round_up_metal_page_u64(
                unique_miss_patches.saturating_mul(raw_pixel_bytes_per_patch),
            ))
            .unwrap_or(usize::MAX)
        }
    };
    tracing::info!(
        target: "mlx_core::inference",
        event = "vision_feature_cache_plan",
        image_count = requests.len(),
        cache_hits,
        cache_misses = requests.len().saturating_sub(cache_hits),
        unique_cache_misses = misses.len(),
        miss_batches = miss_batches.len(),
        patch_count = total_patches,
        processed_pixel_bytes,
        cache_entries_before,
        cache_bytes_before,
        cache_entries_after_prune,
        cache_bytes_after_prune,
        evicted_entries = initial_eviction.entries,
        evicted_bytes = initial_eviction.bytes,
        total_system_memory_bytes = memory_snapshot.total_system_memory_bytes,
        mlx_memory_limit_bytes = memory_snapshot.mlx_memory_limit_bytes,
        metal_working_set_bytes = memory_snapshot.metal_working_set_bytes,
        effective_cap_bytes = memory_budget.effective_cap_bytes,
        cap_source = memory_budget.cap_source.as_str(),
        allocator_active_bytes = memory_snapshot.allocator_active_bytes,
        allocator_active_probe_ok = memory_snapshot.allocator_active_probe_ok,
        metal_current_allocated_bytes = memory_snapshot.metal_current_allocated_bytes,
        metal_current_probe_ok = memory_snapshot.metal_current_probe_ok,
        metal_nonreclaimable_bytes = memory_budget.metal_nonreclaimable_bytes,
        usage_probe_available = memory_budget.usage_probe_available,
        used_memory_bytes = memory_budget.used_memory_bytes,
        allocator_cache_bytes = memory_snapshot.allocator_cache_bytes,
        allocator_cache_counted = false,
        safety_reserve_bytes = memory_budget.safety_reserve_bytes,
        output_headroom_bytes = memory_budget.output_headroom_bytes,
        projected_output_fits = memory_budget.projected_output_fits,
        headroom_bytes = memory_budget.headroom_bytes,
        projected_output_bytes = memory_budget.projected_output_bytes,
        transient_budget_bytes = memory_budget.transient_budget_bytes,
        cache_budget_bytes = memory_budget.cache_budget_bytes,
        peak_bytes_per_patch = memory_budget.peak_bytes_per_patch,
        dynamic_miss_batch_patch_budget = memory_budget.miss_batch_patch_budget,
        resolved_miss_batch_patch_budget = partition_patch_budget,
        largest_miss_patches,
        vision_hidden_size,
        vision_intermediate_size,
        vision_output_size,
        activation_dtype_bytes,
        cache_feature_dtype_bytes,
        raw_pixel_bytes_per_patch,
        "Qwen3.5 per-image vision feature cache planned"
    );

    for (batch_index, miss_range) in miss_batches.into_iter().enumerate() {
        let batch_misses = &misses[miss_range];
        let batch_patch_count = batch_misses
            .iter()
            .try_fold(0i64, |sum, miss| sum.checked_add(miss.request.patch_count))
            .ok_or_else(|| Error::from_reason("vision miss-batch patch count overflow"))?;
        let batch_feature_count = batch_misses
            .iter()
            .try_fold(0i64, |sum, miss| {
                sum.checked_add(miss.request.feature_count)
            })
            .ok_or_else(|| Error::from_reason("vision miss-batch feature count overflow"))?;

        let materialize_start = std::time::Instant::now();
        tracing::info!(
            target: "mlx_core::inference",
            event = "vision_feature_miss_batch_start",
            batch_index,
            image_count = batch_misses.len(),
            patch_count = batch_patch_count,
            "Qwen3.5 vision cache-miss batch started"
        );
        let independent_features = {
            let batch_grids: Vec<[i32; 3]> = batch_misses
                .iter()
                .map(|miss| miss.request.key.grid_thw)
                .collect();
            let batch_pixels = match (&pre_processed_pixels, &source) {
                (Some((pv, pv_shape)), VisionPixelSource::PreProcessed { .. }) => {
                    let mut pixel_parts = Vec::with_capacity(batch_misses.len());
                    for miss in batch_misses {
                        pixel_parts.push(pv.slice_axis(
                            0,
                            miss.request.patch_start,
                            miss.request.patch_start + miss.request.patch_count,
                        )?);
                    }
                    let combined = if pixel_parts.len() == 1 {
                        pixel_parts.remove(0)
                    } else {
                        let refs: Vec<&MxArray> = pixel_parts.iter().collect();
                        MxArray::concatenate_many(refs, Some(0))?
                    };
                    combined.reshape(&[
                        1,
                        batch_patch_count,
                        pv_shape[1],
                        pv_shape[2],
                        pv_shape[3],
                    ])?
                }
                (
                    None,
                    VisionPixelSource::Raw {
                        images,
                        image_processor,
                        ..
                    },
                ) => {
                    let batch_raw_images: Vec<&[u8]> = batch_misses
                        .iter()
                        .map(|miss| {
                            miss.request_indices
                                .first()
                                .copied()
                                .and_then(|idx| images.get(idx).copied())
                                .ok_or_else(|| {
                                    Error::from_reason(
                                        "vision cache miss missing source image payload",
                                    )
                                })
                        })
                        .collect::<Result<_>>()?;
                    let batch_processed = image_processor.process_many(&batch_raw_images)?;
                    let actual_grids = batch_processed.grids_thw_raw();
                    if actual_grids.len() != batch_grids.len()
                        || actual_grids
                            .iter()
                            .zip(batch_grids.iter())
                            .any(|(actual, expected)| actual != expected)
                    {
                        return Err(Error::from_reason(format!(
                            "Qwen3.5 vision miss batch {batch_index} decoded grids {actual_grids:?} did not match planned grids {batch_grids:?}"
                        )));
                    }
                    let pv = batch_processed.pixel_values();
                    let pv_shape = pv.shape()?;
                    if pv_shape.len() != 4 || pv_shape[0] != batch_patch_count {
                        return Err(Error::from_reason(format!(
                            "Qwen3.5 vision miss batch {batch_index} produced pixel shape {:?}, expected [{batch_patch_count}, C, H, W]",
                            pv_shape.as_ref()
                        )));
                    }
                    pv.reshape(&[1, batch_patch_count, pv_shape[1], pv_shape[2], pv_shape[3]])?
                }
                _ => unreachable!("VisionPixelSource invariant"),
            };

            let independent_features = {
                let _stream_ctx = StreamContext::new(generation_stream);
                let batch_features = vision_encoder.forward_with_grids_and_layer_barrier_override(
                    &batch_pixels,
                    &batch_grids,
                    false,
                )?;
                if batch_features.shape_at(0)? != batch_feature_count {
                    return Err(Error::from_reason(format!(
                        "Qwen3.5 vision miss batch {batch_index} produced {} features, expected {batch_feature_count}",
                        batch_features.shape_at(0)?
                    )));
                }
                // Cast to `cache_feature_dtype` lazily in the same graph only
                // when needed (skipped when encoder output is already BF16).
                let cacheable_batch_features = if batch_features.dtype()? != cache_feature_dtype {
                    batch_features.astype(cache_feature_dtype)?
                } else {
                    batch_features
                };

                // For a single-image batch, `cacheable_batch_features` is
                // already a standalone tightly-sized output buffer (from
                // `merger`'s `addmm` or trailing `astype`), so store it
                // directly without `slice_axis` + `deep_copy`. For multi-image
                // batches, deep-copy each slice lazily so each cached entry
                // owns its own tightly-sized buffer and never pins the batch.
                if batch_misses.len() == 1 {
                    vec![cacheable_batch_features]
                } else {
                    let mut features = Vec::with_capacity(batch_misses.len());
                    let mut feature_start = 0i64;
                    for miss in batch_misses {
                        let feature_end = feature_start + miss.request.feature_count;
                        features.push(
                            cacheable_batch_features
                                .slice_axis(0, feature_start, feature_end)?
                                .deep_copy()?,
                        );
                        feature_start = feature_end;
                    }
                    features
                }
            };

            let independent_refs: Vec<&MxArray> = independent_features.iter().collect();
            let materialize_context = format!("qwen3_5_vision_miss_batch_{batch_index}");
            if let Err(error) =
                MxArray::eval_arrays_with_context(&independent_refs, &materialize_context)
            {
                tracing::error!(
                    target: "mlx_core::inference",
                    event = "vision_feature_miss_batch_failed",
                    batch_index,
                    image_count = batch_misses.len(),
                    patch_count = batch_patch_count,
                    elapsed_ms = elapsed_ms(materialize_start),
                    error = %error,
                    "Qwen3.5 vision cache-miss batch failed"
                );
                return Err(Error::from_reason(format!(
                    "Qwen3.5 vision miss batch {batch_index} materialization failed: {error}"
                )));
            }
            independent_features
            // `batch_pixels`, `batch_features`, and slice views all drop here
            // before inserting into `vision_cache` and trimming once below.
        };

        let (cache_entries, cache_bytes, batch_eviction) = {
            let mut cache = vision_cache
                .lock()
                .map_err(|_| Error::from_reason("Vision cache mutex poisoned"))?;
            let mut batch_eviction = VisionCacheEviction::default();
            for (miss, features) in batch_misses.iter().zip(independent_features) {
                let bytes = vision_array_bytes(&features)?;
                batch_eviction.merge(cache.insert(
                    miss.request.key,
                    features.clone(),
                    bytes,
                    &protected_keys,
                    usize::try_from(memory_budget.cache_budget_bytes).unwrap_or(usize::MAX),
                ));
                for &request_index in &miss.request_indices {
                    ordered_features[request_index] = Some(features.clone());
                }
            }
            (cache.entries.len(), cache.retained_bytes, batch_eviction)
        };
        // Trim once per miss batch after both batch temporaries and any evicted
        // inactive cache entries have been dropped outside the mutex.
        crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
        tracing::info!(
            target: "mlx_core::inference",
            event = "vision_feature_miss_batch_done",
            batch_index,
            image_count = batch_misses.len(),
            patch_count = batch_patch_count,
            feature_tokens = batch_feature_count,
            cache_entries,
            cache_bytes,
            evicted_entries = batch_eviction.entries,
            evicted_bytes = batch_eviction.bytes,
            elapsed_ms = elapsed_ms(materialize_start),
            "Qwen3.5 vision cache-miss batch completed"
        );
    }

    let mut ordered_features: Vec<MxArray> = ordered_features
        .into_iter()
        .enumerate()
        .map(|(image_index, features)| {
            features.ok_or_else(|| {
                Error::from_reason(format!(
                    "Qwen3.5 vision feature missing for request image {image_index}"
                ))
            })
        })
        .collect::<Result<_>>()?;
    let held = ordered_features.clone();
    let vision_features = if ordered_features.len() == 1 {
        ordered_features.remove(0)
    } else {
        let refs: Vec<&MxArray> = ordered_features.iter().collect();
        MxArray::concatenate_many(refs, Some(0))?
    };

    Ok((vision_features, held))
}
